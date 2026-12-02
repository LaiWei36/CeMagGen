#!/usr/bin/env python3
"""
generate_structures.py — multi-composition CIF generation for the Ce–(Co,Fe,Cu) pilot.

Reuses the proven CIF-LLaMA / CrystaLLM core in the scripts/ folder (nothing is copied
or reimplemented):
    make_prompt_file.get_prompt            – builds the exact prompt the model was trained on
    inference_merged_model.generate_cif_batch – batched generation (model loaded once)
    create_cifs_batch.cell_composition / ensure_end_token

For each *reduced* formula it sweeps cell-formula-units Z (z_min..z_max), forms the cell
composition (reduced formula x Z), and generates N structures per (formula, Z). Default is
composition-only prompting — the model chooses the space group; an optional per-formula
space group can be supplied (--space-group / --space-group-map) for SG-conditioned runs.

Outputs, per reduced formula <F>, into --out-dir:
    <F>_cifs.jsonl                 one JSON record {"material_id","cif"} per structure
                                   (same schema as create_cifs_batch.py -> feeds
                                    is_valid_paper.py and the ChemGNN pipeline unchanged)
    cifs/<F>/<F>_sample<k>.cif      individual CIF files, named with the *reduced* prefix so
                                   every Z is grouped under one --composition for
                                   calculate_cif_similarity.py

Because the CIF-LLaMA stack (torch/transformers/pymatgen) is heavy and GPU-bound, this is
meant to run on the cluster (see gen_pilot.sh), not in a laptop/sandbox.

Examples
--------
    # the pilot (defaults to the 3 anchors, composition-only, N=200, Z=1..3):
    python generate_structures.py --scripts-dir /path/to/scripts --out-dir ./pilot_out

    # explicit compositions, SG-conditioned:
    python generate_structures.py --compositions CeCo5 Ce2Co17 \
        --space-group-map '{"CeCo5":"P6/mmm","Ce2Co17":"R-3m"}'
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

# Default: scripts/ is a sibling of this file's folder (…/CIF_LLaMA/scripts and
# …/CIF_LLaMA/structure_generation). On the cluster the SLURM script passes
# --scripts-dir explicitly, so this default is only a convenience fallback.
_DEFAULT_SCRIPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts")
)

END_OF_CIF = "<|end_of_cif|>"


def _load_json_map(spec):
    """A JSON string or a path to a JSON file -> dict. Returns {} if spec is falsy.
    Used for both --space-group-map ({formula: SG}) and --z-map ({formula: [Z,...]})."""
    if not spec:
        return {}
    if os.path.isfile(spec):
        with open(spec, "r", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(spec)


def scan_existing_jsonl(path):
    """Records already in an output JSONL (for --resume). Returns (n_records,
    Counter of records per cell composition, keyed like material_id's prefix).
    A trailing partial line, left by a job killed mid-write, is dropped and the
    file is rewritten without it so that appending stays line-aligned."""
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines(keepends=True)
    good, per_cell = [], Counter()
    for line in lines:
        try:
            cellcomp = json.loads(line)["material_id"].rsplit("_sample_", 1)[0]
        except Exception:  # noqa: BLE001
            continue
        per_cell[cellcomp] += 1
        good.append(line if line.endswith("\n") else line + "\n")
    if good != lines:  # a line was dropped or lacked its newline: rewrite before appending
        with open(path, "w", encoding="utf-8") as fh:
            fh.writelines(good)
    return len(good), per_cell


def parse_args():
    ap = argparse.ArgumentParser(
        description="Generate CIF structures for Ce-(Co,Fe,Cu) compositions with CIF-LLaMA.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--compositions", nargs="+", default=None,
                    help="Reduced formulas, e.g. CeCo5 Ce2Co17 Ce2Fe17. "
                         "Default: FORMULAS from pilot_config.py.")
    ap.add_argument("--scripts-dir", default=_DEFAULT_SCRIPTS_DIR,
                    help="Folder holding make_prompt_file.py, inference_merged_model.py, "
                         "create_cifs_batch.py and the model dir.")
    ap.add_argument("--model-dir", default=None,
                    help="Merged CIF-LLaMA model dir. Default: <scripts-dir>/llama3-8b-cif-merged.")
    ap.add_argument("--out-dir", default="./pilot_out", help="Output directory.")
    ap.add_argument("--n-per-cell", type=int, default=200,
                    help="Structures to generate per (formula, Z).")
    ap.add_argument("--z-min", type=int, default=1, help="Min cell-formula-units Z (inclusive; fallback when no --z-map).")
    ap.add_argument("--z-max", type=int, default=3, help="Max cell-formula-units Z (inclusive; fallback when no --z-map).")
    ap.add_argument("--z-map", default=None,
                    help='Prototype-aware Z per composition as JSON (string or file): '
                         '{"CeCo4Cu":[1,2],"Ce2Co16Cu":[2,3],...}. Overrides --z-min/--z-max for '
                         'listed formulas so each sweeps only cells that exist for its prototype.')
    ap.add_argument("--config", default=None,
                    help="Python module beside this script (e.g. candidates_config) providing "
                         "FORMULAS and/or Z_MAP; used when --compositions / --z-map are not given.")
    ap.add_argument("--batch-size", type=int, default=32,
                    help="Sequences per batched generate() call. Reduce if the larger 2:17 "
                         "cells OOM (the original single-composition runs used 100 on one A100-40GB).")
    ap.add_argument("--start-seed", type=int, default=0, help="Base RNG seed (incremented per batch).")
    ap.add_argument("--space-group", default=None,
                    help="Single space group applied to ALL compositions (SG-conditioned mode).")
    ap.add_argument("--space-group-map", default=None,
                    help="JSON string or file: {formula: space_group}. Overrides --space-group per formula.")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.90)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--no-write-cifs", action="store_true",
                    help="Only write the JSONL; skip the individual .cif files.")
    ap.add_argument("--resume", action="store_true",
                    help="Keep the <F>_cifs.jsonl files already in --out-dir, skip the samples "
                         "they hold (counted per cell composition) and append the rest, so a "
                         "shard cut off by the wall-time limit is resubmitted without loss. "
                         "Harmless on a fresh run.")
    return ap.parse_args()


def main():
    args = parse_args()

    scripts_dir = os.path.abspath(args.scripts_dir)
    if not os.path.isdir(scripts_dir):
        sys.exit(f"--scripts-dir not found: {scripts_dir}")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    # Heavy, cluster-only imports from the proven core.
    try:
        from make_prompt_file import get_prompt
        from inference_merged_model import generate_cif_batch
        from create_cifs_batch import cell_composition, ensure_end_token
        from pymatgen.core import Composition
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Could not import the CIF-LLaMA core from {scripts_dir}: {e}")

    model_dir = args.model_dir or os.path.join(scripts_dir, "llama3-8b-cif-merged")
    if not os.path.isdir(model_dir):
        sys.exit(f"Model dir not found: {model_dir}")

    # Optional config module (beside this script) providing FORMULAS / Z_MAP.
    cfg = None
    if args.config:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        modname = args.config[:-3] if args.config.endswith(".py") else args.config
        try:
            cfg = __import__(modname)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"Could not import --config module '{args.config}': {e}")

    # Compositions: CLI > config > pilot_config > hardcoded fallback.
    if args.compositions:
        formulas = list(args.compositions)
    elif cfg is not None and getattr(cfg, "FORMULAS", None):
        formulas = list(cfg.FORMULAS)
    else:
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from pilot_config import FORMULAS
            formulas = list(FORMULAS)
        except Exception:  # noqa: BLE001
            formulas = ["CeCo5", "Ce2Co17", "Ce2Fe17"]

    # Per-composition Z: --z-map > config.Z_MAP > the --z-min..--z-max range.
    z_map = _load_json_map(args.z_map)
    if not z_map and cfg is not None and getattr(cfg, "Z_MAP", None):
        z_map = dict(cfg.Z_MAP)

    def z_list_for(formula):
        zs = z_map.get(formula)
        return [int(z) for z in zs] if zs else list(range(args.z_min, args.z_max + 1))

    sg_map = _load_json_map(args.space_group_map)

    def sg_for(formula):
        return sg_map.get(formula, args.space_group)  # None -> composition-only

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cif_root = out_dir / "cifs"

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
    )

    # Build the flat work list: for each (formula, Z), n_per_cell copies of the cell prompt.
    # Each item: (formula, cellcomp, prompt).
    work = []
    plan = []  # (formula, z, cellcomp, sg) — for the human-readable summary
    for formula in formulas:
        Composition(formula)  # fail fast on a malformed formula
        sg = sg_for(formula)
        for z in z_list_for(formula):
            cellcomp = cell_composition(formula, z)                 # reduced x Z, EN-sorted, no spaces
            prompt = get_prompt(comp=Composition(cellcomp), sg=sg)  # exact training-time prompt
            plan.append((formula, z, cellcomp, sg))
            work.extend([(formula, cellcomp, prompt)] * args.n_per_cell)

    # --resume: keep what an earlier (wall-time-limited) run of this shard wrote and
    # generate only the missing samples of each cell composition. Sample indices
    # continue past what is on disk; the seed sequence starts beyond every seed
    # the earlier run(s) can have used (they used at most one seed per record).
    existing = {}  # formula -> records already on disk
    if args.resume:
        done = Counter()
        for f in formulas:
            p = out_dir / f"{f}_cifs.jsonl"
            if p.is_file():
                existing[f], per_cell = scan_existing_jsonl(p)
                done.update(per_cell)
        remaining = []
        for item in work:
            if done.get(item[1], 0) > 0:
                done[item[1]] -= 1
            else:
                remaining.append(item)
        print(f"--resume: {sum(existing.values())} structures already in {out_dir}, "
              f"{len(work) - len(remaining)} work items skipped", flush=True)
        work = remaining

    total = len(work)
    print(f"Model dir : {model_dir}")
    print(f"Scripts   : {scripts_dir}")
    print(f"Formulas  : {formulas}")
    print(f"N per (formula, Z): {args.n_per_cell}   (Z per formula listed below)")
    print(f"Total structures to generate: {total}")
    for (formula, z, cellcomp, sg) in plan:
        print(f"   {formula:10s} Z={z} -> {cellcomp:14s} SG={sg if sg else '(model chooses)'}")
    print(flush=True)

    counters = defaultdict(int, existing)  # formula -> next sample index (continues past disk)
    mode = "a" if args.resume else "w"
    jsonl_fh = {f: (out_dir / f"{f}_cifs.jsonl").open(mode, encoding="utf-8") for f in formulas}
    written = Counter()

    seed = args.start_seed + (sum(existing.values()) + 1 if existing else 0)
    i = 0
    try:
        while i < total:
            batch = work[i:i + args.batch_size]
            prompts = [w[2] for w in batch]

            # prompts-list mode -> list[list[str]] (inner length == n_samples == 1).
            grouped = generate_cif_batch(
                model_dir=model_dir,
                prompts=prompts,
                n_samples=1,
                seed=seed,
                **gen_kwargs,
            )

            for (formula, cellcomp, _prompt), group in zip(batch, grouped):
                raw = group[0] if group else ""
                cif = ensure_end_token(raw)             # batch decode strips it; re-add
                cif_real = cif.replace("\\n", "\n")     # store real newlines (model emits literal \n)

                k = counters[formula]
                counters[formula] += 1
                mid = f"{cellcomp}_sample_{k}"

                jsonl_fh[formula].write(
                    json.dumps({"material_id": mid, "cif": cif_real}, ensure_ascii=False) + "\n"
                )
                jsonl_fh[formula].flush()
                written[formula] += 1

                if not args.no_write_cifs:
                    d = cif_root / formula
                    d.mkdir(parents=True, exist_ok=True)
                    clean = cif_real.replace(END_OF_CIF, "").rstrip() + "\n"  # human-openable .cif
                    (d / f"{formula}_sample{k}.cif").write_text(clean, encoding="utf-8")

            i += len(batch)
            seed += 1
            print(f"  [{i}/{total}] done (next seed {seed})", flush=True)
    finally:
        for fh in jsonl_fh.values():
            fh.close()

    print("\nDone.")
    for f in formulas:
        extra = "" if args.no_write_cifs else f"  +  cifs/{f}/*.cif"
        print(f"  {f}: {written[f]} structures -> {out_dir}/{f}_cifs.jsonl{extra}")


if __name__ == "__main__":
    main()
