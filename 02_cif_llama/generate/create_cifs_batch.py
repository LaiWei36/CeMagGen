#!/usr/bin/env python3
"""
create_cifs_batch.py

Generate CIF structures for a *reduced* chemical formula across a range of
cell-formula-units Z, using the fine-tuned LLaMA-3 CIF model via the BATCHED
inference path (``generate_cif_batch`` from ``inference_merged_model.py``).

For a reduced formula (e.g. ``BaCoSiO4``) and each Z in ``[z_min, z_max]``
(default 1..10), the reduced formula is multiplied by Z (Z=2 -> ``Ba2Co2Si2O8``)
and N CIFs are generated for that cell composition.

All generated structures are written to a single JSONL file:

    {out_dir}/{reduced_formula}_cifs.jsonl        e.g. ./cif_out/BaCoSiO4_cifs.jsonl

where each line is a JSON object:

    {"material_id": "<comp>_sample_<X>", "cif": "data_...\\n...<|end_of_cif|>"}

``<comp>`` is the electronegativity-sorted cell composition (e.g. ``Ba2Co2Si2O8``)
and X runs from 1..N for every Z.

Why generate_cif_batch():
  * ``generate_cif_batch`` loads the model/tokenizer ONCE (cached in
    ``_MODEL_CACHE``) and reuses it for every call -- unlike ``generate_cif``,
    which reloads the full 8B model on every call.
  * It runs ONE batched ``generate()`` over a list of prompts, so many
    structures are produced in parallel per call.

This script drives it with the prompts-list mode: it builds one prompt per
Z-composition and greedily fills each batched call up to ``--batch_size``
sequences (drawing across compositions), varying the RNG seed per batch for
diversity -- the batched analogue of the multi-seed loop in
``inference_merged_model.py``.

Note on the stop token:
  ``generate_cif_batch`` decodes with ``skip_special_tokens=True``, which strips
  the ``<|end_of_cif|>`` stop token from its output. We re-append it here so each
  record keeps the required ``...<|end_of_cif|>`` ending (see ``ensure_end_token``).

Usage:
    python create_cifs_batch.py BaCoSiO4 1000
    python create_cifs_batch.py BaCoSiO4 1000 --batch_size 100 --temperature 0.8 --top_p 0.90
    python create_cifs_batch.py BaCoSiO4 500 --z_min 2 --z_max 4 --space_group P6_3
"""

import json
import argparse
from pathlib import Path
from collections import Counter

from pymatgen.core import Composition
from make_prompt_file import get_prompt

END_OF_CIF = "<|end_of_cif|>"


def cell_composition(reduced_formula: str, z: int) -> str:
    """
    Multiply ``reduced_formula`` by the cell-formula-units Z and return the cell
    composition string with elements sorted by electronegativity and spaces
    removed, e.g. ``("BaCoSiO4", 2) -> "Ba2Co2Si2O8"``.

    The input is reduced first so the result is robustly ``reduced * Z`` even if
    a non-reduced formula is passed. ``Composition.formula`` sorts elements by
    electronegativity (what the model saw in training and what ``get_prompt``
    emits), so this string is safe for both the prompt and the ``material_id``.
    """
    base = Composition(reduced_formula).reduced_composition
    return (base * z).formula.replace(" ", "")  # 'Ba2 Co2 Si2 O8' -> 'Ba2Co2Si2O8'


def ensure_end_token(cif: str) -> str:
    """
    Re-append the ``<|end_of_cif|>`` stop token if it is missing.

    ``generate_cif_batch`` decodes with ``skip_special_tokens=True``, which
    removes the stop token, so its CIFs end at the last generated content. We
    add the token back so every stored record matches the required
    ``...<|end_of_cif|>`` format. No-op if the token is already present (e.g. if
    the batch function is later changed to keep special tokens).
    """
    cif = cif.rstrip()
    if not cif.endswith(END_OF_CIF):
        cif = cif + END_OF_CIF
    return cif


def write_cif_files(out_path, records, convert_literal_newlines: bool = True,
                    append: bool = False) -> int:
    """
    Redefinition of ``write_cif_files`` for this task: instead of writing one
    ``.cif`` file per sample, write the generated structures to a single JSONL
    file (one JSON object per line).

    ``records`` is any iterable of ``(material_id, cif_text)`` pairs -- it may be
    a generator that lazily produces structures, in which case the file is
    written incrementally (and flushed after every line) as generation proceeds,
    so a long run that dies partway keeps its progress.

    ``convert_literal_newlines``: the model emits newlines as the literal
    two-character sequence ``\\n``; when True these are turned into real
    newlines before serialization, so ``json.dumps`` writes them back as ``\\n``
    and the stored CIF round-trips to a valid multi-line file.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    n_written = 0
    with out_path.open(mode, encoding="utf-8") as f:
        for material_id, cif in records:
            text = cif.replace("\\n", "\n") if convert_literal_newlines else cif
            f.write(json.dumps({"material_id": material_id, "cif": text}, ensure_ascii=False))
            f.write("\n")
            f.flush()
            n_written += 1
    return n_written


def build_prompts(comps, space_group):
    """One prompt per composition, exactly as generate_cif_batch builds them
    internally (so prompts-list mode is equivalent to composition mode)."""
    return {c: get_prompt(comp=Composition(c), sg=space_group) for c in comps}


def batched_records(model_dir, comps, prompts, n, batch_size, start_seed, gen_kwargs,
                    verbose=True):
    """
    Generator yielding ``(material_id, cif)`` for N structures per composition,
    using ``generate_cif_batch`` in prompts-list mode.

    Each iteration greedily fills one batched ``generate()`` call with up to
    ``batch_size`` sequences -- taking from each composition in turn -- and uses
    a fresh seed. With ``num_return_sequences=1`` and sampling enabled, every
    sequence in a batch is drawn independently, so repeated prompts in the same
    batch still yield distinct structures.
    """
    # Imported lazily so torch/transformers load only when generation runs.
    from inference_merged_model import generate_cif_batch

    gen_kwargs = dict(gen_kwargs or {})
    remaining = {c: n for c in comps}
    counters = {c: 0 for c in comps}
    total_target = n * len(comps)
    seed = start_seed
    batch_idx = 0
    done = 0

    while any(remaining[c] > 0 for c in comps):
        # Greedily build one batch: one entry per sequence to generate.
        batch_comps = []
        for c in comps:
            take = min(remaining[c], batch_size - len(batch_comps))
            if take > 0:
                batch_comps.extend([c] * take)
                remaining[c] -= take
            if len(batch_comps) >= batch_size:
                break

        batch_prompts = [prompts[c] for c in batch_comps]
        if verbose:
            summary = ", ".join(f"{k}x{v}" for k, v in Counter(batch_comps).items())
            print(f"  [batch {batch_idx} | seed {seed} | {len(batch_prompts)} seq] {summary}")

        # prompts-list mode -> list[list[str]], outer aligned to batch_prompts,
        # inner length = n_samples = 1.
        grouped = generate_cif_batch(
            model_dir=model_dir,
            prompts=batch_prompts,
            n_samples=1,
            seed=seed,
            **gen_kwargs,
        )

        for c, group in zip(batch_comps, grouped):
            cif = ensure_end_token(group[0])
            counters[c] += 1
            done += 1
            yield f"{c}_sample_{counters[c]}", cif

        seed += 1
        batch_idx += 1

    if verbose:
        print(f"  generated {done}/{total_target} CIF(s) across {batch_idx} batched call(s)")


def main():
    parser = argparse.ArgumentParser(
        description="Generate CIFs for reduced_formula * Z (Z=1..10) into a JSONL file "
                    "using the batched inference path.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("formula", type=str,
                        help="Reduced chemical formula, e.g. BaCoSiO4.")
    parser.add_argument("n_cifs", type=int,
                        help="Number of CIFs (N) to generate per cell composition (per Z).")
    parser.add_argument("--model_dir", type=str, default="./llama3-8b-cif-merged",
                        help="Directory of the merged LLaMA-3 + LoRA CIF model.")
    parser.add_argument("--out_dir", type=str, default="./cif_out",
                        help="Output directory for the JSONL file.")
    parser.add_argument("--z_min", type=int, default=1,
                        help="Minimum cell-formula-units Z (inclusive).")
    parser.add_argument("--z_max", type=int, default=10,
                        help="Maximum cell-formula-units Z (inclusive).")
    parser.add_argument("--batch_size", type=int, default=100,
                        help="Max sequences per batched generate() call. Tune to GPU memory "
                             "(the original script generated 100 sequences at once).")
    parser.add_argument("--start_seed", type=int, default=0,
                        help="Starting RNG seed; the seed is incremented for each batch.")
    parser.add_argument("--space_group", type=str, default=None,
                        help="Optional space group symbol applied to every Z, e.g. P6_3.")
    # Generation hyper-parameters (defaults match the production loop in
    # inference_merged_model.py). Note: space_group is baked into the prompts,
    # not passed here, since prompts-list mode ignores the composition/space_group args.
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.90)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--repetition_penalty", type=float, default=1.05)
    args = parser.parse_args()

    if args.n_cifs <= 0:
        parser.error("n_cifs must be a positive integer.")
    if args.z_min < 1 or args.z_max < args.z_min:
        parser.error("require 1 <= z_min <= z_max.")
    if args.batch_size <= 0:
        parser.error("batch_size must be a positive integer.")

    reduced_formula = args.formula.strip()
    Composition(reduced_formula)  # fail fast on a malformed formula

    comps = [cell_composition(reduced_formula, z) for z in range(args.z_min, args.z_max + 1)]
    prompts = build_prompts(comps, args.space_group)

    out_path = Path(args.out_dir) / f"{reduced_formula}_cifs.jsonl"

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
    )

    total_target = args.n_cifs * len(comps)
    print(f"Reduced formula : {reduced_formula}")
    print(f"Z range         : {args.z_min}..{args.z_max} -> {comps}")
    print(f"CIFs per Z (N)  : {args.n_cifs}  (total target: {total_target})")
    print(f"Batch size      : {args.batch_size} sequences / generate() call")
    print(f"Output file     : {out_path}")
    print(f"Model dir       : {args.model_dir}\n")

    records = batched_records(
        model_dir=args.model_dir,
        comps=comps,
        prompts=prompts,
        n=args.n_cifs,
        batch_size=args.batch_size,
        start_seed=args.start_seed,
        gen_kwargs=gen_kwargs,
        verbose=True,
    )

    # Single call; the file is written incrementally as `records` is consumed.
    total = write_cif_files(out_path, records, convert_literal_newlines=True, append=False)

    print(f"\nDone. Wrote {total} CIF record(s) for {len(comps)} composition(s) to {out_path}")


if __name__ == "__main__":
    main()
