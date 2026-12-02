#!/usr/bin/env python3
"""
make_batch2_configs.py - build the sharded generation configs for the SECOND
Stage-2 batch.

Input : <top-level folder>/v1_composition_model/stage2_batch2.csv (2,772 compositions;
        group A = novel in-family with Co or Fe, group B = novel off-family with
        Co or Fe and Ce <= 20 at.%). Group and family are carried into the
        manifest for reporting; they play no part in the cell choice.
Cells : ONE rule for every composition (decided 2026-09-16, the later rule
        of that day): every integer multiple of the reduced formula with 4 to 112
        atoms (Z = cell atoms / formula atoms; the prompt is the cell
        composition, e.g. Ce2FeCo15Cu at Z = 2 is prompted as Ce4Fe2Co30Cu2).
        The earlier rule of the same day (group A: parent cell + double with a
        largest-two fallback; group B: smallest / middle / largest spread) was
        withdrawn as an unnecessary rule: it saved compute but
        complicated the paper. Structure-type recovery is assessed afterwards
        at the cells commensurate with the family's conventional cell (manifest
        column conv_cells); every cell feeds the discovery screen.
N     : structures per cell, default 200, the pilot and first-batch value, one
        N for the whole batch (compute is not the constraint).
Output: batch2_cfg_000.py ... batch2_cfg_{S-1}.py beside generate_structures.py
        (each a --config module with FORMULAS, Z_MAP and the sampling constants),
        batch2_manifest.csv (one row per composition: group, family, cells,
        commensurate cells, shard) and a shard-cost summary on stdout. Shards
        are balanced by the sum of cell atoms x N, a proxy for generated tokens.
        Config files of an earlier layout are removed first.

Sizing anchor (printed estimate only): the January held-out generation
(scripts/slurm-15884540.out, 35,000 prompts over 8 A100s, batched prompts) ran
at 1.46-1.54 s per structure with a mean prompted cell of about 13 atoms. Taking
the time as proportional to the cell atom count gives 0.115 s per cell atom, an
upper bound because part of every CIF is a fixed header. That job hit its 10 h
limit at 77 % and was finished with a skip-existing resume, which is why
gen_batch2.slurm runs generate_structures.py with --resume and a 48 h wall.

Usage (local, stdlib only):
    python make_batch2_configs.py --n_per_cell 200 --shards 200
Then copy batch2_cfg_*.py, batch2_manifest.csv, generate_structures.py and
gen_batch2.slurm to the cluster structure_generation/ folder and:
    sbatch gen_batch2.slurm
"""
import argparse
import csv
import glob
import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH = os.path.normpath(os.path.join(HERE, "..", "..", "<top-level folder>", "v1_composition_model", "stage2_batch2.csv"))

LO, HI = 4, 112                      # atom window (decided 2026-09-16)
CONV = {                             # conventional-cell atom counts of the families (manifest flag only)
    "1:5": (6,), "2:17": (38, 57), "1:12": (26,), "6:13:1": (80,), "1:13": (112,),
    "2:7": (36, 54), "1:3": (36,), "1:2": (24,),
}
SAMPLING = dict(TEMPERATURE=0.8, TOP_P=0.90, TOP_K=50, REP_PEN=1.05, MAX_NEW_TOKENS=4096)
SEC_PER_CELL_ATOM = 1.5 / 13.0       # sizing anchor, see the docstring


def formula_atoms(f):
    return sum(int(n) if n else 1 for _, n in re.findall(r"([A-Z][a-z]?)(\d*)", f))


def cells_for(atoms):
    """Every integer multiple of the formula inside the atom window."""
    return [n * atoms for n in range(1, HI // atoms + 1) if LO <= n * atoms <= HI]


def commensurate(cells, family):
    """The cells that are integer multiples of the family's conventional cell."""
    return [c for c in cells if any(c % k == 0 for k in CONV.get(family, ()))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default=BATCH)
    ap.add_argument("--n_per_cell", type=int, default=200)
    ap.add_argument("--shards", type=int, default=200)
    args = ap.parse_args()

    rows = list(csv.DictReader(io.open(args.batch, encoding="utf-8")))
    items = []
    for r in rows:
        atoms = formula_atoms(r["formula"])
        assert atoms == int(r["n_atoms"]), r["formula"]
        cells = cells_for(atoms)
        if not cells:
            continue
        items.append({
            "formula": r["formula"], "group": r["batch_group"], "family": r["family"],
            "n_elements": int(r["n_elements"]), "formula_atoms": atoms,
            "Z": [c // atoms for c in cells], "cells": cells,
            "conv": commensurate(cells, r["family"]),
            "cost": sum(cells) * args.n_per_cell,
        })

    # greedy balance by cost (largest first)
    items.sort(key=lambda d: -d["cost"])
    shards = [[] for _ in range(args.shards)]
    load = [0] * args.shards
    for d in items:
        k = min(range(args.shards), key=lambda i: load[i])
        d["shard"] = k
        shards[k].append(d)
        load[k] += d["cost"]

    for stale in glob.glob(os.path.join(HERE, "batch2_cfg_*.py")):
        os.remove(stale)                       # never leave shards of an earlier layout behind
    for k, sh in enumerate(shards):
        sh.sort(key=lambda d: d["formula"])
        n_cells = sum(len(d["cells"]) for d in sh)
        with io.open(os.path.join(HERE, f"batch2_cfg_{k:03d}.py"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f'"""batch2 shard {k:03d} of {args.shards}: {len(sh)} compositions, '
                     f'{n_cells} cells, {n_cells * args.n_per_cell} structures.\n'
                     f'Generated by make_batch2_configs.py from stage2_batch2.csv; cells = every\n'
                     f'integer multiple of the reduced formula with {LO}-{HI} atoms. Do not edit by hand."""\n\n')
            fh.write("FORMULAS = [\n" + "".join(f'    "{d["formula"]}",\n' for d in sh) + "]\n\n")
            fh.write("Z_MAP = {\n" + "".join(f'    "{d["formula"]}": {d["Z"]},  # cells {d["cells"]} atoms, {d["group"]}\n' for d in sh) + "}\n\n")
            fh.write(f"N_PER_CELL     = {args.n_per_cell}\n")
            for key, val in SAMPLING.items():
                fh.write(f"{key:14s} = {val}\n")

    with io.open(os.path.join(HERE, "batch2_manifest.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["formula", "batch_group", "family", "n_elements", "formula_atoms", "Z_list",
                    "cell_atoms", "n_cells", "conv_cells", "shard"])
        for d in sorted(items, key=lambda d: (d["shard"], d["formula"])):
            w.writerow([d["formula"], d["group"], d["family"], d["n_elements"], d["formula_atoms"],
                        " ".join(map(str, d["Z"])), " ".join(map(str, d["cells"])), len(d["cells"]),
                        " ".join(map(str, d["conv"])), d["shard"]])

    n_cells = sum(len(d["cells"]) for d in items)
    n_conv = sum(1 for d in items if d["conv"])
    hours = [l * SEC_PER_CELL_ATOM / 3600 for l in load]
    print(f"{len(items)} compositions, {n_cells} prompt cells, {n_cells * args.n_per_cell:,} structures at {args.n_per_cell} per cell")
    print(f"compositions with at least one cell commensurate with their family's conventional cell "
          f"(structure-type recovery is assessed there): {n_conv}")
    print(f"{args.shards} shards; cost (sum of cell atoms x N) min {min(load):,} max {max(load):,}; "
          f"{min(len(s) for s in shards)}-{max(len(s) for s in shards)} compositions per shard")
    print(f"estimated generation time per shard {min(hours):.1f}-{max(hours):.1f} h "
          f"(upper-bound anchor {SEC_PER_CELL_ATOM:.3f} s per cell atom); "
          f"whole batch {sum(hours):,.0f} A100-hours")
    bins = {}
    for d in items:
        for c in d["cells"]:
            b = (c - 1) // 20
            bins[b] = bins.get(b, 0) + 1
    print("cells by size:", {f"{20 * b + 1}-{20 * b + 20}": bins[b] for b in sorted(bins)})


if __name__ == "__main__":
    main()
