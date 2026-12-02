"""regroup_relaxed.py -- group the MACE-relaxed near-hull structures into distinct structures, per composition across
ALL cells (2026-10-17: relaxation merges structures, so support and value are recomputed on the relaxed set).

For every formula of the near-hull list (aggregate_umlip_relax.py: umlip_nearhull_ids.csv) the relaxed POSCARs are
read, grouped with pymatgen's StructureMatcher at the recovery tolerances (ltol 0.2, stol 0.3, angle 5, primitive
cell, scale, element comparator: a 38-atom and a 57-atom cell of one structure fall into one group), and each group
gets its medoid as representative (dedup_batch2.py's rule; singletons are their own group).

Outputs in --out-dir:
  groups.csv         one row per group: formula, family, batch_group, is_holdout, group_id, n_members, cells (atom
                     counts with multiplicities), n_cells, rep_material_id, rep_shard, rep_cell_atoms, rep_space_group,
                     rep_dE, dE_median, dE_min, dE_max, rep_file
  members.csv        material_id -> formula, group_id
  compositions.csv   one row per composition: n_nearhull, n_groups, support (the largest group), value (its median
                     dE), the largest group's representative and cell, the lowest dE of any group
  poscars/<formula>__g<k>.vasp   the representatives (relaxed structures)
  summary.txt
Usage (cluster, cpu job, env with pymatgen, from umlip_batch/):
  python regroup_relaxed.py --near ../batch2_score/umlip_relax/umlip_nearhull_ids.csv --relax-root ../batch2_score/umlip_relax
      --out-dir ../batch2_score/umlip_relax/regroup --workers 64 [--limit N]
"""
import argparse
import csv
import io
import os
import os.path as osp
import random
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

LTOL, STOL, ANGLE_TOL = 0.2, 0.3, 5.0


def medoid(members, matcher, rng):
    n = len(members)
    if n <= 2:
        return 0
    anchors = list(range(n)) if n <= 30 else rng.sample(range(n), 30)
    best, best_score = 0, None
    for i in range(n):
        tot, cnt = 0.0, 0
        for j in anchors:
            if j == i:
                continue
            d = matcher.get_rms_dist(members[i], members[j])
            if d is not None:
                tot += d[0]
                cnt += 1
        score = tot / cnt if cnt else float("inf")
        if best_score is None or score < best_score:
            best, best_score = i, score
    return best


def process_formula(task):
    formula, rows, relax_root, out_dir = task
    from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
    from pymatgen.io.vasp import Poscar
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    t0 = time.time()
    structs, failed = {}, []
    for r in rows:
        try:
            structs[r["material_id"]] = Poscar.from_file(osp.join(relax_root, r["relaxed_file"]), check_for_potcar=False, read_velocities=False).structure
        except Exception:  # noqa: BLE001
            failed.append(r["material_id"])
    info = {r["material_id"]: r for r in rows}
    ids = [r["material_id"] for r in rows if r["material_id"] in structs]
    matcher = StructureMatcher(ltol=LTOL, stol=STOL, angle_tol=ANGLE_TOL, primitive_cell=True, scale=True,
                               attempt_supercell=False, comparator=ElementComparator())
    groups = matcher.group_structures([structs[m] for m in ids])
    id_of = {id(structs[m]): m for m in ids}
    rng = random.Random(0)
    grows, mrows = [], []
    os.makedirs(osp.join(out_dir, "poscars"), exist_ok=True)
    for k, g in enumerate(sorted(groups, key=len, reverse=True), start=1):
        mids = [id_of[id(st)] for st in g]
        rep_i = medoid(g, matcher, rng)
        rep_mid, rep_st = mids[rep_i], g[rep_i]
        des = sorted(float(info[m]["mace_dE"]) for m in mids)
        cells = Counter(int(info[m]["cell_atoms"]) for m in mids)
        try:
            sg = SpacegroupAnalyzer(rep_st, symprec=0.1).get_space_group_symbol()
        except Exception:  # noqa: BLE001
            sg = ""
        stem = f"{formula}__g{k}"
        r0 = info[rep_mid]
        Poscar(rep_st, comment=f"{rep_mid} mace_relaxed dE={float(r0['mace_dE']):.4f} group {k}/{len(groups)} n={len(mids)}").write_file(
            osp.join(out_dir, "poscars", stem + ".vasp"))
        grows.append({"formula": formula, "family": r0["family"], "batch_group": r0["batch_group"], "is_holdout": r0["is_holdout"],
                      "group_id": k, "n_members": len(mids), "cells": " ".join(f"{c}x{n}" for c, n in sorted(cells.items())),
                      "n_cells": len(cells), "rep_material_id": rep_mid, "rep_shard": r0["shard"], "rep_cell_atoms": r0["cell_atoms"],
                      "rep_space_group": sg, "rep_dE": r0["mace_dE"], "dE_median": des[len(des) // 2], "dE_min": des[0], "dE_max": des[-1],
                      "rep_file": stem})
        mrows += [{"material_id": m, "formula": formula, "group_id": k} for m in mids]
    return grows, mrows, failed, time.time() - t0, len(ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--near", required=True)
    ap.add_argument("--relax-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N formulas (test)")
    a = ap.parse_args()
    by_formula = defaultdict(list)
    with io.open(a.near, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            by_formula[r["formula"]].append(r)
    formulas = sorted(by_formula, key=lambda f: -len(by_formula[f]))
    if a.limit:
        formulas = formulas[: a.limit]
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"regroup_relaxed.py: {sum(len(by_formula[f]) for f in formulas):,} near-hull structures of {len(formulas):,} compositions on {a.workers} workers", flush=True)
    tasks = [(f, by_formula[f], a.relax_root, a.out_dir) for f in formulas]
    t0 = time.time()
    all_groups, all_members, all_failed = [], [], []
    with Pool(a.workers) as pool:
        for i, (grows, mrows, failed, dt, n) in enumerate(pool.imap_unordered(process_formula, tasks), 1):
            all_groups += grows
            all_members += mrows
            all_failed += failed
            if i % 100 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} compositions, {len(all_groups):,} groups so far, {(time.time() - t0) / 60:.1f} min", flush=True)
    gcols = ["formula", "family", "batch_group", "is_holdout", "group_id", "n_members", "cells", "n_cells", "rep_material_id", "rep_shard",
             "rep_cell_atoms", "rep_space_group", "rep_dE", "dE_median", "dE_min", "dE_max", "rep_file"]
    all_groups.sort(key=lambda g: (g["formula"], g["group_id"]))
    with io.open(osp.join(a.out_dir, "groups.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=gcols)
        w.writeheader()
        w.writerows(all_groups)
    with io.open(osp.join(a.out_dir, "members.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["material_id", "formula", "group_id"])
        w.writeheader()
        w.writerows(all_members)
    # per composition: support = the largest group, value = its median dE
    comps = []
    for f in formulas:
        gs = [g for g in all_groups if g["formula"] == f]
        if not gs:
            continue
        top = max(gs, key=lambda g: (g["n_members"], -float(g["dE_median"])))
        comps.append({"formula": f, "family": top["family"], "batch_group": top["batch_group"], "is_holdout": top["is_holdout"],
                      "n_nearhull": sum(g["n_members"] for g in gs), "n_groups": len(gs), "support": top["n_members"],
                      "value": top["dE_median"], "support_cells": top["cells"], "support_rep": top["rep_material_id"],
                      "support_space_group": top["rep_space_group"], "lowest_group_dE_median": min(float(g["dE_median"]) for g in gs)})
    comps.sort(key=lambda c: (-c["support"], float(c["value"])))
    with io.open(osp.join(a.out_dir, "compositions.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comps[0].keys()) if comps else ["formula"])
        w.writeheader()
        w.writerows(comps)
    sizes = Counter(min(g["n_members"], 100) for g in all_groups)
    summary = (f"compositions {len(comps):,}; near-hull structures {len(all_members):,}; groups {len(all_groups):,} "
               f"(singletons {sizes.get(1, 0):,}, >= 100 members {sum(n for s, n in sizes.items() if s >= 100):,}); "
               f"groups spanning several cells {sum(1 for g in all_groups if g['n_cells'] > 1):,}; unreadable files {len(all_failed)}; "
               f"{(time.time() - t0) / 60:.1f} min")
    io.open(osp.join(a.out_dir, "summary.txt"), "w", encoding="utf-8", newline="\n").write(summary + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
