"""build_reps_scoreroot.py -- a one-shard score root of the 1,314 MACE-relaxed representatives (the medoids of the
regroup of 2026-10-21) in the mirror format of make_magscreen_input.py, so that the unchanged cluster driver
score_mag_batch.py scores them locally (the local screen of the 1,314 representatives, 2026-10-22).
Records: {material_id (the representative's id), formula_pretty, poscar (regroup/poscars/<rep_file>.vasp),
formation_energy_per_atom: null, energy_above_hull: null}; ids CSV (material_id, shard = 0).
Usage: python build_reps_scoreroot.py <umlip_relax dir> <score root to create>
"""
import csv
import io
import json
import os
import os.path as osp
import sys

root, out = sys.argv[1:3]
rows = list(csv.DictReader(io.open(osp.join(root, "regroup", "groups.csv"), encoding="utf-8", newline="")))
raw_dir = osp.join(out, "shard_000", "raw")
os.makedirs(raw_dir, exist_ok=True)
n, missing, ids = 0, [], set()
with io.open(osp.join(raw_dir, "generated_cifs.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
    for r in rows:
        p = osp.join(root, "regroup", "poscars", r["rep_file"] + ".vasp")
        if not osp.exists(p):
            missing.append(r["rep_file"]); continue
        if r["rep_material_id"] in ids:
            raise SystemExit(f"duplicate representative id {r['rep_material_id']}")
        ids.add(r["rep_material_id"])
        fh.write(json.dumps({"material_id": r["rep_material_id"], "formula_pretty": r["formula"],
                             "poscar": io.open(p, encoding="utf-8").read(),
                             "formation_energy_per_atom": None, "energy_above_hull": None}) + "\n")
        n += 1
with io.open(osp.join(out, "reps_ids.csv"), "w", encoding="utf-8", newline="\n") as fh:
    w = csv.writer(fh); w.writerow(["material_id", "shard"])
    for r in rows:
        if r["rep_file"] not in missing:
            w.writerow([r["rep_material_id"], 0])
print(f"groups {len(rows)}; records written {n}; missing files {len(missing)}; ids unique {len(ids) == n}")
