"""make_magscreen_input.py -- a mirror score root of RELAXED structures for the unchanged magnetism driver
(score_mag_batch.py), so that SD-ChemGNN scores the MACE-relaxed near-hull structures (2026-10-17).

For every shard it writes <out>/shard_NNN/raw/generated_cifs.jsonl with the records
{material_id, formula_pretty, poscar (the relaxed structure), formation_energy_per_atom: null, energy_above_hull: null}
for the near-hull ids of that shard, and <out>/magscreen_relaxed_ids.csv (material_id, shard) for the driver's --ids.
The driver then runs as before:
  python score_mag_batch.py --release-dir sdchemgnn_release --score-root batch2_score/umlip_relax/magscreen_in
      --ids batch2_score/umlip_relax/magscreen_in/magscreen_relaxed_ids.csv --out-dir batch2_score/umlip_relax/magscreen
      --shards 0-19 --workers 16 --batch-size 256
Usage (any env with pandas, from umlip_batch/):
  python make_magscreen_input.py --near ../batch2_score/umlip_relax/umlip_nearhull_ids.csv --relax-root ../batch2_score/umlip_relax
      --out ../batch2_score/umlip_relax/magscreen_in
"""
import argparse
import io
import json
import os
import os.path as osp
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--near", required=True)
ap.add_argument("--relax-root", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
near = pd.read_csv(a.near)
n_written = 0
missing = []
for shard, g in near.groupby("shard"):
    d = osp.join(a.out, f"shard_{int(shard):03d}", "raw")
    os.makedirs(d, exist_ok=True)
    with io.open(osp.join(d, "generated_cifs.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for t in g.itertuples():
            p = osp.join(a.relax_root, t.relaxed_file)
            if not osp.exists(p):
                missing.append(t.material_id)
                continue
            fh.write(json.dumps({"material_id": t.material_id, "formula_pretty": t.formula, "poscar": io.open(p, encoding="utf-8").read(),
                                 "formation_energy_per_atom": None, "energy_above_hull": None}) + "\n")
            n_written += 1
near[~near.material_id.isin(missing)][["material_id", "shard"]].to_csv(osp.join(a.out, "magscreen_relaxed_ids.csv"), index=False, lineterminator="\n")
print(f"mirror written: {n_written:,} relaxed records in {near.shard.nunique()} shards under {a.out}; relaxed files missing {len(missing)}; ids -> magscreen_relaxed_ids.csv")
