"""make_valid_ids.py -- the list of structures the magnetism screen scores: every structure of batch 2 that is
valid on the four criteria and screened for energy (167,823; every valid structure is screened, verified
2026-10-10). Written from batch2_score/batch2_structures.csv.gz to
batch2_score/magscreen_valid_ids_2026-10-10.csv (material_id, shard, formula, cellcomp, cell_atoms,
is_holdout, dE) for upload to the cluster. Run (hull_env): python -B make_valid_ids.py
"""
import hashlib
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BS = "<path to the project tree>/CIF_LLaMA/structure_generation/batch2_score"
s = pd.read_csv(f"{BS}/batch2_structures.csv.gz",
                usecols=["material_id", "shard", "formula", "cellcomp", "cell_atoms", "is_holdout", "verdict", "screen_status", "dE"])
v = s[(s.verdict == "valid") & (s.screen_status == "screened")].copy()
assert len(v) == 167823, len(v)
assert v.material_id.is_unique
v = v.sort_values(["shard", "material_id"])
out = f"{BS}/magscreen_valid_ids_2026-10-10.csv"
v[["material_id", "shard", "formula", "cellcomp", "cell_atoms", "is_holdout", "dE"]].to_csv(out, index=False, lineterminator="\n")
per = v.groupby("shard").size()
print(f"{len(v):,} valid screened structures over {v.shard.nunique()} shards; per shard min {per.min()}, median {per.median():.0f}, max {per.max()}")
print(f"compositions {v.formula.nunique():,}; cells {v.cellcomp.nunique():,}; within 0.10 of the hull {(v.dE <= 0.10).sum():,}")
print(f"written {out}; md5 {hashlib.md5(open(out, 'rb').read()).hexdigest()}")
