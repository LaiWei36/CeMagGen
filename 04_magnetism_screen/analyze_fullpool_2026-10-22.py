"""analyze_fullpool_2026-10-22.py -- the SD-ChemGNN screen (undecorated, deployed no-R2 weights) of ALL 25,740 near-hull
MACE-relaxed structures, scored locally with the unchanged driver over the cluster's mirror (191 shards). Checks the
integrity of the output, compares the 1,314 group representatives with the earlier local run of the same model, and
summarizes the pool for the Methods and Results: the moment per atom by family and by support tier, the share at or
above the yardstick level (CeFe2's own undecorated moment per atom), the spread within groups, and the held-out
phases' full groups. Writes fullpool_predictions_2026-10-22.csv.gz (all rows joined with family, group and support).
Usage: <python with pandas> analyze_fullpool_2026-10-22.py <umlip_relax dir> <reps shard_000_mag.csv> <ranking csv> <out dir>
"""
import glob
import os.path as osp
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
root, reps_csv, ranking_csv, out = sys.argv[1:5]
files = sorted(glob.glob(osp.join(root, "magscreen", "shard_*_mag.csv")))
p = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
near = pd.read_csv(osp.join(root, "umlip_nearhull_ids.csv"))
print(f"shard tables {len(files)}; predictions {len(p):,}; near-hull ids {len(near):,}; ids unique {p.material_id.is_unique}; "
      f"same id set {set(p.material_id) == set(near.material_id)}; y finite {np.isfinite(p.y_fu).all()}; negative signed {int((p.y_fu < 0).sum())}")
st = pd.read_csv(osp.join(root, "umlip_relax_structures.csv.gz")).set_index("material_id")
mem = pd.read_csv(osp.join(root, "regroup", "members.csv")).set_index("material_id")
comp = pd.read_csv(ranking_csv).set_index("formula")
p["family"] = p.material_id.map(st.family)
p["mace_dE"] = p.material_id.map(st.mace_dE)
p["converged"] = p.material_id.map(st.converged)
p["formula"] = p.material_id.map(mem.formula)
p["group_id"] = p.material_id.map(mem.group_id)
p["support"] = p.formula.map(comp.support)
p["is_holdout"] = p.formula.map(comp.is_holdout)
p.to_csv(osp.join(out, "fullpool_predictions_2026-10-22.csv.gz"), index=False)

reps = pd.read_csv(reps_csv).set_index("material_id")
j = p.set_index("material_id").loc[reps.index]
d = (j.y_fu - reps.y_fu).abs()
print(f"\n== the 1,314 representatives against the earlier local run: matched {len(j)}, |y_fu diff| median {d.median():.2e}, max {d.max():.2e} muB/f.u.")

T_YARD = float(j.loc[comp.loc["CeFe2", "support_rep"], "mu_per_atom"])
print(f"\n== moment per atom over the {len(p):,} near-hull structures (undecorated screen); yardstick level = CeFe2's largest group, {T_YARD:.3f} muB/atom")
q = p.mu_per_atom.quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
print("percentiles 10/25/50/75/90/99:", ", ".join(f"{v:.2f}" for v in q), f"; max {p.mu_per_atom.max():.2f}")
print(f"at or above the yardstick: {int((p.mu_per_atom >= T_YARD).sum()):,} ({100 * (p.mu_per_atom >= T_YARD).mean():.1f} %) in {p[p.mu_per_atom >= T_YARD].formula.nunique()} compositions")
print("\nby family (n, median, share at or above the yardstick):")
for fam, g in p.groupby("family"):
    print(f"  {fam:8s} n {len(g):6,d}: median {g.mu_per_atom.median():.2f}; above {100 * (g.mu_per_atom >= T_YARD).mean():5.1f} %")
print("\nby support tier of the composition:")
for lo, hi, lab in [(100, 10**9, ">= 100"), (10, 99, "10-99"), (2, 9, "2-9"), (1, 1, "1")]:
    g = p[(p.support >= lo) & (p.support <= hi)]
    print(f"  support {lab:>7s}: n {len(g):6,d}; median {g.mu_per_atom.median():.2f}; above {100 * (g.mu_per_atom >= T_YARD).mean():5.1f} %")
print("\n== spread within groups (groups with at least 10 members)")
gs = p.groupby(["formula", "group_id"]).mu_per_atom.agg(["size", "median", "std", "min", "max"])
big = gs[gs["size"] >= 10]
print(f"groups {len(gs):,}, with >= 10 members {len(big):,}: std median {big['std'].median():.3f}, p90 {big['std'].quantile(0.9):.3f} muB/atom; "
      f"range (max-min) median {(big['max'] - big['min']).median():.3f}, p90 {(big['max'] - big['min']).quantile(0.9):.3f}")
side = ((big["min"] >= T_YARD) | (big["max"] < T_YARD))
print(f"groups whose members all fall on one side of the yardstick: {int(side.sum())} of {len(big)} ({100 * side.mean():.1f} %)")
print("\n== the held-out phases, all near-hull members of their largest group")
for f in ("Ce2Fe17", "Ce2Co17", "CeCo5", "CeFe2", "Ce2Co7", "CeCo3", "CeCo2"):
    g = p[(p.formula == f)]
    lg = g[g.group_id == g.group_id.value_counts().idxmax()]
    print(f"  {f:8s}: largest group n {len(lg):3d}: median {lg.mu_per_atom.median():.3f}, min {lg.mu_per_atom.min():.3f}, max {lg.mu_per_atom.max():.3f} muB/atom "
          f"(all groups n {len(g)})")
print("\nwrote fullpool_predictions_2026-10-22.csv.gz")
