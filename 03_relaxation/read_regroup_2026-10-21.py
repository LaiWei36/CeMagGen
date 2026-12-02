"""read_regroup_2026-10-21.py -- first reading of the MACE-relaxed batch after the regrouping (job 23108674):
the composition ranking (support, then value), the tiers, the compositions and groups below the MP (label) hull,
the held-out phases, the convergence of the representatives, and the formula-unit sizes for the magnetism domain.
Inputs: batch2_score/umlip_relax/regroup/{compositions,groups}.csv and umlip_relax_structures.csv.gz (the files of
2026-10-21). Writes ranking_2026-10-21.csv beside this script.
Usage: <conda python with pandas> read_regroup_2026-10-21.py <umlip_relax dir> <out dir>
"""
import os.path as osp
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
root, out = sys.argv[1:3]
comp = pd.read_csv(osp.join(root, "regroup", "compositions.csv"))
grp = pd.read_csv(osp.join(root, "regroup", "groups.csv"))
st = pd.read_csv(osp.join(root, "umlip_relax_structures.csv.gz"))
print(f"compositions {len(comp)}, groups {len(grp)}, structures {len(st):,} (near hull {int((st.mace_dE <= 0.10).sum()):,})")


def fu_atoms(formula):
    return sum(int(n) if n else 1 for _, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula))


comp["fu_atoms"] = comp.formula.map(fu_atoms)
comp = comp.sort_values(["support", "value"], ascending=[False, True]).reset_index(drop=True)
comp.insert(0, "rank", range(1, len(comp) + 1))
conv = st.set_index("material_id").converged
grp["rep_converged"] = grp.rep_material_id.map(conv)
comp["support_rep_converged"] = comp.support_rep.map(conv)
comp.to_csv(osp.join(out, "ranking_2026-10-21.csv"), index=False)

print("\n== tiers by support (compositions; novel = not a held-out phase)")
for lo, hi, lab in [(100, 10**9, ">= 100"), (10, 99, "10-99"), (2, 9, "2-9"), (1, 1, "1")]:
    m = (comp.support >= lo) & (comp.support <= hi)
    print(f"  support {lab:>7s}: {int(m.sum()):4d} compositions ({int((m & ~comp.is_holdout).sum())} novel); "
          f"value median {comp.value[m].median():+.3f}; below the hull {int((m & (comp.value < 0)).sum())}; "
          f"formula unit <= 24 atoms {int((m & (comp.fu_atoms <= 24)).sum())}")
print("\n== by family (compositions with support >= 100 / 10-99 / < 10; value median)")
for fam, g in comp.groupby("family"):
    print(f"  {fam:8s} n {len(g):3d}: >=100 {int((g.support >= 100).sum()):3d}, 10-99 {int(((g.support >= 10) & (g.support < 100)).sum()):3d}, "
          f"<10 {int((g.support < 10).sum()):3d}; value median {g.value.median():+.3f}; below hull {int((g.value < 0).sum())}")

print("\n== the held-out phases")
cols = ["rank", "formula", "support", "value", "support_cells", "support_space_group", "lowest_group_dE_median", "support_rep_converged"]
print(comp[comp.is_holdout][cols].to_string(index=False))

print("\n== top 40 by support, then value (novel and held-out)")
cols = ["rank", "formula", "family", "fu_atoms", "n_nearhull", "n_groups", "support", "value", "support_space_group", "lowest_group_dE_median", "support_rep_converged", "is_holdout"]
print(comp.head(40)[cols].to_string(index=False))

print("\n== below the hull")
neg_c = comp[comp.value < 0].sort_values("value")
print(f"compositions with value < 0: {len(neg_c)} (novel {int((~neg_c.is_holdout).sum())}); lowest value {comp.value.min():+.3f}")
print(neg_c.head(20)[["rank", "formula", "family", "support", "value", "support_cells", "support_space_group", "is_holdout"]].to_string(index=False))
neg_g = grp[grp.dE_median < 0]
print(f"\ngroups with median dE < 0: {len(neg_g)} in {neg_g.formula.nunique()} compositions; members {int(neg_g.n_members.sum()):,}")
deep = grp[grp.dE_median < -0.10]
print(f"groups with median dE < -0.10: {len(deep)} in {deep.formula.nunique()} compositions; members {int(deep.n_members.sum()):,}")
if len(deep):
    print(deep.sort_values("dE_median")[["formula", "family", "n_members", "cells", "rep_space_group", "dE_median", "dE_min", "rep_converged"]].head(15).to_string(index=False))
s_neg = st[st.mace_dE < 0]
print(f"\nstructures with dE < 0: {len(s_neg):,} in {s_neg.formula.nunique()} compositions; < -0.05: {int((st.mace_dE < -0.05).sum()):,}; "
      f"< -0.10: {int((st.mace_dE < -0.10).sum()):,} in {st[st.mace_dE < -0.10].formula.nunique()} compositions; lowest {st.mace_dE.min():+.3f}")

print("\n== convergence of the representatives")
print(f"groups whose representative converged: {int(grp.rep_converged.sum()):,} of {len(grp):,}; "
      f"largest-group representatives converged: {int(comp.support_rep_converged.sum())} of {len(comp)}; "
      f"among support >= 100: {int(comp[comp.support >= 100].support_rep_converged.sum())} of {int((comp.support >= 100).sum())}")
print("\n== formula units (atoms) of the compositions, for the 24-atom magnetism domain")
print(f"  <= 24 atoms: {int((comp.fu_atoms <= 24).sum())} of {len(comp)} compositions; among support >= 100: "
      f"{int((comp[comp.support >= 100].fu_atoms <= 24).sum())} of {int((comp.support >= 100).sum())}")
print("\nwrote ranking_2026-10-21.csv")
