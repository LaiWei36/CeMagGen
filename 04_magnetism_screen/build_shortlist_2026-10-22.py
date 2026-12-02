"""build_shortlist_2026-10-22.py -- the magnetism shortlist of the batch under the decisions of 2026-10-22: MagSieve
variant B (the rare-earth-against-transition-metals split as the ferrimagnetic candidate) ranked by the selector's
score per atom, and the CeFe2 YARDSTICK: every representative ranked at or above the largest group of the held-out
CeFe2 is in the shortlist. The seven held-out phases are carried as controls whether or not they are inside.
Writes shortlist_B_CeFe2_2026-10-22.csv: one row per shortlisted representative (and per control outside the
shortlist, flagged), in rank order, with the group, the support and value of the composition, the undecorated
moment, the ranking score, the routed class and the demotion flag.
Usage: <python with pandas> build_shortlist_2026-10-22.py <variant B shortlist csv> <out csv>
"""
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
src, out = sys.argv[1:3]
d = pd.read_csv(src).sort_values("rank")
yard = d[(d.formula == "CeFe2") & d.is_holdout & d.is_largest]
assert len(yard) == 1
k = int(yard["rank"].iloc[0]); score_k = float(yard.rank_atom.iloc[0])
sl = d[d["rank"] <= k].copy()
sl["control"] = sl.is_holdout
outside = d[(d["rank"] > k) & d.is_holdout & d.is_largest].copy()
outside["control"] = True
sel = pd.concat([sl, outside]).sort_values("rank")
sel["in_shortlist"] = sel["rank"] <= k
cols = ["rank", "in_shortlist", "control", "material_id", "formula", "family", "group_id", "n_members", "cells", "rep_space_group", "dE_median",
        "support", "value", "is_largest", "n_atoms", "atoms_per_fu", "z_fu", "undec_fu", "undec_atom", "rank_fu", "rank_atom", "routed_cls", "acted", "is_holdout"]
sel[cols].to_csv(out, index=False)
print(f"yardstick CeFe2: rank {k}, score {score_k:.3f} muB/atom")
print(f"shortlist: {len(sl)} representatives in {sl.formula.nunique()} compositions; largest groups {int(sl.is_largest.sum())} "
      f"({int((sl.is_largest & (sl.support >= 100)).sum())} top tier, {int((sl.is_largest & (sl.support >= 10) & (sl.support < 100)).sum())} support 10-99, "
      f"{int((sl.is_largest & (sl.support < 10)).sum())} below 10); singletons {int((sl.n_members == 1).sum())}; demoted {int(sl.acted.sum())}; "
      f"held-out inside {int(sl.is_holdout.sum())} ({', '.join(sl[sl.is_holdout].formula)})")
print(f"controls outside the shortlist: {len(outside)} ({', '.join(f'{f} rank {r}' for f, r in zip(outside.formula, outside['rank']))})")
print(f"package rows: {len(sel)}")
print("by family:", dict(sl.family.value_counts()))
print("score at ranks 1/50/100/200/300/371:", [round(float(sl.rank_atom.iloc[i - 1]), 3) for i in (1, 50, 100, 200, 300, k)])
print("novel compositions in the shortlist by their best rank (first 40):")
best = sl[~sl.is_holdout].groupby("formula").agg(best_rank=("rank", "min"), n_reps=("rank", "size"), support=("support", "first"), value=("value", "first"),
                                                best_score=("rank_atom", "max")).sort_values("best_rank")
with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
    print(best.head(40).to_string())
print(f"wrote {out}")
