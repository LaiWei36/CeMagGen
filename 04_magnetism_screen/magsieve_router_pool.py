"""magsieve_router_pool.py -- MagSieve on the pool: the ordering router fitted on the deployed run's training features
(exactly as the companion paper's shortlist: features base+emb, gradient-boosted trees, class weight 'rare', budget
weight 0, random_state 23647), applied to the pool's features from magsieve_pool_pass.py, then the demote-only
selector (abstain 0, physical fallback) over the pool's candidate table. Produces the RANKED shortlist of the 1,314
representatives:
    undec_fu        the undecorated SD-ChemGNN prediction per formula unit (the reported value, never changed)
    rank_fu         the ranking score, min(|undec|, |routed candidate|), per formula unit
    undec_atom, rank_atom   the same per atom (divided by the atoms per formula unit), the ranking used here
    routed_cls, acted, abstained   the router's class, whether a demotion happened, or no action
joined with the regroup tables (formula, group, support, value). Writes magsieve_shortlist_2026-10-22.csv (every
representative, ranked by rank_atom) and prints the counts, the held-out phases, and the ranks at several sizes.
Usage: <ChemGNN env python> -B magsieve_router_pool.py <pool dir> <deployed feature dir> <groups.csv> <ranking csv> <out dir>
"""
import csv
import io
import os.path as osp
import sys

import numpy as np
import pandas as pd

ROOT = "<path to the project tree>"
sys.path.insert(0, ROOT + "/for_github/04_magsieve")
sys.path.insert(0, ROOT + "/for_github/03_sdchemgnn")
import ordering_router as RT  # noqa: E402
import magsieve_selector as SEL  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
pool_dir, feat_dir, groups_csv, ranking_csv, out = sys.argv[1:6]
G = ("base", "emb")
tr = RT.load_split(feat_dir, "train")
pool = RT.load_split(pool_dir, "pool")
print(f"router training rows {tr['n']:,} (4-class labels on {sum(1 for c in tr['cls'] if c in RT.CLASSES):,}); pool rows {pool['n']:,}; features {G}, "
      f"base dim {tr['groups']['base'].shape[1]}, emb dim {tr['groups']['emb'].shape[1]}")
clf, n_lab = RT.fit_router(tr, G, "gbm", 0.0, 1.0, "rare")
P = RT.proba(clf, pool, G)
np.savetxt(osp.join(out, "router_pool_proba.txt"), P, header=" ".join(RT.CLASSES), fmt="%.6f")
routed = np.array(RT.CLASSES)[P.argmax(1)]
from collections import Counter
print(f"router fitted on {n_lab:,} labelled rows; routed classes of the pool: {dict(Counter(routed))}")
print(f"candidate coverage by class: {pool['table'].coverage()}")

undec = pool["pred"]
kw = dict(abstain_below=0.0, demote_only=True, fallback=SEL.FALLBACK_PHYSICAL)
sel = SEL.select(undec, pool["table"], SEL.ProbRouter(P), **kw)
SEL.assert_invariants(sel, undec)
s = SEL.summarise(sel)
print(f"selector: acted (demoted) {s['acted']}, abstained {s['abstained']}, routed without demotion {s['routed_no_demotion']}; by class {s['by_class']}")
fm = SEL.select(undec, pool["table"], SEL.ConstantRouter(pool["n"], "FM"), **kw)
afm = SEL.select(undec, pool["table"], SEL.ConstantRouter(pool["n"], "AFM"), **kw)

ids = pd.read_csv(osp.join(pool_dir, "pool_ids.csv"))
assert list(ids.material_id) == list(pool["mid"])
grp = pd.read_csv(groups_csv)
comp = pd.read_csv(ranking_csv).set_index("formula")
d = ids.copy()
d["undec_fu"] = sel["reported"]
d["rank_fu"] = sel["rank"]
d["routed_cls"] = sel["cls"]
d["acted"] = sel["acted"]
d["abstained"] = sel["abstained"]
d["p_NM"], d["p_FM"], d["p_AFM"], d["p_FiM"] = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
d["rank_fu_constFM"] = fm["rank"]
d["rank_fu_constAFM"] = afm["rank"]
d["undec_atom"] = np.abs(d.undec_fu) / d.atoms_per_fu
d["rank_atom"] = d.rank_fu / d.atoms_per_fu
g = grp.set_index("rep_material_id")
for col in ("formula", "family", "is_holdout", "group_id", "n_members", "cells", "rep_space_group", "dE_median"):
    d[col] = d.material_id.map(g[col])
d["support"] = d.formula.map(comp.support)
d["value"] = d.formula.map(comp.value)
d["is_largest"] = d.material_id == d.formula.map(comp.support_rep)
d = d.sort_values(["rank_atom", "undec_atom"], ascending=False).reset_index(drop=True)
d.insert(0, "rank", np.arange(1, len(d) + 1))
d.to_csv(osp.join(out, "magsieve_shortlist_2026-10-22.csv"), index=False)

print("\n== demotions")
acted = d[d.acted]
print(f"demoted {len(acted)} of {len(d)} representatives; by routed class {dict(Counter(acted.routed_cls))}; "
      f"median drop {(acted.undec_atom - acted.rank_atom).median():.2f} muB/atom, max {(acted.undec_atom - acted.rank_atom).max():.2f}")
print("largest demotions (undecorated -> ranking score, muB/atom):")
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(acted.assign(drop=acted.undec_atom - acted.rank_atom).sort_values("drop", ascending=False).head(12)[
        ["rank", "formula", "n_members", "support", "value", "undec_atom", "rank_atom", "routed_cls", "p_AFM", "p_FiM"]].to_string(index=False))
print("\n== the held-out phases (largest groups): rank by the MagSieve score, undecorated and ranking moment per atom")
h = d[d.is_holdout & d.is_largest].sort_values("rank")
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(h[["rank", "formula", "support", "value", "undec_atom", "rank_atom", "routed_cls", "acted"]].to_string(index=False))
print("\n== the ranking at several sizes (representatives, compositions, largest groups, singletons; top-tier compositions)")
for k in (50, 100, 150, 200, 250, 300, 350, 400):
    t = d.head(k)
    print(f"  top {k:3d}: score at rank k {t.rank_atom.iloc[-1]:.3f} muB/atom; compositions {t.formula.nunique():3d}; largest groups {int(t.is_largest.sum()):3d}; "
          f"singletons {int((t.n_members == 1).sum()):3d}; in top-tier compositions {int((t.support >= 100).sum()):3d}; demoted among them {int(t.acted.sum()):3d}")
print("\n== top 40 by the MagSieve score")
with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
    print(d.head(40)[["rank", "formula", "family", "n_members", "support", "value", "rep_space_group", "undec_atom", "rank_atom", "routed_cls", "acted", "is_largest", "is_holdout"]].to_string(index=False))
print("\nwrote magsieve_shortlist_2026-10-22.csv and router_pool_proba.txt")
