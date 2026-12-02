"""compute_rebase2_2026-10-26.py -- the numbers of Results 3.4 to 3.7 of the draft of 26 October 2026, from
the local mirrors of the relaxed batch (umlip_relax_structures.csv.gz, umlip_nearhull_ids.csv, regroup/), the ranking of
2026-10-21, the full-pool SD-ChemGNN predictions and the MagSieve ranks of 2026-10-22, the DFT comparison of 2026-10-26 and
the MP reference phases of the scope-1 package. Prints a log (redirect it) and writes the table CSVs into the output folder:
heldout_table_2026-10-26.csv (Results 3.5), toptier_2026-10-26.csv (all top-tier compositions, the SI table) and
table6_2026-10-26.csv (the top-tier novel compositions within two bars, Results 3.6), bins_2026-10-26.csv and
families_2026-10-26.csv (Results 3.4), below_hull_2026-10-26.csv. Read-only on every input. ChemGNN env, -I -B.

Usage: python compute_rebase2_2026-10-26.py <project root> <output dir>
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT, OUT = sys.argv[1:3]
SG = os.path.join(ROOT, "CIF_LLaMA", "structure_generation")
UR = os.path.join(SG, "batch2_score", "umlip_relax")
VR = os.path.join(ROOT, "<top-level folder>", "second manuscript draft", "verification_records")
REF = os.path.join(SG, "batch2_score", "dft_scope1_2026-09-28")
BAR, TWO = 0.02, 0.04
WINDOW = 0.10
CONV_CELLS = {"1:5": [6], "2:17": [38, 57], "1:12": [26], "6:13:1": [80], "1:13": [112], "2:7": [36, 54], "1:3": [36], "1:2": [24]}
FAMILY_SG = {"1:5": ["P6/mmm"], "2:17": ["R-3m", "P6_3/mmc"], "1:12": ["I4/mmm"], "6:13:1": ["I4/mcm"], "1:13": ["Fm-3c"],
             "2:7": ["P6_3/mmc", "R-3m"], "1:3": ["R-3m"], "1:2": ["Fd-3m"]}
FAM_ORDER = ["1:5", "2:17", "1:12", "6:13:1", "1:13", "2:7", "1:3", "1:2", "other"]

d = pd.read_csv(os.path.join(UR, "umlip_relax_structures.csv.gz"))
n = pd.read_csv(os.path.join(UR, "umlip_nearhull_ids.csv"))
g = pd.read_csv(os.path.join(UR, "regroup", "groups.csv"))
comp = pd.read_csv(os.path.join(UR, "regroup", "compositions.csv"))
r = pd.read_csv(os.path.join(VR, "umlip_batch_results_2026-10-21", "ranking_2026-10-21.csv"))
fp = pd.read_csv(os.path.join(VR, "magscreen_fullpool_2026-10-22", "fullpool_predictions_2026-10-22.csv.gz"))
ms = pd.read_csv(os.path.join(VR, "magsieve_reps_2026-10-22", "retm", "magsieve_shortlist_2026-10-22.csv"))
c = pd.read_csv(os.path.join(VR, "dft_shortlist_2026-10-26", "compare_shortlist_dft_2026-10-26.csv"))
ref = pd.read_csv(os.path.join(REF, "reference_phases.csv"))
tpl_csv = os.path.join(OUT, "templates", "templates_2026-10-26.csv")
tpl = pd.read_csv(tpl_csv) if os.path.exists(tpl_csv) else None
assert len(d) == 167823 and len(n) == 25740 and len(g) == 1314 and len(r) == 441 and len(ms) == 1314 and len(c) == 374
d["converged"] = d.converged.astype(bool)
dd = d.set_index("material_id")


def pct(x, m):
    return 100.0 * x / m


def parse_cells(s):
    out = {}
    for tok in str(s).split():
        a, b = tok.split("x")
        out[int(a)] = int(b)
    return out


def main_cell(s):
    cc = parse_cells(s)
    return max(cc, key=lambda k: (cc[k], -k))


def is_recovery(fam, cell):
    return any(cell % cv == 0 for cv in CONV_CELLS.get(fam, []))


print("=" * 100)
print("== 3.4 RELAXATION OF THE BATCH")
conv = d.converged
rel = -d.released_per_atom
print(f"structures {len(d):,}; converged {conv.sum():,} ({pct(conv.sum(), len(d)):.1f} %); steps median {d.steps.median():.0f}; "
      f"errors {d.error.notna().sum()}; GPU-hours (aggregation log) 156.8")
print(f"released energy (magnitude, eV/atom): median {rel.median():.3f}, p10 {rel.quantile(.1):.3f}, p90 {rel.quantile(.9):.3f}, "
      f"max {rel.max():.3f}")
print(f"largest displacement (A): median {d.max_disp_A.median():.2f}, p10 {d.max_disp_A.quantile(.1):.2f}, p90 {d.max_disp_A.quantile(.9):.2f}")
print(f"volume change (%): median {d.dvol_pct.median():+.1f}, p10 {d.dvol_pct.quantile(.1):+.1f}, p90 {d.dvol_pct.quantile(.9):+.1f}")
print(f"contacts below 2.2 A: before {(d.min_dist0_A < 2.2).sum():,} ({pct((d.min_dist0_A < 2.2).sum(), len(d)):.1f} %), "
      f"after {(d.min_dist1_A < 2.2).sum():,} ({pct((d.min_dist1_A < 2.2).sum(), len(d)):.1f} %); "
      f"shortest distance after relaxation: median {d.min_dist1_A.median():.2f} A")
q = d.mace_dE.quantile([.1, .25, .5, .75, .9])
print(f"dE on the MP hull (eV/atom): p10 {q[.1]:+.3f}, p25 {q[.25]:+.3f}, median {q[.5]:+.3f}, p75 {q[.75]:+.3f}, p90 {q[.9]:+.3f}; "
      f"min {d.mace_dE.min():+.3f}")
for cut in (0.0, BAR, TWO, WINDOW):
    sel = d.mace_dE <= cut
    print(f"  dE <= {cut:.2f}: {sel.sum():,} structures ({pct(sel.sum(), len(d)):.1f} %) in {d.loc[sel, 'formula'].nunique()} compositions")
print(f"compositions with at least one valid structure: {d.formula.nunique():,} of 2,772; with at least one within the window: "
      f"{n.formula.nunique()}; within the window and converged: {d.loc[(d.mace_dE <= WINDOW) & conv, 'formula'].nunique()}")
print(f"the near-hull pool: {len(n):,} structures, converged {int(dd.loc[n.material_id, 'converged'].sum()):,}")
print(f"unconverged structures within the window: {int((~dd.loc[n.material_id, 'converged']).sum())}")
conv_only = d[conv]
print(f"converged structures only: {len(conv_only):,}; within the window {(conv_only.mace_dE <= WINDOW).sum():,}")

bins = [(4, 20), (21, 40), (41, 60), (61, 80), (81, 100), (101, 112)]
rows = []
for lo, hi in bins:
    s = d[(d.cell_atoms >= lo) & (d.cell_atoms <= hi)]
    w = s.mace_dE <= WINDOW
    rows.append(dict(cell=f"{lo} to {hi}", n=len(s), converged_pct=pct(s.converged.sum(), len(s)), released_median=-s.released_per_atom.median(),
                     disp_median=s.max_disp_A.median(), dvol_median=s.dvol_pct.median(), within=int(w.sum()), within_pct=pct(w.sum(), len(s)),
                     compositions_within=s.loc[w, "formula"].nunique(), compositions=s.formula.nunique()))
b = pd.DataFrame(rows)
print("by cell size:")
print(b.round(3).to_string(index=False))
b.to_csv(os.path.join(OUT, "bins_2026-10-26.csv"), index=False)

rows = []
for fam in FAM_ORDER:
    s = d[d.family == fam]
    w = s.mace_dE <= WINDOW
    rows.append(dict(family=fam, n=len(s), converged_pct=pct(s.converged.sum(), len(s)), within=int(w.sum()), within_pct=pct(w.sum(), len(s)),
                     compositions=s.formula.nunique(), compositions_within=s.loc[w, "formula"].nunique(),
                     contacts_after=int((s.min_dist1_A < 2.2).sum()), dE_median=s.mace_dE.median(),
                     pool_share_pct=pct(w.sum(), len(n))))
f = pd.DataFrame(rows)
print("by family:")
print(f.round(3).to_string(index=False))
f.to_csv(os.path.join(OUT, "families_2026-10-26.csv"), index=False)
print(f"compositions by family (with at least one valid structure): {d.groupby('family').formula.nunique().to_dict()}")
print(f"pool by cell size: {n.cell_atoms.apply(lambda x: next(f'{lo}-{hi}' for lo, hi in bins if lo <= x <= hi)).value_counts().sort_index().to_dict()}")

print("below the hull (dE <= 0), by composition:")
bh = d[d.mace_dE <= 0].groupby("formula").agg(n=("mace_dE", "size"), min_dE=("mace_dE", "min"), median_dE=("mace_dE", "median"),
                                                family=("family", "first")).sort_values("min_dE")
print(bh.round(3).to_string())
bh.to_csv(os.path.join(OUT, "below_hull_2026-10-26.csv"))

print("the checks of the potential restated: DFT against MACE at the same cells on the 374 (compare CSV):")
dm = c.dft_minus_mace_Ef
print(f"  mean abs {dm.abs().mean():.4f}, median {dm.median():+.4f}, p10 {dm.quantile(.1):+.4f}, p90 {dm.quantile(.9):+.4f}, "
      f"Spearman E_f {c.dft_Ef.corr(c.mace_Ef_eV_per_atom, method='spearman'):.3f}, dE {c.dft_dE_labelhull.corr(c.mace_dE_eV_per_atom, method='spearman'):.3f}")

print("=" * 100)
print("== 3.5 HELD-OUT PHASES")
cases = [("CeCo5", 6, "P6/mmm", "mp-764", "CaCu5"), ("Ce2Co17", 57, "R-3m", "mp-1105572", "Th2Zn17"), ("Ce2Co17", 38, "P6_3/mmc", "mp-2216", "Th2Ni17"),
         ("Ce2Fe17", 57, "R-3m", "mp-654", "Th2Zn17"), ("Ce2Fe17", 38, "P6_3/mmc", "mp-1195962", "Th2Ni17"), ("CeCo3", 36, "R-3m", "mp-570872", "PuNi3"),
         ("Ce2Co7", 36, "P6_3/mmc", "mp-1196386", "Ce2Ni7"), ("Ce2Co7", 54, "R-3m", "mp-1188550", "Gd2Co7"), ("CeFe2", 24, "Fd-3m", "mp-204", "MgCu2"),
         ("CeCo2", 24, "Fd-3m", "mp-1112", "MgCu2")]
g["main_cell"] = g.cells.apply(main_cell)
mpvol = dict(zip(ref.mp_id, ref.mp_volume_A3_per_atom))
mpef = dict(zip(ref.mp_id, ref.mp_formation_energy_eV_per_atom))
if tpl is not None:
    for _, t in tpl.iterrows():
        mpvol.setdefault(t.mp_id, t.vol_per_atom)
rows = []
for fml, na, sgs, mpid, typ in cases:
    gg = g[(g.formula == fml) & (g.main_cell == na) & (g.rep_space_group == sgs)].sort_values("n_members", ascending=False)
    if gg.empty:
        print(f"{fml} {na} {sgs}: NO GROUP")
        continue
    row = gg.iloc[0]
    vrep = dd.loc[row.rep_material_id, "vol1_per_atom"]
    v_mp = mpvol.get(mpid, np.nan)
    cc = c[(c.formula == fml) & (c.cell_atoms == na) & (c.control)]
    dft_dE = cc.dft_dE_labelhull.iloc[0] if len(cc) else np.nan
    dft_Ef = cc.dft_Ef.iloc[0] if len(cc) else np.nan
    N = int(cc.N.iloc[0]) if len(cc) else -1
    total_in_window = int((n.formula == fml).sum())
    rows.append(dict(phase=fml, type=typ, cell=na, space_group=sgs, members=int(row.n_members), cells=row.cells, dE=row.dE_median,
                     dE_min=row.dE_min, dE_max=row.dE_max, vol_rep=vrep, vol_mp=v_mp, dvol_vs_mp_pct=100 * (vrep / v_mp - 1) if v_mp == v_mp else np.nan,
                     dft_N=N, dft_dE=dft_dE, dft_Ef=dft_Ef, mp_Ef=mpef.get(mpid, np.nan), mp_id=mpid, in_window_all_cells=total_in_window,
                     rep=row.rep_material_id, rep_converged=bool(dd.loc[row.rep_material_id, "converged"])))
h = pd.DataFrame(rows)
print(h.round(4).to_string(index=False))
h.to_csv(os.path.join(OUT, "heldout_table_2026-10-26.csv"), index=False)
print("other near-hull groups of the held-out phases with at least 10 members (type, cell, members, dE):")
ho = g[g.is_holdout & (g.n_members >= 10)].sort_values(["formula", "n_members"], ascending=[True, False])
print(ho[["formula", "cells", "main_cell", "rep_space_group", "n_members", "dE_median", "dE_min"]].round(4).to_string(index=False))
print("held-out phases in the ranking (support, value):")
print(r[r.is_holdout][["rank", "formula", "support", "value", "support_cells", "support_space_group", "n_nearhull", "n_groups"]].round(4).to_string(index=False))
print("near-hull members of the held-out phases by cell (all groups):")
hn = n[n.is_holdout].groupby(["formula", "cell_atoms"]).size()
print(hn.to_string())

print("=" * 100)
print("== 3.6 RANKING OF THE COMPOSITIONS")
r["tier"] = pd.cut(r.support, [0, 1, 9, 99, 10 ** 6], labels=["1", "2-9", "10-99", ">=100"])
print("tiers (compositions): " + str(r.tier.value_counts().sort_index().to_dict()))
print("tiers, novel: " + str(r[~r.is_holdout].tier.value_counts().sort_index().to_dict()) + "; held-out: " + str(r[r.is_holdout].tier.value_counts().sort_index().to_dict()))
top = r[r.support >= 100].copy()
mu = dict(zip(fp.material_id, fp.mu_per_atom))
mrank = dict(zip(ms.material_id, ms["rank"]))
mscore = dict(zip(ms.material_id, ms.undec_atom))
top["main_cell"] = top.support_cells.apply(main_cell)
top["spanning"] = top.support_cells.apply(lambda s: len(parse_cells(s)) > 1)
top["recovery_cell"] = [is_recovery(fm, cl) for fm, cl in zip(top.family, top.main_cell)]
top["sg_family"] = [sg in FAMILY_SG.get(fm, []) for fm, sg in zip(top.family, top.support_space_group)]
top["mu_per_atom"] = top.support_rep.map(mu)
top["magsieve_rank"] = top.support_rep.map(mrank)
top["in_shortlist"] = top.magsieve_rank <= 371
top["has_Cu"] = top.formula.str.contains("Cu")
top = top.sort_values(["support", "value"], ascending=[False, True])
print(f"top tier: {len(top)} compositions ({(~top.is_holdout).sum()} novel, {top.is_holdout.sum()} held-out); value median {top.value.median():+.3f}, "
      f"p10 {top.value.quantile(.1):+.3f}, p90 {top.value.quantile(.9):+.3f}; within one bar {(top.value <= BAR).sum()}, within two bars {(top.value <= TWO).sum()}, "
      f"below the hull {(top.value < 0).sum()}; at a recovery cell {top.recovery_cell.sum()}; family space group {top.sg_family.sum()}; "
      f"in the shortlist {top.in_shortlist.sum()}; with Cu {top.has_Cu.sum()}")
print("top tier by family: " + str(top.family.value_counts().to_dict()))
print("top tier novel within two bars by family: " + str(top[(~top.is_holdout) & (top.value <= TWO)].family.value_counts().to_dict()))
cols = ["rank", "formula", "family", "is_holdout", "main_cell", "spanning", "support_space_group", "support", "value", "mu_per_atom", "magsieve_rank", "in_shortlist",
        "support_cells", "n_nearhull", "n_groups", "fu_atoms", "support_rep", "support_rep_converged", "recovery_cell", "sg_family"]
print(top[cols].round(4).to_string(index=False))
top[cols].to_csv(os.path.join(OUT, "toptier_2026-10-26.csv"), index=False)
t6 = top[(~top.is_holdout) & (top.value <= TWO)].sort_values(["value", "support"], ascending=[True, False])
print(f"TABLE 6 (top-tier novel within two bars, {len(t6)} rows, sorted by value):")
print(t6[cols].round(4).to_string(index=False))
t6[cols].to_csv(os.path.join(OUT, "table6_2026-10-26.csv"), index=False)
print("family readings: the held-out value against the novel top-tier values of the family:")
for fam in FAM_ORDER:
    s = top[top.family == fam]
    ho = s[s.is_holdout]
    nv = s[~s.is_holdout]
    if len(s) == 0:
        continue
    print(f"  {fam:7} held-out: " + ", ".join(f"{a} {v:+.3f}" for a, v in zip(ho.formula, ho.value)) + f" | novel {len(nv)}: "
          + ", ".join(f"{a} {v:+.3f} ({sp})" for a, v, sp in zip(nv.formula, nv.value, nv.support)))
print("the 1:12 and 1:13 families at every tier (support, value, cell, space group):")
for fam in ("1:12", "1:13"):
    s = r[r.family == fam].sort_values("support", ascending=False)
    print(f"  {fam}: " + "; ".join(f"{a} {sp} {v:+.3f} {cl} {sg}" for a, sp, v, cl, sg in zip(s.formula, s.support, s.value, s.support_cells, s.support_space_group)))
print("copper-bearing compositions in the top tier: " + "; ".join(f"{a} {v:+.3f} ({sp}, {fm})" for a, v, sp, fm in
                                                                 zip(top[top.has_Cu].formula, top[top.has_Cu].value, top[top.has_Cu].support, top[top.has_Cu].family)))
print("compositions below the hull by value (any support): ")
print(r[r.value < 0][["rank", "formula", "family", "support", "value", "support_cells", "support_space_group", "is_holdout"]].round(4).to_string(index=False))
print("copper-free 2:17 and 1:5 novel compositions in the top tier: " + "; ".join(
    f"{a} {v:+.3f} ({sp})" for a, v, sp in zip(top[(~top.has_Cu) & (~top.is_holdout) & top.family.isin(['2:17', '1:5'])].formula,
                                               top[(~top.has_Cu) & (~top.is_holdout) & top.family.isin(['2:17', '1:5'])].value,
                                               top[(~top.has_Cu) & (~top.is_holdout) & top.family.isin(['2:17', '1:5'])].support)))
print("novel compositions with support >= 100 and value within one bar: " + "; ".join(
    f"{a} {v:+.3f} ({sp})" for a, v, sp in zip(top[(~top.is_holdout) & (top.value <= BAR)].formula, top[(~top.is_holdout) & (top.value <= BAR)].value,
                                               top[(~top.is_holdout) & (top.value <= BAR)].support)))
print("support 10-99 novel compositions within two bars: " + "; ".join(
    f"{a} {v:+.3f} ({sp})" for a, v, sp in zip(r[(r.support.between(10, 99)) & (~r.is_holdout) & (r.value <= TWO)].formula,
                                               r[(r.support.between(10, 99)) & (~r.is_holdout) & (r.value <= TWO)].value,
                                               r[(r.support.between(10, 99)) & (~r.is_holdout) & (r.value <= TWO)].support)))
print(f"lowest group below the largest: compositions where lowest_group_dE_median < value - 0.02: {(r.lowest_group_dE_median < r.value - 0.02).sum()}")

print("=" * 100)
print("== 3.7 DISTINCT STRUCTURES")
g["rep_converged"] = g.rep_material_id.map(dd.converged)
g["recovery_cell"] = [is_recovery(fm, cl) for fm, cl in zip(g.family, g.main_cell)]
g["sg_family"] = [sg in FAMILY_SG.get(fm, []) for fm, sg in zip(g.family, g.rep_space_group)]
largest = set(comp.support_rep)
g["is_largest"] = g.rep_material_id.isin(largest)
g["is_top"] = g.rep_material_id.isin(set(top.support_rep))
print(f"groups {len(g):,}; singletons {(g.n_members == 1).sum()}; 2-9 {g.n_members.between(2, 9).sum()}; 10-99 {g.n_members.between(10, 99).sum()}; "
      f">= 100 {(g.n_members >= 100).sum()}; spanning several cells {(g.n_cells > 1).sum()}; representatives converged {int(g.rep_converged.sum())}; "
      f"largest groups {g.is_largest.sum()}; compositions with a converged largest-group representative {int(r.support_rep_converged.sum())}")
print(f"share of near-hull structures in the largest group of their composition: {pct(comp.support.sum(), comp.n_nearhull.sum()):.1f} %; "
      f"compositions with a single group {(comp.n_groups == 1).sum()}")
print("spanning groups: " + "; ".join(f"{a} {cl} {sg} {m}" for a, cl, sg, m in zip(g[g.n_cells > 1].formula, g[g.n_cells > 1].cells, g[g.n_cells > 1].rep_space_group, g[g.n_cells > 1].n_members)))
big = g[g.n_members >= 100]
print(f"groups >= 100: {len(big)}; at a recovery cell {big.recovery_cell.sum()} (family SG {big[big.recovery_cell].sg_family.sum()}); "
      f"at a discovery cell {(~big.recovery_cell).sum()}; off-family {(big.family == 'other').sum()}")
print("groups >= 100 at a recovery cell, space groups by family:")
print(big[big.recovery_cell].groupby(["family", "rep_space_group"]).size().to_string())
print("groups >= 100 at a discovery cell (formula, cells, SG, members):")
print(big[~big.recovery_cell][["formula", "family", "cells", "rep_space_group", "n_members", "dE_median"]].round(3).to_string(index=False))
print("top-tier largest groups (71): space groups: " + str(g[g.is_top].rep_space_group.value_counts().to_dict()))
print(f"top-tier largest groups at a recovery cell {g[g.is_top].recovery_cell.sum()}, with the family space group {g[g.is_top].sg_family.sum()}")
print("largest groups of all 441 compositions: space groups (top 15): " + str(g[g.is_largest].rep_space_group.value_counts().head(15).to_dict()))
print("representatives by family: " + str(g.family.value_counts().to_dict()))
print("singletons by family: " + str(g[g.n_members == 1].family.value_counts().to_dict()))
print(f"group dE spread: median of (dE_max - dE_min) over groups with >= 10 members {(big2 := g[g.n_members >= 10]).eval('dE_max - dE_min').median():.4f} eV/atom")
g.to_csv(os.path.join(OUT, "groups_annotated_2026-10-26.csv"), index=False)
print("done")
