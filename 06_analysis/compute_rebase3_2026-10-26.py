"""compute_rebase3_2026-10-26.py -- the numbers of Results 3.8 (the magnetism screen and the shortlist) and 3.9 (DFT) of the
draft of 26 October 2026, recomputed from the records: the full-pool SD-ChemGNN predictions and the MagSieve
ranking of 2026-10-22, the shortlist CSV, the DFT comparison of 2026-10-26, the ranking of 2026-10-21 and the MP formation
energies of the controls. Prints a log (redirect it) and writes table7_2026-10-26.csv (the first 20 novel compositions of the
shortlist by rank) and table8_2026-10-26.csv (the computed structures of top-tier novel compositions within two bars of the hull
by DFT). Read-only on every input. ChemGNN env, -I -B.

Usage: python compute_rebase3_2026-10-26.py <project root> <output dir>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT, OUT = sys.argv[1:3]
VR = os.path.join(ROOT, "<top-level folder>", "second manuscript draft", "verification_records")
BAR, TWO, WINDOW = 0.02, 0.04, 0.10
FAM_ORDER = ["1:5", "2:17", "1:12", "6:13:1", "1:13", "2:7", "1:3", "1:2", "other"]
fp = pd.read_csv(os.path.join(VR, "magscreen_fullpool_2026-10-22", "fullpool_predictions_2026-10-22.csv.gz"))
ms = pd.read_csv(os.path.join(VR, "magsieve_reps_2026-10-22", "retm", "magsieve_shortlist_2026-10-22.csv"))
sl = pd.read_csv(os.path.join(VR, "magsieve_reps_2026-10-22", "shortlist_B_CeFe2_2026-10-22.csv"))
c = pd.read_csv(os.path.join(VR, "dft_shortlist_2026-10-26", "compare_shortlist_dft_2026-10-26.csv"))
r = pd.read_csv(os.path.join(VR, "umlip_batch_results_2026-10-21", "ranking_2026-10-21.csv"))
assert len(fp) == 25740 and len(ms) == 1314 and len(c) == 374 and len(r) == 441
print(f"shortlist CSV rows {len(sl)}, in_shortlist {int(sl.in_shortlist.sum())}")


def pct(x, m):
    return 100.0 * x / m


print("=" * 100)
print("== 3.8 THE MAGNETISM SCREEN: the pool (undecorated moment per atom of the 25,740 near-hull structures)")
cefe2_rep = ms[(ms.formula == "CeFe2") & ms.is_largest].iloc[0]
level = cefe2_rep.undec_atom
print(f"the yardstick: CeFe2's largest-group representative {cefe2_rep.material_id}: undecorated {level:.3f}, score {cefe2_rep.rank_atom:.3f}, rank {int(cefe2_rep['rank'])}")
q = fp.mu_per_atom.quantile([.1, .25, .5, .75, .9, .99])
print("percentiles 10/25/50/75/90/99: " + ", ".join(f"{v:.2f}" for v in q) + f"; max {fp.mu_per_atom.max():.2f}; mean {fp.mu_per_atom.mean():.2f}")
above = fp.mu_per_atom >= level
print(f"at or above the yardstick level {level:.3f}: {above.sum():,} ({pct(above.sum(), len(fp)):.1f} %) in {fp.loc[above, 'formula'].nunique()} compositions "
      f"of {fp.formula.nunique()}")
for cut in (0.5, 1.0, 1.5, 2.0):
    print(f"  at or above {cut:.1f} muB/atom: {(fp.mu_per_atom >= cut).sum():,} ({pct((fp.mu_per_atom >= cut).sum(), len(fp)):.1f} %)")
print("by family (n, median, share at or above the yardstick):")
for fam in FAM_ORDER:
    s = fp[fp.family == fam]
    print(f"  {fam:7} n {len(s):6,}: median {s.mu_per_atom.median():.2f}; above {pct((s.mu_per_atom >= level).sum(), len(s)):5.1f} %")
fp["tier"] = pd.cut(fp.support, [0, 1, 9, 99, 10 ** 6], labels=["1", "2-9", "10-99", ">=100"])
print("by tier (n, median, share above):")
for t, s in fp.groupby("tier", observed=True):
    print(f"  {t:6} n {len(s):6,}: median {s.mu_per_atom.median():.2f}; above {pct((s.mu_per_atom >= level).sum(), len(s)):5.1f} %")
gs = fp.groupby(["formula", "group_id"]).mu_per_atom.agg(["size", "std", "min", "max", "median"])
big = gs[gs["size"] >= 10]
print(f"groups {len(gs)}, with >= 10 members {len(big)}: std median {big['std'].median():.3f}, p90 {big['std'].quantile(.9):.3f}; "
      f"range median {(big['max'] - big['min']).median():.3f}")
print("held-out largest groups (median, min, max of the group; MP per atom from the controls table):")
MP_MU = {"Ce2Fe17": "2.195 (hex) / 1.926 (rh)", "Ce2Co17": "1.211 (rh), 0.029 (hex, a low-moment entry)", "CeCo5": "1.090", "CeFe2": "1.020",
         "Ce2Co7": "0.000 (hex, nonmagnetic entry)", "CeCo3": "0.710", "CeCo2": "0.000 (nonmagnetic entry)"}
for f in ["Ce2Fe17", "Ce2Co17", "CeCo5", "CeFe2", "Ce2Co7", "CeCo3", "CeCo2"]:
    s = fp[(fp.formula == f) & (fp.support == fp[fp.formula == f].support.max())]
    gid = s.group_id.value_counts().idxmax()
    s = s[s.group_id == gid]
    print(f"  {f:8} n {len(s):4}: median {s.mu_per_atom.median():.3f}, min {s.mu_per_atom.min():.3f}, max {s.mu_per_atom.max():.3f} | MP {MP_MU[f]}")

print("=" * 100)
print("== 3.8 MAGSIEVE on the 1,314 representatives")
print("router classes: " + str(ms.routed_cls.value_counts().to_dict()) + f"; abstained {int(ms.abstained.sum())}")
ms["demotion"] = ms.undec_atom - ms.rank_atom
dem = ms[ms.acted]
print(f"demoted (acted) {len(dem)} of {len(ms)}: demotion median {dem.demotion.median():.3f}, p90 {dem.demotion.quantile(.9):.3f}, max {dem.demotion.max():.3f} muB/atom; "
      f"demoted by class {dem.routed_cls.value_counts().to_dict()}")
print(f"score = min(undecorated, routed decorated): representatives with score < undecorated {(ms.rank_atom < ms.undec_atom - 1e-9).sum()}")
yr = int(cefe2_rep["rank"])
short = ms[ms["rank"] <= yr].copy()
print(f"shortlist: ranks 1 to {yr}: {len(short)} representatives in {short.formula.nunique()} compositions; largest groups {int(short.is_largest.sum())} "
      f"(top tier {int((short.is_largest & (short.support >= 100)).sum())}, support 10-99 {int((short.is_largest & short.support.between(10, 99)).sum())}, "
      f"below 10 {int((short.is_largest & (short.support < 10)).sum())}); singletons {int((short.n_members == 1).sum())}; demoted inside {int(short.acted.sum())}; "
      f"held-out {int(short.is_holdout.sum())}; novel compositions {short[~short.is_holdout].formula.nunique()}")
print("shortlist by family: " + str(short.family.value_counts().to_dict()))
print("shortlist by routed class: " + str(short.routed_cls.value_counts().to_dict()))
for k in (1, 10, 50, 100, 200, 300, yr):
    row = ms[ms["rank"] == k].iloc[0]
    print(f"  rank {k:3}: {row.formula:14} score {row.rank_atom:.2f} (undecorated {row.undec_atom:.2f}) {row.routed_cls} members {int(row.n_members)} support {int(row.support)}")
print("held-out representatives (largest groups): rank, undecorated, score, class:")
for _, row in ms[ms.is_holdout & ms.is_largest].sort_values("rank").iterrows():
    print(f"  {row.formula:8} rank {int(row['rank']):4} undecorated {row.undec_atom:.3f} score {row.rank_atom:.3f} {row.routed_cls} acted {row.acted}")
ms["rank_undec"] = ms.undec_atom.rank(ascending=False, method="first").astype(int)
alt = ms[ms.undec_atom >= level]
print(f"SD-ChemGNN alone (undecorated at or above CeFe2's {level:.3f}): {len(alt)} representatives; MagSieve shortlist {len(short)}; "
      f"in MagSieve only {len(set(short.material_id) - set(alt.material_id))}, in SD-ChemGNN-alone only {len(set(alt.material_id) - set(short.material_id))}; "
      f"Spearman of the two orders over the 1,314: {ms.rank_atom.corr(ms.undec_atom, method='spearman'):.3f}")
print("  in MagSieve only: " + "; ".join(f"{a} (undec {u:.2f}, score {s:.2f})" for a, u, s in
                                         zip(short[~short.material_id.isin(alt.material_id)].formula, short[~short.material_id.isin(alt.material_id)].undec_atom,
                                             short[~short.material_id.isin(alt.material_id)].rank_atom)))
print("  in SD-ChemGNN-alone only: " + "; ".join(f"{a} (undec {u:.2f}, score {s:.2f}, rank {k})" for a, u, s, k in
                                                 zip(alt[~alt.material_id.isin(short.material_id)].formula, alt[~alt.material_id.isin(short.material_id)].undec_atom,
                                                     alt[~alt.material_id.isin(short.material_id)].rank_atom, alt[~alt.material_id.isin(short.material_id)]["rank"])))
print(f"shortlist representatives of top-tier compositions whose largest group is NOT in the shortlist: "
      f"{short[(short.support >= 100) & ~short.is_largest].formula.nunique()}")
nov = short[~short.is_holdout].sort_values("rank")
first = nov.drop_duplicates("formula").head(20)
cols = ["rank", "formula", "family", "n_atoms", "rep_space_group", "n_members", "support", "dE_median", "undec_atom", "rank_atom", "routed_cls", "acted", "is_largest", "cells"]
print("TABLE 7: the first 20 novel compositions of the shortlist by rank (one row per composition, its best-ranked representative):")
print(first[cols].round(3).to_string(index=False))
first[cols].to_csv(os.path.join(OUT, "table7_2026-10-26.csv"), index=False)
print("shortlist compositions by tier of the composition: " + str(pd.cut(short.drop_duplicates('formula').support, [0, 1, 9, 99, 10 ** 6], labels=['1', '2-9', '10-99', '>=100']).value_counts().sort_index().to_dict()))
tt = r[r.support >= 100]
top_in = short[short.is_largest & (short.support >= 100)]
print(f"top-tier compositions (71) with the largest group in the shortlist: {len(top_in)}; novel among them {int((~top_in.is_holdout).sum())}")

print("=" * 100)
print("== 3.9 DFT (the return of 2026-10-26, all 374)")
print(f"computed {len(c)}; shortlist rows {int(c.in_shortlist.sum())}; controls {int(c.control.sum())}; N min {c.N.min()} max {c.N.max()}; "
      f"cells unchanged (|volume change| < 0.01 %): {(c.vol_change_vs_sent_pct.abs() < 0.01).sum()}; largest displacement median {c.disp_max_A.median():.3f} A, "
      f"p90 {c.disp_max_A.quantile(.9):.3f}, max {c.disp_max_A.max():.3f}; type kept {int(c.type_kept_vs_sent.sum())} of {len(c)}")
print("type changed: " + "; ".join(f"N {int(n)} {f} ({sg}, disp max {d:.2f} A)" for n, f, sg, d in
                                   zip(c[~c.type_kept_vs_sent].N, c[~c.type_kept_vs_sent].formula, c[~c.type_kept_vs_sent].sg_relaxed, c[~c.type_kept_vs_sent].disp_max_A)))
dm = c.dft_minus_mace_Ef
print(f"DFT E_f minus MACE E_f at the same cells: MAE {dm.abs().mean():.4f}, median {dm.median():+.4f}, p10 {dm.quantile(.1):+.4f}, p90 {dm.quantile(.9):+.4f}, "
      f"max |.| {dm.abs().max():.4f}; Spearman E_f {c.dft_Ef.corr(c.mace_Ef_eV_per_atom, method='spearman'):.3f}, dE {c.dft_dE_labelhull.corr(c.mace_dE_eV_per_atom, method='spearman'):.3f}; "
      f"within 0.02: {(dm.abs() <= 0.02).sum()} of {len(c)}; within 0.04: {(dm.abs() <= 0.04).sum()}")
s = c[c.in_shortlist]
d = s.dft_dE_labelhull
print(f"the 371 shortlisted by DFT dE: within {WINDOW}: {(d <= WINDOW).sum()} ({pct((d <= WINDOW).sum(), len(s)):.0f} %); within {TWO}: {(d <= TWO).sum()}; "
      f"within {BAR}: {(d <= BAR).sum()}; below the hull: {(d < 0).sum()}; beyond the window: {(d > WINDOW).sum()} (max {d.max():+.3f}); by MACE dE within {WINDOW}: {(s.mace_dE_eV_per_atom <= WINDOW).sum()}")
print("below the hull by DFT: " + "; ".join(f"N {int(n)} {f} {v:+.3f} (MACE {m:+.3f})" for n, f, v, m in
                                            zip(s[d < 0].N, s[d < 0].formula, s[d < 0].dft_dE_labelhull, s[d < 0].mace_dE_eV_per_atom)))
print(f"MACE within {TWO} among the 371: {(s.mace_dE_eV_per_atom <= TWO).sum()}; of these DFT within {TWO}: {((s.mace_dE_eV_per_atom <= TWO) & (d <= TWO)).sum()}, within {WINDOW}: {((s.mace_dE_eV_per_atom <= TWO) & (d <= WINDOW)).sum()}")
print(f"beyond the window by DFT but within it by MACE: {((d > WINDOW) & (s.mace_dE_eV_per_atom <= WINDOW)).sum()}; the reverse {((d <= WINDOW) & (s.mace_dE_eV_per_atom > WINDOW)).sum()}")
rep = s.sort_values(["formula", "rank"]).copy()
rep["is_largest"] = rep.material_id.isin(set(ms[ms.is_largest].material_id))
per = rep.sort_values(["formula", "is_largest", "rank"], ascending=[True, False, True]).drop_duplicates("formula")
print(f"per composition ({len(per)} shortlisted compositions, read by the largest group's representative where computed, else the best-ranked): "
      f"DFT within {WINDOW}: {(per.dft_dE_labelhull <= WINDOW).sum()}; within {TWO}: {(per.dft_dE_labelhull <= TWO).sum()}; MACE within {TWO}: {(per.mace_dE_eV_per_atom <= TWO).sum()}, "
      f"of which DFT within {TWO}: {((per.mace_dE_eV_per_atom <= TWO) & (per.dft_dE_labelhull <= TWO)).sum()} and within {WINDOW}: {((per.mace_dE_eV_per_atom <= TWO) & (per.dft_dE_labelhull <= WINDOW)).sum()}")
print(f"compositions read by the largest group's representative: {int(per.is_largest.sum())} of {len(per)}")
MP_EF = {92: 0.0160, 96: 0.0158, 260: 0.0921, 253: -0.0621, 332: -0.0881, 371: -0.0803, 372: -0.1076, 373: -0.1478, 374: -0.2342}
print("controls: N, phase, DFT E_f, MP E_f, DFT - MP, MACE - MP, DFT dE:")
for n, mp in MP_EF.items():
    row = c[c.N == n].iloc[0]
    print(f"  N {n:3} {row.formula:8} {row.sg_relaxed:9} DFT {row.dft_Ef:+.4f} MP {mp:+.4f} DFT-MP {row.dft_Ef - mp:+.4f} MACE-MP {row.mace_Ef_eV_per_atom - mp:+.4f} DFT dE {row.dft_dE_labelhull:+.4f}")
cand = s[(s.support >= 100) & (s.novel) & (d <= TWO)].sort_values(["dft_dE_labelhull", "N"])
cols8 = ["N", "formula", "family", "cell_atoms", "sg_relaxed", "n_members", "support", "mace_dE_eV_per_atom", "dft_dE_labelhull", "type_kept_vs_sent", "rank", "sdchemgnn_moment_muB_per_atom", "magsieve_score_muB_per_atom"]
print(f"TABLE 8: computed structures of novel top-tier compositions within two bars by DFT ({len(cand)} rows, {cand.formula.nunique()} compositions):")
print(cand[cols8].round(4).to_string(index=False))
cand[cols8].to_csv(os.path.join(OUT, "table8_2026-10-26.csv"), index=False)
cand2 = s[(s.support >= 100) & (s.novel) & (d <= WINDOW)]
print(f"novel top-tier shortlisted structures within the window by DFT: {len(cand2)} of {((s.support >= 100) & s.novel).sum()} ({cand2.formula.nunique()} compositions of {s[(s.support >= 100) & s.novel].formula.nunique()})")
print("DFT dE by tier of the structure's composition (shortlist): " + str(s.groupby(pd.cut(s.support, [0, 1, 9, 99, 10 ** 6], labels=['1', '2-9', '10-99', '>=100']), observed=True).dft_dE_labelhull.agg(['size', 'median', lambda x: (x <= WINDOW).mean()]).round(3).to_dict()))
print("MAGNETIZATION (provisional; the returned number read per formula unit): per-structure precision at the yardstick's own DFT value "
      f"{c[c.N == 371].dft_mag_muB_per_atom.iloc[0]:.3f} muB/atom: {(s.dft_mag_muB_per_atom >= c[c.N == 371].dft_mag_muB_per_atom.iloc[0]).sum()} of {len(s)} "
      f"({pct((s.dft_mag_muB_per_atom >= c[c.N == 371].dft_mag_muB_per_atom.iloc[0]).sum(), len(s)):.1f} %) [provisional: the magnetizations of the first return]")
print("done")
