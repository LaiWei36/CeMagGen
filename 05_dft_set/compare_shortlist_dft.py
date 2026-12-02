"""compare_shortlist_dft.py (the copy run on the SECOND return of 2026-10-29, with one hard-coded note of the 2026-10-26 run replaced; for this repository, working notes were taken out on 2026-11-28, and on 2026-11-29 its precision per composition was set to the rule of Methods) -- the comparison of the collaborator's return for the shortlist package (374 MACE-relaxed
representatives, positions-only DFT at the MACE cells, returned 2026-10-26) with what the pipeline predicted,
in the parts below:
  A. the protocol checks (identification, cells unchanged, displacements, type kept);
  B. the DFT formation energy against MACE's at the same cells (overall, by support tier, by family, by convergence;
     the outliers), and the controls against the MP entries (the scale);
  C. the DFT dE against the window: how much of the shortlist DFT keeps within 0.10 and 0.042 eV/atom, per structure and
     per composition, and what it rejects;
  D. the DFT magnetization against SD-ChemGNN's undecorated prediction and MagSieve's score, the controls against the MP
     magnetizations, and the precision of the shortlist at the yardstick (Methods 2.4.3: the DFT moment per atom of
     CeFe2 in the same run), per structure and per composition, at the budgets 100, 200 and the whole list;
  E. the candidates DFT confirms: novel compositions within the window with a DFT moment at or above the yardstick.
The MP values of the controls are those of the project's record controls_known_phases_2026-10-23/.

Usage (ChemGNN env): python -I -B compare_shortlist_dft.py <dft_shortlist_results csv> <out dir> <date> [<shortlist csv>]

The precision per composition follows the rule of Methods: a composition counts by the representative of its
largest group, the group that the reading takes (is_largest in the shortlist table,
../04_magnetism_screen/results/shortlist_CeFe2_2026-10-22.csv, the default of the optional last argument), or of
its best-ranked group where the largest is not computed. At a budget below the whole shortlist, the best-ranked
group within the budget also stands in where the largest ranks beyond the budget.
"""
import io
import os.path as osp
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
res_csv, out, date = sys.argv[1:4]
SHORTLIST = sys.argv[4] if len(sys.argv) > 4 else osp.join(osp.dirname(osp.abspath(__file__)), osp.pardir,
                                                           "04_magnetism_screen", "results", "shortlist_CeFe2_2026-10-22.csv")
fh = io.open(osp.join(out, f"compare_shortlist_dft_{date}.log"), "w", encoding="utf-8", newline="\n")
HELD_OUT = {"Ce2Fe17", "Ce2Co17", "CeCo5", "CeFe2", "Ce2Co7", "CeCo3", "CeCo2"}
# N: (phase, MP entry, MP E_f eV/atom, MP magnetization muB per f.u., note)
CONTROLS = {92: ("Ce2Fe17 hex Th2Ni17", "mp-1195962", 0.016, 41.7, ""), 96: ("Ce2Fe17 rh Th2Zn17", "mp-654", 0.016, 36.6, ""),
            260: ("Ce2Co17 hex Th2Ni17", "mp-2216", 0.092, 0.56, "low-moment MP solution; rh mp-1105572 -0.062 / 23.0"),
            253: ("Ce2Co17 rh Th2Zn17", "mp-1105572", -0.062, 23.0, ""), 332: ("CeCo5 CaCu5", "mp-764", -0.088, 6.54, ""),
            371: ("CeFe2 MgCu2", "mp-204", -0.080, 3.06, "the yardstick"), 372: ("Ce2Co7 hex Ce2Ni7", "mp-1196386", -0.108, 0.00, "NM MP solution; rh mp-1188550 -0.121 / 3.72"),
            373: ("CeCo3 PuNi3", "mp-570872", -0.148, 2.84, ""), 374: ("CeCo2 MgCu2", "mp-1112", -0.234, 0.00, "")}


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s)
    fh.write(s + "\n")


def sp(x, y):
    m = x.notna() & y.notna()
    return (spearmanr(x[m], y[m]).statistic if m.sum() > 2 else float("nan")), int(m.sum())


def stats(x):
    x = x.dropna()
    return f"n {len(x)}, median {x.median():+.4f}, MAE {x.abs().mean():.4f}, p10 {x.quantile(.1):+.4f}, p90 {x.quantile(.9):+.4f}, min {x.min():+.4f}, max {x.max():+.4f}"


d = pd.read_csv(res_csv)
d["tier"] = pd.cut(d.support, [0, 1, 9, 99, 10000], labels=["singleton", "2-9", "10-99", ">=100"])
d["novel"] = ~d.formula.isin(HELD_OUT)
d["mag_abs_per_atom"] = d.dft_mag_muB_per_atom.abs()
d["mag_abs_per_fu"] = d.dft_mag_muB_per_fu.abs()
d["diff_Ef"] = d.dft_Ef - d.mace_Ef_eV_per_atom
sl = d[d.in_shortlist]
LARGEST = pd.read_csv(SHORTLIST, usecols=["rank", "formula", "is_largest"])


def per_composition(g):
    """The rule of Methods: a composition counts by the representative of its largest group, the group that the
    reading takes (is_largest in the shortlist table), or of its best-ranked group in g where the largest is not in g
    (not computed, or ranked beyond the budget)."""
    m = g.merge(LARGEST, on=["rank", "formula"], how="left", validate="one_to_one")
    if m.is_largest.isna().any() or m.is_largest.dtype != bool or m.groupby("formula").is_largest.sum().max() > 1:
        sys.exit("STOP: the shortlist table does not mark one largest group per composition")
    return m.sort_values(["formula", "is_largest", "rank"], ascending=[True, False, True]).drop_duplicates("formula")


log(f"compare_shortlist_dft.py {date}: {len(d)} structures returned, {len(sl)} of the shortlist and {int((~d.in_shortlist).sum())} controls below the yardstick; "
    f"{d.formula.nunique()} compositions ({sl[sl.novel].formula.nunique()} novel in the shortlist)")

log("\n" + "=" * 100 + "\nA. PROTOCOL CHECKS")
log(f"  identified by the comment line: {int((d.id_route == 'comment').sum())} of {len(d)}; composition mismatches: {int(d.get('composition_mismatch', pd.Series(dtype=bool)).fillna(False).sum())}")
log(f"  volume change vs the sent cell (positions-only expected 0): max |{d.vol_change_vs_sent_pct.abs().max():.4f}| %")
log(f"  site displacement sent -> returned: median of the per-structure medians {d.disp_median_A.median():.3f} A, median of the maxima {d.disp_max_A.median():.3f} A, "
    f"p90 of the maxima {d.disp_max_A.quantile(.9):.3f} A, largest {d.disp_max_A.max():.3f} A (N {int(d.loc[d.disp_max_A.idxmax(), 'N'])}, {d.loc[d.disp_max_A.idxmax(), 'formula']})")
tk = d[~d.type_kept_vs_sent]
log(f"  structure type kept against the sent structure: {int(d.type_kept_vs_sent.sum())} of {len(d)}; changed: " +
    (", ".join(f"N {t.N} {t.formula} (support {t.support}, max displacement {t.disp_max_A:.2f} A)" for t in tk.itertuples()) if len(tk) else "none"))
log(f"  magnetization files: {int(d.mag_returned_muB.notna().sum())} read; negative returned values {int((d.mag_returned_muB < 0).sum())} "
    f"(N {', '.join(str(n) for n in d[d.mag_returned_muB < 0].N)}), taken by their magnitude below")
log("  the returned number is read as the magnetization per formula unit (cell-size invariant under that reading, "
    "reading_test_2026-10-26.log); per atom = per f.u. / atoms per f.u.")

log("\n" + "=" * 100 + "\nB. DFT FORMATION ENERGY AGAINST MACE AT THE SAME CELLS (eV/atom; DFT minus MACE)")
r, n = sp(d.mace_Ef_eV_per_atom, d.dft_Ef)
log(f"  all {n}: {stats(d.diff_Ef)}; Spearman of E_f {r:+.3f}; Spearman of dE {sp(d.mace_dE_eV_per_atom, d.dft_dE_labelhull)[0]:+.3f}")
for k, g in d.groupby("tier", observed=True):
    log(f"    support {str(k):9s}: {stats(g.diff_Ef)}; Spearman {sp(g.mace_Ef_eV_per_atom, g.dft_Ef)[0]:+.3f}")
for k, g in d.groupby("family"):
    log(f"    family {k:7s} n {len(g):3d}: median {g.diff_Ef.median():+.4f}, MAE {g.diff_Ef.abs().mean():.4f}")
for k, g in d.groupby("mace_converged"):
    log(f"    MACE converged {str(k):5s} n {len(g):3d}: median {g.diff_Ef.median():+.4f}, MAE {g.diff_Ef.abs().mean():.4f}")
ol = d[d.diff_Ef.abs() > 0.03].sort_values("diff_Ef")
log(f"  outliers |DFT - MACE| > 0.03 eV/atom: {len(ol)}")
for t in ol.itertuples():
    log(f"    N {t.N:3d} {t.formula:14s} {t.family:6s} support {t.support:3d} MACE {t.mace_Ef_eV_per_atom:+.4f} DFT {t.dft_Ef:+.4f} diff {t.diff_Ef:+.4f}; "
        f"MACE dE {t.mace_dE_eV_per_atom:+.3f} DFT dE {t.dft_dE_labelhull:+.3f}; type kept {t.type_kept_vs_sent}")
log("  the controls against the MP entries (E_f eV/atom):")
log("    N   phase                MP entry     MP E_f   DFT E_f   DFT-MP   MACE E_f  MACE-MP")
for N, (ph, mp, ef, mag, note) in CONTROLS.items():
    t = d[d.N == N].iloc[0]
    log(f"    {N:3d} {ph:20s} {mp:11s} {ef:+.3f}   {t.dft_Ef:+.4f}  {t.dft_Ef - ef:+.4f}  {t.mace_Ef_eV_per_atom:+.4f}  {t.mace_Ef_eV_per_atom - ef:+.4f}  {note}")
comp = [(N, d[d.N == N].iloc[0].dft_Ef - CONTROLS[N][2]) for N in CONTROLS if N not in (260, 372)]
log(f"    DFT minus MP over the seven comparable entries (mp-2216 and mp-1196386 left out): mean {np.mean([x for _, x in comp]):+.4f}, median {np.median([x for _, x in comp]):+.4f}")

log("\n" + "=" * 100 + "\nC. THE DFT dE ON THE LABEL HULL AGAINST THE WINDOW (eV/atom)")
for name, g in (("the whole return", d), ("the shortlist", sl), ("the shortlist, novel compositions", sl[sl.novel])):
    log(f"  {name} ({len(g)}): below the hull {int((g.dft_dE_labelhull < 0).sum())}, within 0.042 {int((g.dft_dE_labelhull <= 0.042).sum())}, "
        f"within 0.10 {int((g.dft_dE_labelhull <= 0.10).sum())}, beyond 0.10 {int((g.dft_dE_labelhull > 0.10).sum())}, beyond 0.20 {int((g.dft_dE_labelhull > 0.20).sum())}; "
        f"MACE put all within 0.10 by construction, {int((g.mace_dE_eV_per_atom <= 0.042).sum())} within 0.042")
for k, g in sl.groupby("tier", observed=True):
    log(f"    support {str(k):9s} n {len(g):3d}: within 0.10 by DFT {int((g.dft_dE_labelhull <= 0.10).sum())}, within 0.042 {int((g.dft_dE_labelhull <= 0.042).sum())}, below the hull {int((g.dft_dE_labelhull < 0).sum())}")
m042 = sl.mace_dE_eV_per_atom <= 0.042
log(f"  MACE's 0.042 shortlist within the shortlist: {int(m042.sum())} structures, of which DFT keeps {int((m042 & (sl.dft_dE_labelhull <= 0.042)).sum())} within 0.042 and {int((m042 & (sl.dft_dE_labelhull <= 0.10)).sum())} within 0.10")
rej = sl[sl.dft_dE_labelhull > 0.10].sort_values("dft_dE_labelhull", ascending=False)
log(f"  shortlist structures DFT puts beyond 0.10: {len(rej)}")
for t in rej.itertuples():
    log(f"    N {t.N:3d} {t.formula:14s} {t.family:6s} support {t.support:3d} MACE dE {t.mace_dE_eV_per_atom:+.3f} DFT dE {t.dft_dE_labelhull:+.3f} (DFT - MACE E_f {t.diff_Ef:+.3f})")
# per composition: the representative of the largest group (the row with the largest n_members; ties by rank)
rep = sl.sort_values(["formula", "n_members", "rank"], ascending=[True, False, True]).drop_duplicates("formula")
log(f"  per composition (the representative of the largest group, {len(rep)} compositions in the shortlist): within 0.10 by DFT {int((rep.dft_dE_labelhull <= 0.10).sum())}, "
    f"within 0.042 {int((rep.dft_dE_labelhull <= 0.042).sum())}, below the hull {int((rep.dft_dE_labelhull < 0).sum())}; compositions with any representative within 0.10: "
    f"{sl[sl.dft_dE_labelhull <= 0.10].formula.nunique()}")
below = d[d.dft_dE_labelhull < 0].sort_values("dft_dE_labelhull")
log("  below the label hull by DFT: " + ", ".join(f"N {t.N} {t.formula} ({t.dft_dE_labelhull:+.3f}, support {t.support})" for t in below.itertuples()))

log("\n" + "=" * 100 + "\nD. THE DFT MAGNETIZATION")
m = d.mag_abs_per_atom
log(f"  DFT |moment| per atom over the return: median {m.median():.3f}, p10 {m.quantile(.1):.3f}, p25 {m.quantile(.25):.3f}, p75 {m.quantile(.75):.3f}, p90 {m.quantile(.9):.3f}, max {m.max():.3f} muB/atom; "
    f"at or above 1.0: {int((m >= 1.0).sum())}, below 0.3: {int((m < 0.3).sum())}")
log(f"  SD-ChemGNN undecorated per atom over the return: median {d.sdchemgnn_moment_muB_per_atom.median():.3f}, p10 {d.sdchemgnn_moment_muB_per_atom.quantile(.1):.3f}, p90 {d.sdchemgnn_moment_muB_per_atom.quantile(.9):.3f}")
for name, a, b in (("per f.u.: DFT vs SD-ChemGNN", d.mag_abs_per_fu, d.sdchemgnn_moment_muB_per_fu),
                   ("per atom: DFT vs SD-ChemGNN", d.mag_abs_per_atom, d.sdchemgnn_moment_muB_per_atom),
                   ("per atom: DFT vs MagSieve score", d.mag_abs_per_atom, d.magsieve_score_muB_per_atom)):
    diff = a - b
    log(f"  {name}: DFT minus prediction median {diff.median():+.3f}, MAE {diff.abs().mean():.3f}; ratio DFT/prediction median {(a / b).median():.2f}; Spearman {sp(a, b)[0]:+.3f}")
log("  by family (DFT |moment| per atom, median) against SD-ChemGNN per atom (median):")
for k, g in d.groupby("family"):
    log(f"    {k:7s} n {len(g):3d}: DFT {g.mag_abs_per_atom.median():.3f}  SD-ChemGNN {g.sdchemgnn_moment_muB_per_atom.median():.3f}  MagSieve {g.magsieve_score_muB_per_atom.median():.3f}; DFT >= 1.0: {int((g.mag_abs_per_atom >= 1).sum())}")
log("  by MagSieve routing and demotion (DFT |moment| per atom, median):")
for k, g in d.groupby(["magsieve_routed_class", "magsieve_demoted"]):
    log(f"    routed {str(k[0]):4s} demoted {str(k[1]):5s} n {len(g):3d}: DFT {g.mag_abs_per_atom.median():.3f}, SD-ChemGNN {g.sdchemgnn_moment_muB_per_atom.median():.3f}, MagSieve {g.magsieve_score_muB_per_atom.median():.3f}")
log("  the controls against the MP magnetizations (muB per formula unit):")
log("    N   phase                MP entry     MP mag   DFT mag   DFT/atom  SD-ChemGNN  MagSieve/atom")
for N, (ph, mp, ef, mag, note) in CONTROLS.items():
    t = d[d.N == N].iloc[0]
    log(f"    {N:3d} {ph:20s} {mp:11s} {mag:6.2f}   {t.dft_mag_muB_per_fu:7.3f}   {t.dft_mag_muB_per_atom:6.3f}   {t.sdchemgnn_moment_muB_per_fu:7.2f}    {t.magsieve_score_muB_per_atom:.3f}  {note}")
y = d[d.N == 371].iloc[0]
yard = abs(y.dft_mag_muB_per_atom)
log(f"  the yardstick, CeFe2 N 371 in this run: returned {y.mag_returned_muB:.4f} = {y.dft_mag_muB_per_fu:.4f} muB per f.u. = {yard:.4f} per atom "
    f"(MP: 3.06 per f.u. = 1.020 per atom; SD-ChemGNN predicted {y.sdchemgnn_moment_muB_per_atom:.3f} per atom)")
d["nCe"] = d.formula.str.extract(r"Ce(\d*)")[0].replace("", "1").astype(int)
log("  the returned moment against SD-ChemGNN per f.u., by the number of Ce atoms in the formula unit (median ratio; the one-Ce "
    "compositions sit near 0.9, the others near 1/n_Ce in the first return):")
for k, g in d.groupby("nCe"):
    rr = g.dft_mag_muB_per_fu / g.sdchemgnn_moment_muB_per_fu
    log(f"    {k} Ce per f.u., n {len(g):3d}: median ratio {rr.median():.2f} (p25 {rr.quantile(.25):.2f}, p75 {rr.quantile(.75):.2f})")
log("  precision of the shortlist (Methods 2.4.3): the share whose DFT |moment| per atom reaches the yardstick's own DFT value in this run")
for budget in (100, 200, len(sl)):
    g = sl[sl.N <= budget]
    rg = per_composition(g)
    log(f"    budget N <= {budget:3d}: per structure {int((g.mag_abs_per_atom >= yard).sum())} of {len(g)} = {100 * (g.mag_abs_per_atom >= yard).mean():.1f} %; "
        f"per composition (largest group's representative, or the best-ranked one where the largest is not within the budget) {int((rg.mag_abs_per_atom >= yard).sum())} of {len(rg)} = {100 * (rg.mag_abs_per_atom >= yard).mean():.1f} %")
log("  for contrast, the same shares against MP's CeFe2 value (1.020 muB/atom) and against 0.5 muB/atom:")
for crit in (1.020, 0.5):
    rg = per_composition(sl)
    log(f"    criterion {crit:.3f}: per structure {int((sl.mag_abs_per_atom >= crit).sum())} of {len(sl)} = {100 * (sl.mag_abs_per_atom >= crit).mean():.1f} %; "
        f"per composition {int((rg.mag_abs_per_atom >= crit).sum())} of {len(rg)} = {100 * (rg.mag_abs_per_atom >= crit).mean():.1f} %")
log("  (second return, 2026-10-29: the magnetizations were returned again with the formula multiple corrected; the half moments of the first return are gone, the by-Ce-count ratios above are 0.90 to 1.04)")
fe = d[d.formula.str.contains("Fe")]
log(f"  Fe-bearing structures {len(fe)}: DFT |moment| per atom median {fe.mag_abs_per_atom.median():.3f}; below 0.3: {int((fe.mag_abs_per_atom < 0.3).sum())}; at or above 1.0: {int((fe.mag_abs_per_atom >= 1.0).sum())}")
log("  the 15 highest DFT moments per atom:")
for t in d.sort_values("mag_abs_per_atom", ascending=False).head(15).itertuples():
    log(f"    N {t.N:3d} {t.formula:14s} {t.family:6s} support {t.support:3d} DFT {t.mag_abs_per_atom:.3f}/atom {t.mag_abs_per_fu:7.2f}/f.u.  SD-ChemGNN {t.sdchemgnn_moment_muB_per_atom:.3f}/atom {t.sdchemgnn_moment_muB_per_fu:6.2f}/f.u.  DFT dE {t.dft_dE_labelhull:+.3f}")

log("\n" + "=" * 100 + "\nE. CANDIDATES DFT CONFIRMS (novel compositions in the shortlist, DFT dE <= 0.10, DFT |moment| per atom at or above the yardstick)")
cand = sl[sl.novel & (sl.dft_dE_labelhull <= 0.10) & (sl.mag_abs_per_atom >= yard)]
log(f"  {len(cand)} structures in {cand.formula.nunique()} compositions; with DFT |moment| >= 1.0 muB/atom: {int((cand.mag_abs_per_atom >= 1.0).sum())} structures in "
    f"{cand[cand.mag_abs_per_atom >= 1.0].formula.nunique()} compositions; of those within 0.042: {int(((cand.mag_abs_per_atom >= 1.0) & (cand.dft_dE_labelhull <= 0.042)).sum())}")
log("  the 30 strongest by DFT moment per atom (within 0.10):")
log("    N   formula         family support  MACE dE  DFT dE   DFT mu/atom  DFT mu/f.u.  SD-ChemGNN mu/f.u.  MagSieve/atom")
for t in cand.sort_values("mag_abs_per_atom", ascending=False).head(30).itertuples():
    log(f"    {t.N:3d} {t.formula:14s} {t.family:6s} {t.support:5d}   {t.mace_dE_eV_per_atom:+.3f}   {t.dft_dE_labelhull:+.3f}   {t.mag_abs_per_atom:6.3f}      {t.mag_abs_per_fu:7.2f}      {t.sdchemgnn_moment_muB_per_fu:7.2f}          {t.magsieve_score_muB_per_atom:.3f}")
top = cand[(cand.support >= 100) & (cand.dft_dE_labelhull <= 0.042)].sort_values("mag_abs_per_atom", ascending=False)
log(f"  of these, support >= 100 and DFT dE <= 0.042: {len(top)} structures in {top.formula.nunique()} compositions: " +
    ", ".join(f"{t.formula} (N {t.N}, {t.mag_abs_per_atom:.2f}/atom, dE {t.dft_dE_labelhull:+.3f})" for t in top.itertuples()))
d.to_csv(osp.join(out, f"compare_shortlist_dft_{date}.csv"), index=False, lineterminator="\n")
log(f"\ntable: {osp.join(out, f'compare_shortlist_dft_{date}.csv')}")
fh.close()
