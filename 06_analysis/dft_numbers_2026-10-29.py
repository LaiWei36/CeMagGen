"""dft_numbers_2026-10-29.py -- every number that the text takes from the second DFT return
(Results 3.9, Table 7's moment columns, the Introduction's clause), computed read-only from the comparison table of the
second return, dft_shortlist_round2_2026-10-29/compare_shortlist_dft_2026-10-29.csv (one row per structure of the DFT set
with the package manifest, the MACE values, the screen's predictions and the DFT return under the per-formula-unit
reading). The yardstick is CeFe2's own DFT value in the run (N 371), as Methods 2.4.2 defines the test. "Two bars" is
0.04 eV/atom and "one bar" 0.02 (the manuscript's bars), not the 0.042 of the comparison script's cuts. ChemGNN env.

Usage: python -I -B dft_numbers_2026-10-29.py <compare csv> <out log> [<shortlist csv>]

The precision per composition follows the rule of Methods: a composition counts by the representative of its
largest group, the group that the reading takes (is_largest in the shortlist table,
../04_magnetism_screen/results/shortlist_CeFe2_2026-10-22.csv, the default of the optional last argument), or of
its best-ranked group where the largest is not computed. At a budget below the whole shortlist, the best-ranked
group within the budget also stands in where the largest ranks beyond the budget.
"""
import io
import os.path as osp
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")
csv, out = sys.argv[1:3]
SHORTLIST = sys.argv[3] if len(sys.argv) > 3 else osp.join(osp.dirname(osp.abspath(__file__)), osp.pardir,
                                                           "04_magnetism_screen", "results", "shortlist_CeFe2_2026-10-22.csv")
fh = io.open(out, "w", encoding="utf-8", newline="\n")


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s)
    fh.write(s + "\n")


d = pd.read_csv(csv)
d["mag"] = d.dft_mag_muB_per_atom.abs()
d["mag_fu"] = d.dft_mag_muB_per_fu.abs()
d["sd"] = d.sdchemgnn_moment_muB_per_atom
d["sd_fu"] = d.sdchemgnn_moment_muB_per_fu
assert len(d) == 374 and d.N.nunique() == 374
sl = d[d.in_shortlist].copy()
assert len(sl) == 371
LARGEST = pd.read_csv(SHORTLIST, usecols=["rank", "formula", "is_largest"])


def per_composition(g):
    """The rule of Methods: a composition counts by the representative of its largest group, the group that the
    reading takes (is_largest in the shortlist table), or of its best-ranked group in g where the largest is not in g
    (not computed, or ranked beyond the budget)."""
    m = g.merge(LARGEST, on=["rank", "formula"], how="left", validate="one_to_one")
    if m.is_largest.isna().any() or m.is_largest.dtype != bool or m.groupby("formula").is_largest.sum().max() > 1:
        sys.exit("STOP: the shortlist table does not mark one largest group per composition")
    return m.sort_values(["formula", "is_largest", "rank"], ascending=[True, False, True]).drop_duplicates("formula")


y = float(d.loc[d.N == 371, "mag"].iloc[0])
log(f"rows {len(d)}; shortlist {len(sl)} in {sl.formula.nunique()} compositions ({sl[sl.novel].formula.nunique()} novel); "
    f"energies read {d.dft_Ef.notna().sum()}, magnetizations read {d.mag.notna().sum()}")
log(f"yardstick N 371 CeFe2: DFT {d.loc[d.N == 371, 'mag_fu'].iloc[0]:.3f} muB/f.u. = {y:.4f} muB/atom (MP 3.06 = 1.020); "
    f"screen {d.loc[d.N == 371, 'sd'].iloc[0]:.3f} per atom")

log("\nA. THE CONTROLS (muB per formula unit; MP = the Materials Project's value)")
MP = {92: ("Ce2Fe17 hex", 41.7), 96: ("Ce2Fe17 rh", 36.6), 260: ("Ce2Co17 hex (MP low-moment entry)", 0.56),
      253: ("Ce2Co17 rh", 23.0), 332: ("CeCo5", 6.54), 371: ("CeFe2", 3.06), 372: ("Ce2Co7 hex (MP nonmagnetic entry)", 0.0),
      373: ("CeCo3", 2.84), 374: ("CeCo2", 0.0)}
for N, (ph, mp) in MP.items():
    t = d[d.N == N].iloc[0]
    log(f"  N {N:3d} {ph:34s} DFT {t.mag_fu:6.2f}/f.u. {t.mag:5.3f}/atom  MP {mp:5.2f}/f.u.  screen {t.sd_fu:6.2f}/f.u. {t.sd:5.3f}/atom  "
        f"DFT dE {t.dft_dE_labelhull:+.3f}")

log("\nB. DFT AGAINST THE SCREEN, PER ATOM")
for name, g in (("all 374", d), ("the 371 of the shortlist", sl)):
    r = g.mag / g.sd
    log(f"  {name}: ratio DFT/screen median {r.median():.3f} (p25 {r.quantile(.25):.3f}, p75 {r.quantile(.75):.3f}); "
        f"Spearman {spearmanr(g.mag, g.sd).correlation:.3f}; DFT minus screen median {(g.mag - g.sd).median():+.3f}, "
        f"MAE {(g.mag - g.sd).abs().mean():.3f}")
log(f"  per f.u., all 374: Spearman {spearmanr(d.mag_fu, d.sd_fu).correlation:.3f}")

log("\nC. PRECISION AT THE YARDSTICK (Methods 2.4.2; the shortlist in rank order)")
for budget in (50, 100, 200, 371):
    s = sl[sl["rank"] <= budget]
    hit = (s.mag >= y)
    reps = per_composition(s)
    rhit = (reps.mag >= y)
    log(f"  N <= {budget:3d}: per structure {hit.sum()} of {len(s)} = {100 * hit.mean():.1f} %; per composition (the representative of "
        f"the largest group, or of the best-ranked group where the largest is not within the budget) {rhit.sum()} of {len(reps)} = {100 * rhit.mean():.1f} %")
miss = sl[sl.mag < y]
log(f"  below the yardstick: {len(miss)} structures of {miss.formula.nunique()} compositions; lowest rank {miss['rank'].min()}")
log("  by family (the shortlist): at or above the yardstick / computed; below 1.0 muB/atom; DFT median; screen median")
for fam, g in sl.groupby("family"):
    log(f"    {fam:7s} {int((g.mag >= y).sum()):3d} of {len(g):3d}; below 1.0: {int((g.mag < 1.0).sum()):2d}; DFT {g.mag.median():.3f}; "
        f"screen {g.sd.median():.3f}")
log("  the misses by family: " + ", ".join(f"{k} {v}" for k, v in miss.family.value_counts().items()))
log("  misses with DFT >= 0.5 muB/atom: " + str(int((miss.mag >= 0.5).sum())) + f"; the lowest DFT moments among the shortlist: "
    + ", ".join(f"N {t.N} {t.formula} {t.mag:.2f}" for t in sl.nsmallest(5, "mag").itertuples()))

log("\nD. THE TWO STRUCTURES WHOSE TYPE CHANGED IN DFT")
for N in (159, 284):
    t = d[d.N == N].iloc[0]
    log(f"  N {N} {t.formula} ({t.family}; support {t.support}, members {t.n_members}): DFT {t.mag:.2f} muB/atom ({t.mag_fu:.2f}/f.u.), "
        f"screen {t.sd:.2f}; DFT dE {t.dft_dE_labelhull:+.3f}, MACE dE {t.mace_dE_eV_per_atom:+.3f}; type kept {t.type_kept_vs_sent}")

log("\nE. THE ENERGY COUNTS OF RESULTS 3.9 RE-CHECKED WITH THE MANUSCRIPT'S BARS (0.02, 0.04)")
log(f"  shortlist within the window (dE <= 0.10): {int((sl.dft_dE_labelhull <= 0.10).sum())}; within two bars (<= 0.04): "
    f"{int((sl.dft_dE_labelhull <= 0.04).sum())}; within one bar (<= 0.02): {int((sl.dft_dE_labelhull <= 0.02).sum())}; below the hull: "
    f"{int((sl.dft_dE_labelhull < 0).sum())}")
log(f"  |DFT - MACE| <= 0.02: {int((d.dft_minus_mace_Ef.abs() <= 0.02).sum())} of 374; <= 0.04: {int((d.dft_minus_mace_Ef.abs() <= 0.04).sum())}")

log("\nF. CANDIDATES DFT CONFIRMS (novel, in the shortlist, DFT dE <= 0.10, DFT moment at or above the yardstick)")
c = sl[sl.novel & (sl.dft_dE_labelhull <= 0.10) & (sl.mag >= y)]
log(f"  {len(c)} structures in {c.formula.nunique()} compositions; at or above 1.0 muB/atom: {int((c.mag >= 1.0).sum())} in "
    f"{c[c.mag >= 1.0].formula.nunique()}")
for cut in (0.04, 0.042):
    cc = c[(c.support >= 100) & (c.dft_dE_labelhull <= cut)]
    log(f"  with the composition's support >= 100 and DFT dE <= {cut}: {len(cc)} structures in {cc.formula.nunique()} compositions: "
        + ", ".join(sorted(cc.formula.unique())))
c2 = c[(c.support >= 100) & (c.dft_dE_labelhull <= 0.04)]
log("  of those, the largest group's representative itself within two bars (Table 7) against a smaller group only:")
for f, g in c2.groupby("formula"):
    big = g[g.n_members == g.support]
    log(f"    {f:14s} structures {len(g)}; largest group within two bars: {'yes' if len(big) else 'no'}; "
        + "; ".join(f"N {t.N} {t.mag:.2f}/atom dE {t.dft_dE_labelhull:+.3f} members {t.n_members}" for t in g.itertuples()))

log("\nG. TABLE 7 (the 13 compositions by the representative of the largest group): screen and DFT moments")
T7 = [212, 182, 199, 175, 143, 235, 156, 345, 148, 82, 258, 109, 13]
for N in T7:
    t = d[d.N == N].iloc[0]
    assert t.n_members == t.support and t["rank"] == N, (N, t.n_members, t.support, t["rank"])
    log(f"  N {N:3d} {t.formula:14s} {t.family:5s} cell {t.cell_atoms:3d} support {t.support:3d} MACE dE {t.value_eV_per_atom:+.3f} "
        f"DFT dE {t.dft_dE_labelhull:+.3f} screen {t.sd:.2f} DFT {t.mag:.2f} muB/atom ({t.mag_fu:.1f} per f.u.)")
t7 = d[d.N.isin(T7)]
log(f"  all 13 at or above the yardstick: {bool((t7.mag >= y).all())}; range {t7.mag.min():.2f} ({t7.loc[t7.mag.idxmin(), 'formula']}) to "
    f"{t7.mag.max():.2f} ({t7.loc[t7.mag.idxmax(), 'formula']}); screen range {t7.sd.min():.2f} to {t7.sd.max():.2f}; "
    f"ratio DFT/screen median {(t7.mag / t7.sd).median():.2f}")

log("\nH. THE STRONGEST MOMENTS WITHIN THE WINDOW (the shortlist, DFT dE <= 0.10)")
w = sl[sl.dft_dE_labelhull <= 0.10].nlargest(8, "mag")
for t in w.itertuples():
    log(f"  N {t.N:3d} {t.formula:12s} {t.family:5s} support {t.support:3d} DFT {t.mag:.2f} muB/atom ({t.mag_fu:.1f}/f.u.) dE {t.dft_dE_labelhull:+.3f}")
log(f"  DFT moment per atom over the 374: median {d.mag.median():.2f}, p10 {d.mag.quantile(.1):.2f}, p90 {d.mag.quantile(.9):.2f}, max {d.mag.max():.2f}")

log("\nI. FOR THE INTRODUCTION")
log(f"  the DFT moment reaches the yardstick for {int((sl.mag >= y).sum())} of 371 ({100 * (sl.mag >= y).mean():.1f} %) and for "
    f"{int((sl[sl['rank'] <= 100].mag >= y).sum())} of the first 100; confirmed candidates {len(c)} structures in {c.formula.nunique()} compositions")
log(f"\nwrote {out}")
fh.close()
