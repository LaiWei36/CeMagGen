"""What DFT shows about MagSieve's demotions (the 371 shortlisted).
Read-only. Run with the python of the ChemGNN environment. Log: merge_magsieve_2026-11-02.log
"""
import pandas as pd
from scipy import stats

VR = "<path to the project tree>/<top-level folder>/second manuscript draft/verification_records"
d = pd.read_csv(VR + "/dft_shortlist_round2_2026-10-29/compare_shortlist_dft_2026-10-29.csv")
DFT = "mag_abs_per_atom"
Y = float(d.loc[d.N == 371, DFT].iloc[0])
s = d[d.in_shortlist]
dem = s[s.magsieve_demoted.astype(bool)]
nd = s[~s.magsieve_demoted.astype(bool)]
a1, a2 = int((dem[DFT] < Y).sum()), int((nd[DFT] < Y).sum())
print(f"shortlist {len(s)}: demoted by MagSieve {len(dem)}, not demoted {len(nd)}")
print(f"below the yardstick ({Y:.3f}): demoted {a1} of {len(dem)} ({a1 / len(dem):.0%}), not demoted {a2} of {len(nd)} ({a2 / len(nd):.0%}); "
      f"of the {a1 + a2} below, {a1} demoted; Fisher two-sided p = {stats.fisher_exact([[a1, len(dem) - a1], [a2, len(nd) - a2]])[1]:.3f}")
r1 = dem[DFT] / dem.sdchemgnn_moment_muB_per_atom
r2 = nd[DFT] / nd.sdchemgnn_moment_muB_per_atom
print(f"DFT / undecorated prediction: demoted median {r1.median():.3f}, not demoted {r2.median():.3f}; Mann-Whitney two-sided p = {stats.mannwhitneyu(r1, r2).pvalue:.1e}")
print(f"routed classes over the 374: {d.magsieve_routed_class.value_counts().to_dict()}")
for N in (372, 373, 374):
    r = d[d.N == N].iloc[0]
    print(f"  below-the-yardstick control N {N} {r.formula}: DFT {r[DFT]:.3f} muB/atom (yardstick {Y:.3f})")
