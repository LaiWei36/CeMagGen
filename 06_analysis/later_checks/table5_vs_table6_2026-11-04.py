"""table5_vs_table6_2026-11-04.py -- what separates Table 5 (the first 20 novel compositions by MagSieve rank, each by its
best-ranked representative) from Table 6 (the 13 novel top-tier compositions within two bars by DFT): for the 20
representatives of Table 5 (by their ranks N) it prints support, members, the DFT energy above the MP hull and the DFT moment,
and counts how many reach the top tier, lie within two bars and reach the yardstick (0.89 muB per atom in this run).

Usage: <ChemGNN python> -I -B table5_vs_table6_2026-11-04.py <compare_shortlist_dft_2026-10-29.csv>
"""
import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
d = pd.read_csv(sys.argv[1]).set_index("N")
RANKS = [1, 2, 3, 4, 6, 9, 10, 14, 15, 16, 17, 19, 22, 23, 24, 29, 32, 33, 34, 37]
t = d.loc[RANKS, ["formula", "support", "n_members", "family", "dft_dE_labelhull", "dft_mag_muB_per_atom",
                  "magsieve_score_muB_per_atom"]]
print(t.to_string(float_format=lambda x: f"{x:.3f}"))
print(f"top tier (support >= 100): {int((t.support >= 100).sum())} of 20")
print(f"representative in a group of at most 3 members: {int((t.n_members <= 3).sum())} of 20")
print(f"DFT within two bars (<= 0.04): {int((t.dft_dE_labelhull <= 0.04).sum())}; within the window (<= 0.10): "
      f"{int((t.dft_dE_labelhull <= 0.10).sum())}; at or above 0.89 muB/atom: {int((t.dft_mag_muB_per_atom >= 0.89).sum())}")
print(f"median DFT moment {t.dft_mag_muB_per_atom.median():.2f}; median DFT dE {t.dft_dE_labelhull.median():+.3f}")
s = d[d.in_shortlist.astype(str).str.lower() == "true"]
print(f"the whole shortlist (n {len(s)}): median DFT dE {s.dft_dE_labelhull.median():+.3f}; within two bars "
      f"{int((s.dft_dE_labelhull <= 0.04).sum())} ({100 * (s.dft_dE_labelhull <= 0.04).mean():.0f}%); groups of at most 3 "
      f"members {int((s.n_members <= 3).sum())} ({100 * (s.n_members <= 3).mean():.0f}%); median DFT moment "
      f"{s.dft_mag_muB_per_atom.median():.2f}")
print(f"Table 5's 20: within two bars {100 * (t.dft_dE_labelhull <= 0.04).mean():.0f}%; groups of at most 3 members "
      f"{100 * (t.n_members <= 3).mean():.0f}%")
