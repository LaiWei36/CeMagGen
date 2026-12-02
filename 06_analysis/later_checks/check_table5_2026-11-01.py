"""check_table5_2026-11-01.py -- the connections of Table 5 (the first 20 novel compositions of the shortlist, each by its
best-ranked representative) to Table 6 (the novel top-tier compositions within two bars of the hull by DFT, read by their largest
group) and to Fig. 8 (six candidate structures), for Results 3.7 of the draft. Reads the DFT comparison of the
second return (compare_shortlist_dft_2026-10-29.csv) merged with the is_largest column of the shortlist of 2026-10-22, prints the 20
rows of Table 5 with their DFT values, the counts within the window and at or above the yardstick (the DFT moment of CeFe2's
representative, N = 371), the top-tier compositions among the 20 and their largest-group representatives by DFT, and the yardstick
row. Output: check_table5_2026-11-01.log beside this script. Read-only.

Usage: python -I -B check_table5_2026-11-01.py > check_table5_2026-11-01.log
"""
import pandas as pd

MS = "<path to the project tree>/<top-level folder>/second manuscript draft/verification_records"
cmp = pd.read_csv(MS + r"\dft_shortlist_round2_2026-10-29\compare_shortlist_dft_2026-10-29.csv")
sl = pd.read_csv(MS + r"\magsieve_reps_2026-10-22\shortlist_B_CeFe2_2026-10-22.csv")[["material_id", "is_largest"]]
cmp = cmp.merge(sl, on="material_id", how="left")
yard = cmp[(cmp["formula"] == "CeFe2") & (cmp["is_largest"] == True)]
y = float(yard["dft_mag_muB_per_atom"].iloc[0])
cols = ["rank", "formula", "is_largest", "n_members", "support", "mace_dE_eV_per_atom", "dft_dE_labelhull", "dft_mag_muB_per_atom"]
print("the yardstick, CeFe2's largest-group representative:")
print(yard[cols].to_string())
t5 = [1, 2, 3, 4, 6, 9, 10, 14, 15, 16, 17, 19, 22, 23, 24, 29, 32, 33, 34, 37]
sub = cmp[cmp["rank"].isin(t5)].sort_values("rank")
print("the 20 rows of Table 5 in the DFT comparison:")
print(sub[cols].to_string())
print("within the window by DFT:", int((sub["dft_dE_labelhull"] <= 0.10).sum()),
      f"| at or above the yardstick ({y:.3f}):", int((sub["dft_mag_muB_per_atom"] >= y).sum()),
      "| within two bars:", list(sub[sub["dft_dE_labelhull"] <= 0.04]["formula"]))
print("outside the window:", sub[sub["dft_dE_labelhull"] > 0.10][["rank", "formula", "n_members", "dft_dE_labelhull"]].to_string(index=False))
top = sub[sub["support"] >= 100]["formula"].tolist()
print("top-tier among them (support >= 100):", top)
lg = cmp[cmp["formula"].isin(top) & (cmp["is_largest"] == True)].sort_values("dft_dE_labelhull")
print("their largest-group representatives by DFT:")
print(lg[cols].to_string())
print("Table 6 check: CeFe10Co2 N=13 is_largest", bool(cmp[cmp["rank"] == 13]["is_largest"].iloc[0]),
      "| CeFe9Co2 rank 4 is the Fig. 8f structure, DFT moment", float(sub[sub["rank"] == 4]["dft_mag_muB_per_atom"].iloc[0]))
