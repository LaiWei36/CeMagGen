"""Q5: per-bin outcomes of the 2,341,800 CIFs generated for the selected compositions, from batch2_structures.csv.gz
(the per-structure table behind batch2_rates_by_bin.csv and Supplementary Table S3)."""
import sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
P = sys.argv[1]
d = pd.read_csv(P, usecols=["material_id", "cell_atoms", "size_bin", "resolved", "verdict", "valid", "bond_length_score"],
                dtype={"size_bin": str, "verdict": str})
print("rows", len(d), "; duplicate ids", int(d.material_id.duplicated().sum()))
print("verdict counts (all):")
print(d.verdict.value_counts(dropna=False).to_string())
print("\nresolved x verdict:")
print(pd.crosstab(d.verdict.fillna("NaN"), d.resolved.astype(str)).to_string())
print("\nvalid x verdict:")
print(pd.crosstab(d.verdict.fillna("NaN"), d.valid.astype(str)).to_string())
# size bins as in the table
chk = d.groupby("size_bin").cell_atoms.agg(["min", "max", "size"])
print("\nsize_bin ranges:\n", chk.to_string())
ct = pd.crosstab(d.size_bin, d.verdict.fillna("NaN"))
ct["CIFs"] = ct.sum(axis=1)
print("\ncounts by bin and verdict:\n", ct.to_string())
res = d.groupby("size_bin").agg(CIFs=("material_id", "size"), resolved=("resolved", "sum"), valid=("valid", "sum"))
res["bond"] = d[d.verdict == "bond_length"].groupby("size_bin").size()
res.loc["All"] = res.sum()
res["resolved_pct"] = 100 * res.resolved / res.CIFs
res["valid_pct"] = 100 * res.valid / res.CIFs
res["bond_pct_of_bin"] = 100 * res.bond / res.CIFs
res["bond_pct_of_resolved"] = 100 * res.bond / res.resolved
pd.set_option("display.width", 200)
print("\nper bin (percent of the bin's CIFs, and bond failures as a share of the resolved CIFs):")
print(res.round(1).to_string())
# bond-length score among the resolved CIFs that fail at bond length
print("\nbond_length_score of the bond-length failures by bin (median, p10, p90):")
b = d[d.verdict == "bond_length"]
print(b.groupby("size_bin").bond_length_score.describe(percentiles=[.1, .5, .9]).round(3).to_string())
