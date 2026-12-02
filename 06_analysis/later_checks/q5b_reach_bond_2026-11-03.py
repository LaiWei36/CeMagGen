"""Q5b (read-only): for Supplementary Table S3, per cell-size bin of the 2,341,800 CIFs generated for the selected
compositions, the share of the bin's CIFs that reach the bond-length criterion (they pass the reader, the formula and
the multiplicity criteria: verdict bond_length, space_group or valid), the bond failures (verdict bond_length, the
definition of Table S2), and the bond failures among the CIFs that reach the test.
Usage: <ChemGNN python> -I -B q5b_reach_bond_2026-11-03.py <batch2_structures.csv.gz>
"""
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
d = pd.read_csv(sys.argv[1], usecols=["size_bin", "verdict"], dtype={"size_bin": str, "verdict": str})
ct = pd.crosstab(d.size_bin, d.verdict.fillna("NaN"))
ct.loc["All"] = ct.sum()
n = ct.sum(axis=1)
reach = ct["bond_length"] + ct["space_group"] + ct["valid"]
out = pd.DataFrame({"CIFs": n, "reach_pct": 100 * reach / n, "bond_pct_of_bin": 100 * ct["bond_length"] / n,
                    "bond_pct_of_reach": 100 * ct["bond_length"] / reach, "valid_pct": 100 * ct["valid"] / n})
print(out.round(1).to_string())
