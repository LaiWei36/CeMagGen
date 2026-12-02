"""formatcheck_june_numbers.py -- every number that Methods 2.2.7 and Results 3.2 of the draft take from the
held-out format check with the DEPLOYED June CIF-LLaMA weights (generation job 22689686, array 0-7,
2026-10-06/07; scoring job 22772408, 2026-10-09; decisions A and B of 2026-10-05).

Inputs
  CIF_LLaMA/structure_generation/formatcheck_june_results.csv      one row per generated file (35,000)
  CIF_LLaMA/structure_generation/formatcheck_june_repair_report.csv the reader's report (denominators)
  CIF_LLaMA/structure_generation/formatcheck_june_verdicts.csv     one row per resolved file
  verification_records/heldout_prompts_check_2026-10-05/heldout35k/test_lines_1_35000.csv
      per-line description of the prompts (source, elements, atoms, true space group, overlap flags)
Run (hull_env):  python -B formatcheck_june_numbers.py > formatcheck_june_numbers_2026-10-09.log
Conventions: denominators are the repair-report rows (one per generated file); rates are
over ALL generated files unless the line says otherwise; pandas only.
"""
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "<path to the project tree>"
SG = ROOT + "/CIF_LLaMA/structure_generation"
VR = ROOT + "/<top-level folder>/second manuscript draft/verification_records"
BINS = ["1-3", "4-20", "21-40", "41-60", "61-80", "81-100", "101-112", ">112"]
VERDICTS = ["valid", "formula", "multiplicity", "bond_length", "space_group", "error"]
# Results 3.3, Table tab:batch-size (valid % of all generated files of the batch, by cell size)
BATCH_VALID = {"4-20": 31.2, "21-40": 10.2, "41-60": 7.0, "61-80": 1.9, "81-100": 2.1, "101-112": 2.2}
# sacct Elapsed of the eight generation tasks (pasted 2026-10-09), h:mm:ss
ELAPSED = ["1:28:23", "1:26:23", "1:26:38", "1:39:05", "1:25:49", "1:23:57", "1:33:53", "2:07:56"]


def pct(k, n):
    return f"{100.0 * k / n:.2f}%" if n else "n/a"


res = pd.read_csv(f"{SG}/formatcheck_june_results.csv")
rep = pd.read_csv(f"{SG}/formatcheck_june_repair_report.csv")
ver = pd.read_csv(f"{SG}/formatcheck_june_verdicts.csv")
lines = pd.read_csv(f"{VR}/heldout_prompts_check_2026-10-05/heldout35k/test_lines_1_35000.csv")

print("=" * 100)
print("A. INTEGRITY")
print(f"results rows {len(res):,}; repair-report rows {len(rep):,}; verdict rows {len(ver):,}; prompt-table rows {len(lines):,}")
assert len(res) == 35000 and len(rep) == 35000 and len(lines) == 35000
assert set(res.material_id) == set(rep.material_id), "results and repair report differ in ids"
assert set(ver.material_id) <= set(res.material_id), "verdict ids outside the results"
assert sorted(res.truth_line) == list(range(1, 35001)), "truth lines are not exactly 1..35000"
assert res.resolved.sum() == len(ver), "one verdict per resolved file"
df = res.merge(lines, left_on="truth_line", right_on="line", how="left", validate="one_to_one")
assert df.line.notna().all()
assert (df.cellcomp == df.data_comp).all(), "cell composition of the results differs from the prompt table"
assert (df.cell_atoms == df.atoms.round().astype(int)).all(), "atom counts differ"
df = df.merge(rep[["material_id", "n_sites", "declared_total", "obtained_total", "max_displacement_ang",
                   "min_interatomic_ang", "reasons"]], on="material_id", how="left", validate="one_to_one")
print("joined: compositions, atom counts and ids agree on all 35,000 rows")
N = len(df)

print("\n" + "=" * 100)
print("B. TOTALS (rates over all 35,000 generated files)")
resolved = df.resolved.astype(bool)
print(f"resolved by the reader {resolved.sum():,} ({pct(resolved.sum(), N)}); flagged {(~resolved).sum():,} ({pct((~resolved).sum(), N)})")
vc = df.verdict.value_counts()
for k in VERDICTS:
    print(f"   {k:14s} {vc.get(k, 0):7,} ({pct(vc.get(k, 0), N)} of all; {pct(vc.get(k, 0), resolved.sum())} of resolved)")
other = [k for k in vc.index if k not in VERDICTS + ["not_repaired"]]
print(f"   other verdicts: {other if other else 'none'}; not_repaired {vc.get('not_repaired', 0):,}")
valid = df.verdict == "valid"
print(f"valid {valid.sum():,} ({pct(valid.sum(), N)} of all files, {pct(valid.sum(), resolved.sum())} of resolved)")
print(f"cell-range check passed {df.cell_range_ok.sum():,} ({pct(df.cell_range_ok.sum(), N)}); valid and cell range {(valid & df.cell_range_ok).sum():,}")
fails = (~valid) & resolved
print(f"failures among resolved files {fails.sum():,}; bond_length share of them {pct((df.verdict == 'bond_length').sum(), fails.sum())}")
print(f"one criterion fails in sum: formula+multiplicity+space_group+error = {sum(vc.get(k, 0) for k in ['formula', 'multiplicity', 'space_group', 'error']):,}")

print("\n" + "=" * 100)
print("C. THE READER ON THE 35,000 FILES")
flag = df[~resolved]
print(f"flagged {len(flag):,}: obtained more atoms than declared {(flag.obtained_total > flag.declared_total).sum():,}, fewer {(flag.obtained_total < flag.declared_total).sum():,}, equal totals {(flag.obtained_total == flag.declared_total).sum():,}")
print("flagged reasons (value counts):")
print(flag.reasons.fillna("(none)").value_counts().head(12).to_string())
r = df[resolved]
moved = r.max_displacement_ang > 1e-6
print(f"\nrounding images merged (max_displacement_ang > 1e-6 A) in {moved.sum():,} of {len(r):,} resolved files ({pct(moved.sum(), len(r))}); "
      f"median of the moved {1e3 * r.max_displacement_ang[moved].median():.3f} mA; 99th percentile {1e3 * r.max_displacement_ang[moved].quantile(0.99):.3f} mA; "
      f"maximum {1e3 * r.max_displacement_ang.max():.2f} mA")
short = r.min_interatomic_ang < 0.5
print(f"short contacts under 0.5 A reported by the reader in {short.sum():,} resolved files; min_interatomic_ang defined for {r.min_interatomic_ang.notna().sum():,}")
print(f"resolved files with n_sites (asymmetric unit) median {r.n_sites.median():.0f}, max {r.n_sites.max()}")

print("\n" + "=" * 100)
print("D. BY PROMPTED CELL SIZE (counts; rates as % of the files of the bin)")
rows = []
for b in BINS:
    s = df[df.size_bin == b]
    n = len(s)
    v = s.verdict.value_counts()
    rows.append({"bin": b, "files": n, "resolved": s.resolved.sum(), "resolved%": 100 * s.resolved.mean(),
                 "valid": v.get("valid", 0), "valid%": 100 * v.get("valid", 0) / n,
                 "formula": v.get("formula", 0), "multiplicity": v.get("multiplicity", 0),
                 "bond": v.get("bond_length", 0), "bond%": 100 * v.get("bond_length", 0) / n,
                 "space_group": v.get("space_group", 0), "error": v.get("error", 0),
                 "valid%ofresolved": 100 * v.get("valid", 0) / max(s.resolved.sum(), 1),
                 "batch valid%": BATCH_VALID.get(b, np.nan)})
tab = pd.DataFrame(rows)
with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
    print(tab.to_string(index=False))
win = df[(df.cell_atoms >= 4) & (df.cell_atoms <= 112)]
print(f"\ninside the batch window 4-112 atoms: {len(win):,} files ({pct(len(win), N)}), resolved {pct(win.resolved.sum(), len(win))}, valid {pct((win.verdict == 'valid').sum(), len(win))}, bond failures {pct((win.verdict == 'bond_length').sum(), len(win))}")
big = df[df.cell_atoms > 40]
print(f"above 40 atoms: {len(big):,} files, resolved {pct(big.resolved.sum(), len(big))}, valid {pct((big.verdict == 'valid').sum(), len(big))}, bond failures {pct((big.verdict == 'bond_length').sum(), len(big))}")
mid = df[(df.cell_atoms >= 41) & (df.cell_atoms <= 112)]
print(f"41-112 atoms: {len(mid):,} files, resolved {pct(mid.resolved.sum(), len(mid))}, valid {pct((mid.verdict == 'valid').sum(), len(mid))}, bond failures {pct((mid.verdict == 'bond_length').sum(), len(mid))}")
small = df[df.cell_atoms <= 20]
print(f"1-20 atoms: {len(small):,} files, valid {pct((small.verdict == 'valid').sum(), len(small))}")
# Spearman-free statement of monotonicity: valid% by finer bins of 10 atoms up to 120
print("\nvalid % by 10-atom bins (files >= 30 only):")
edges = list(range(0, 121, 10)) + [10 ** 6]
cut = pd.cut(df.cell_atoms, bins=edges, right=True)
g = df.groupby(cut, observed=True).agg(files=("verdict", "size"), valid=("verdict", lambda x: (x == "valid").sum()))
g["valid%"] = 100 * g.valid / g.files
print(g[g.files >= 30].to_string())

print("\n" + "=" * 100)
print("E. VALID RATE BY PROMPT PROPERTY (rates over the files of the group)")


def by(col, label=None, order=None):
    label = label or col
    g = df.groupby(col, observed=True).agg(files=("verdict", "size"), resolved=("resolved", "sum"),
                                           valid=("verdict", lambda x: (x == "valid").sum()),
                                           bond=("verdict", lambda x: (x == "bond_length").sum()))
    g["resolved%"] = 100 * g.resolved / g.files
    g["valid%"] = 100 * g.valid / g.files
    g["bond%"] = 100 * g.bond / g.files
    if order is not None:
        g = g.reindex([o for o in order if o in g.index])
    print(f"\n-- by {label}")
    with pd.option_context("display.float_format", "{:.2f}".format):
        print(g.to_string())


by("n_elements", "number of elements")
by("source", "source database")
by("crystal_system", "crystal system of the true structure",
   order=["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"])
by("intermetallic", "intermetallic (no nonmetal or metalloid)")
by("has_Ce", "contains Ce")
by("cell_in_train", "cell composition also in the training split")
by("red_in_train", "reduced formula also in the training split")
sub = df[df.in_CeCoFeCu]
print(f"\n-- the 19 prompts inside Ce-Co-Fe-Cu: valid {(sub.verdict == 'valid').sum()} of {len(sub)}")
print(sub[["truth_line", "cellcomp", "sg", "space_group", "verdict"]].to_string(index=False))

print("\n" + "=" * 100)
print("F. DECLARED SPACE GROUP OF THE GENERATED FILE AGAINST THE TRUE STRUCTURE'S (not a format criterion; information)")
same = (df.space_group.astype(str).str.strip() == df.sg.astype(str).str.strip())
print(f"all files: same symbol {same.sum():,} of {N:,} ({pct(same.sum(), N)})")
print(f"resolved: {same[resolved].sum():,} of {resolved.sum():,} ({pct(same[resolved].sum(), resolved.sum())})")
print(f"valid: {same[valid].sum():,} of {valid.sum():,} ({pct(same[valid].sum(), valid.sum())})")
cs_gen = df.space_group.astype(str)
print(f"generated files declaring the true structure's crystal system is not computed here (needs symbol -> system map); symbol equality above is the strict test")
top = df.space_group.value_counts().head(10)
print("ten most declared space groups in the generated files:")
print(top.to_string())
print("ten most frequent true space groups among the prompts:")
print(df.sg.value_counts().head(10).to_string())

print("\n" + "=" * 100)
print("G. BOND-LENGTH SCORE")
bl = pd.to_numeric(df.bond_length_score, errors="coerce")
print(f"bond_length_score of valid files: min {bl[valid].min():.3f}; of bond failures: median {bl[df.verdict == 'bond_length'].median():.3f}, "
      f"10th percentile {bl[df.verdict == 'bond_length'].quantile(0.10):.3f}")

print("\n" + "=" * 100)
print("H. TIMING OF THE GENERATION (sacct Elapsed, eight A100 tasks of 4,375 prompts, batch 16)")
secs = []
for e in ELAPSED:
    h, m, s = (int(x) for x in e.split(":"))
    secs.append(3600 * h + 60 * m + s)
tot = sum(secs)
print(f"per task {[round(x / 3600, 2) for x in secs]} h; total {tot / 3600:.2f} A100-hours; mean {tot / 8 / 3600:.2f} h; "
      f"per prompt {tot / 35000:.2f} s per A100 (includes model loading); scoring job 22772408: 6 min 47 s on 32 cores")

print("\n" + "=" * 100)
print("I. SIDE BY SIDE WITH THE BATCH (Results 3.3, Table tab:batch-size): valid % of all files by cell size")
for b in ["4-20", "21-40", "41-60", "61-80", "81-100", "101-112"]:
    s = df[df.size_bin == b]
    print(f"   {b:8s} held-out {100 * (s.verdict == 'valid').mean():6.1f}%  ({len(s):6,} files)   batch {BATCH_VALID[b]:5.1f}%")
print("done")
