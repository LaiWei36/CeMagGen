"""fm4_analysis_2026-11-03.py -- how often a format-check output is the same structure as its own
test CIF (the CIF whose header line was its prompt).

Inputs
  work/match_results_2026-11-03.jsonl                       fm3, one record per line (last one wins)
  CIF_LLaMA/structure_generation/formatcheck_june_results.csv   the paper's per-CIF outcomes
  CIF_LLaMA/structure_generation/formatcheck_june_repair_report.csv   the cluster reader's report
  verification_records/heldout_prompts_check_2026-10-05/heldout35k/test_lines_1_35000.csv
      per-prompt flags (cell composition in the training split, with the same space group, ...)
Definitions (as in the paper)
  resolved  the multiplicity-checked reader resolves every site (34,940 in the paper)
  valid     verdict 'valid' (the four criteria) and the cell-range check (33,083 in the paper)
  match     StructureMatcher(ltol 0.2, stol 0.3, angle_tol 5, primitive_cell, scale, no supercell)
            .fit(test structure, generated structure), as in fm3
  Rates are over all valid (or all resolved) outputs of the bin; a line without a comparison
  (no reference structure, a timeout, an error) counts as no match and is reported.
Writes match_per_line_2026-11-03.csv (pandas only; never open it in Excel).
Run: python -I -B fm4_analysis_2026-11-03.py > fm4_analysis_2026-11-03.log
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "<path to the project tree>"
SG = ROOT + "/CIF_LLaMA/structure_generation"
VR = ROOT + "/<top-level folder>/second manuscript draft/verification_records"
HERE = os.path.dirname(os.path.abspath(__file__))
MATCH = os.path.join(HERE, "work", "match_results_2026-11-03.jsonl")
OUT_CSV = os.path.join(HERE, "match_per_line_2026-11-03.csv")
BINS = ["1-3", "4-20", "21-40", "41-60", "61-80", "81-100", "101-112", ">112"]
BIN_LABEL = {"1-3": "1 to 3", "4-20": "4 to 20", "21-40": "21 to 40", "41-60": "41 to 60",
             "61-80": "61 to 80", "81-100": "81 to 100", "101-112": "101 to 112", ">112": "Over 112"}


def pct(k, n):
    return f"{100.0 * k / n:5.1f}%" if n else "  n/a"


recs = {}
n_bad = 0
with open(MATCH, encoding="utf-8") as fh:
    for x in fh:
        if x.strip():
            try:
                r = json.loads(x)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            recs[r["line"]] = r
m = pd.DataFrame(list(recs.values()))
if n_bad:
    print(f"WARNING: {n_bad} unreadable record lines skipped")
res = pd.read_csv(f"{SG}/formatcheck_june_results.csv")
rep = pd.read_csv(f"{SG}/formatcheck_june_repair_report.csv")
lines = pd.read_csv(f"{VR}/heldout_prompts_check_2026-10-05/heldout35k/test_lines_1_35000.csv",
                    usecols=["line", "id", "sg", "crystal_system", "n_elements", "cell_in_train",
                             "cellsg_in_train", "red_in_train", "redsg_in_train"])

print("=" * 100)
print("A. INTEGRITY")
print(f"match records {len(m):,} (distinct lines); results rows {len(res):,}; repair-report rows {len(rep):,}")
assert len(res) == 35000 and len(rep) == 35000 and len(lines) == 35000
missing = sorted(set(res.truth_line) - set(m.line))
print(f"lines without a match record: {len(missing)}" + (f" (first {missing[:10]})" if missing else ""))
df = res.merge(m, left_on="truth_line", right_on="line", how="left", suffixes=("", "_m"),
               validate="one_to_one")
has = df.material_id_m.notna()
assert (df.material_id[has] == df.material_id_m[has]).all(), "material ids differ"
assert (df.cell_atoms[has] == df.cell_atoms_m[has]).all(), "cell atom counts differ"
if missing:
    print("WARNING: PARTIAL RESULTS, the rates below are not final")
df = df.merge(rep[["material_id", "resolved"]].rename(columns={"resolved": "resolved_report"}),
              on="material_id", how="left", validate="one_to_one")
df = df.merge(lines, left_on="truth_line", right_on="line", how="left", suffixes=("", "_l"),
              validate="one_to_one")
assert (df.test_id[has] == df.id[has]).all(), "test ids differ from the prompt table"
for c in ("timeout", "crash"):
    if c not in df:
        df[c] = False
    df[c] = df[c].eq(True)

resolved = df.resolved.astype(bool)
local = df.gen_resolved.eq(True)
print(f"resolved (paper, formatcheck_june_results.csv) {resolved.sum():,}; by the cluster reader's report "
      f"{df.resolved_report.astype(bool).sum():,}; by the reader rerun here {local.sum():,}; "
      f"disagreements paper vs rerun {(resolved != local).sum()}")
valid = (df.verdict == "valid") & df.cell_range_ok.astype(bool)
print(f"valid (verdict 'valid' and the cell-range check) {valid.sum():,}  (paper: 33,083)")
assert valid.sum() == 33083 and resolved.sum() == 34940
assert not (valid & ~resolved).any()
print(f"valid outputs whose rebuilt structure has the prompted atom count: "
      f"{(df.gen_atoms[valid] == df.cell_atoms[valid]).sum():,} of {valid.sum():,}")
print(f"resolved outputs: the repaired CIF parsed as compare_to_prototype.py parses it "
      f"(calculate_cif_similarity.parse_structure) has the reader's atom count for "
      f"{(df.gen_pm_atoms[resolved] == df.gen_atoms[resolved]).sum():,} of {resolved.sum():,}")
same_comp = df.gen_formula == df.ref_formula
print(f"valid outputs with the reduced composition of their test structure: {same_comp[valid].sum():,} of {valid.sum():,}")

print("\n" + "=" * 100)
print("B. THE TEST CIFs (reference structures)")
hdr = df.cell_atoms
r_ok = df.ref_reader_resolved.eq(True) & (df.ref_reader_atoms == hdr)
p_ok = df.ref_pm_atoms.notna() & (df.ref_pm_atoms == hdr)
p_err = df.ref_pm_error.fillna("").astype(str).str.len() > 0
plain_ok = df.ref_plain_atoms == hdr
print("format (fm2): all 35,000 test CIFs list the asymmetric unit with an identity-only operator loop "
      "and 4-decimal coordinates, the format of the generated CIFs")
print(f"multiplicity-checked reader: resolved to the header's atom count {r_ok.sum():,}; flagged "
      f"{(~df.ref_reader_resolved.eq(True)).sum():,}; resolved to another count "
      f"{(df.ref_reader_resolved.eq(True) & (df.ref_reader_atoms != hdr)).sum():,}; "
      f"exceptions {df.get('ref_reader_error', pd.Series(dtype=str)).notna().sum()}")
print(f"pymatgen CifParser after removing the identity-only loop (calculate_cif_similarity.parse_structure): "
      f"header's atom count {p_ok.sum():,}; another count {(df.ref_pm_atoms.notna() & ~p_ok).sum():,}; "
      f"parse errors {p_err.sum():,}")
print(f"plain pymatgen CifParser (identity-only loop kept): header's atom count {plain_ok.sum():,} of 35,000 "
      f"(the rest come out as the asymmetric unit or a part of the cell)")
print(f"reader and pymatgen both at the header's count {(r_ok & p_ok).sum():,}; reader only {(r_ok & ~p_ok).sum():,}; "
      f"pymatgen only {(~r_ok & p_ok).sum():,}; neither {(~r_ok & ~p_ok).sum():,}")
print("reference used (rule of fm3: reader, else pymatgen, else none):")
print(df.ref_source.fillna("not recorded").value_counts().to_string())
ex = df[~r_ok & df.ref_reader_reasons.notna()]
if len(ex):
    print("test CIFs the reader did not resolve to the header's count (first 10):")
    print(ex[["truth_line", "cellcomp", "test_sg", "ref_reader_atoms", "ref_pm_atoms", "ref_reader_reasons"]]
          .head(10).to_string(index=False))

print("\n" + "=" * 100)
print("C. COMPARISONS")
import pymatgen.core
from pymatgen.analysis.structure_matcher import StructureMatcher
_sm = StructureMatcher().as_dict()
print(f"matcher (fm3): pymatgen {pymatgen.core.__version__} StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5.0, "
      f"primitive_cell=True, scale=True, attempt_supercell=False, allow_subset=False), SpeciesComparator, no species "
      f"mapping; the defaults of this pymatgen are ltol {_sm['ltol']}, stol {_sm['stol']}, angle_tol {_sm['angle_tol']}, "
      f"primitive_cell {_sm['primitive_cell']}, scale {_sm['scale']}, attempt_supercell {_sm['attempt_supercell']}, "
      f"comparator {_sm['comparator']['@class']}; verdict fit(test structure, generated structure)")
fit = df.fit
compared = fit.notna()
match = fit.eq(True)
fit_err = df.fit_note.fillna("").astype(str).str.startswith("fit_error")
print(f"resolved outputs compared {compared[resolved].sum():,} of {resolved.sum():,}; "
      f"no reference {(resolved & (df.fit_note == 'no_reference')).sum()}; "
      f"timeouts {(resolved & df.timeout).sum()} (at the fit {(resolved & df.timeout & (df.timeout_stage == 'fit')).sum() if 'timeout_stage' in df else 0}, "
      f"at the RMS after a recorded fit {(resolved & df.timeout & (df.timeout_stage == 'rms')).sum() if 'timeout_stage' in df else 0}, "
      f"while parsing {(resolved & df.timeout & (df.timeout_stage == 'parse')).sum() if 'timeout_stage' in df else 0}); "
      f"worker crashes {(resolved & df.crash).sum()}; matcher errors {(resolved & fit_err).sum()}")
print(f"unresolved outputs (no generated structure): {(~resolved).sum()}; any compared anyway: {compared[~resolved].sum()}")
if "t_fit" in df:
    tf = df.t_fit[compared]
    print(f"matcher time per comparison: median {tf.median():.3f} s, 99th percentile {tf.quantile(0.99):.2f} s, "
          f"max {tf.max():.1f} s")

print("\n" + "=" * 100)
print("D. MATCH RATES (match = the generated structure is the test CIF's structure)")
print(f"valid outputs    {match[valid].sum():6,} of {valid.sum():6,} match  {pct(match[valid].sum(), valid.sum())}")
print(f"resolved outputs {match[resolved].sum():6,} of {resolved.sum():6,} match  {pct(match[resolved].sum(), resolved.sum())}")
inv = resolved & ~valid
print(f"resolved but not valid {match[inv].sum():,} of {inv.sum():,} match {pct(match[inv].sum(), inv.sum())}; "
      f"by verdict: " + "; ".join(f"{v} {match[inv & (df.verdict == v)].sum()}/{(inv & (df.verdict == v)).sum()}"
                                  for v in ["formula", "multiplicity", "bond_length", "space_group", "error"]))
print(f"all 35,000 outputs: valid and matching {(match & valid).sum():,} ({pct((match & valid).sum(), len(df))})")
rms = df.rms[valid & match]
print(f"normalized RMS displacement of the valid matches: median {rms.median():.4f}, "
      f"90th percentile {rms.quantile(0.9):.4f}, max {rms.max():.4f} (defined for {rms.notna().sum():,})")

print("\nby prompted cell size (the bins of Supplementary Table S2)")
rows = []
for b in BINS + ["All"]:
    s = df if b == "All" else df[df.size_bin == b]
    v = valid[s.index]
    rz = resolved[s.index]
    mt = match[s.index]
    rows.append({"cell size": BIN_LABEL.get(b, "All"), "CIFs": len(s),
                 "valid": int(v.sum()), "valid matched": int((mt & v).sum()),
                 "% of valid": round(100 * (mt & v).sum() / max(v.sum(), 1), 1),
                 "resolved": int(rz.sum()), "resolved matched": int((mt & rz).sum()),
                 "% of resolved": round(100 * (mt & rz).sum() / max(rz.sum(), 1), 1),
                 "valid+matched % of CIFs": round(100 * (mt & v).sum() / len(s), 1)})
tab = pd.DataFrame(rows)
print(tab.to_string(index=False))

print("\n" + "=" * 100)
print("E. CONTEXT FOR THE VALID OUTPUTS (rates over the valid outputs of each group)")


def group(mask_name, masks):
    print(f"\n-- {mask_name}")
    for name, mk in masks:
        vv = valid & mk
        print(f"   {name:62s} {match[vv].sum():6,} of {vv.sum():6,}  {pct(match[vv].sum(), vv.sum())}")


same_sg = df.gen_sg.astype(str).str.strip() == df.test_sg.astype(str).str.strip()
group("declared space group of the output against the test CIF's",
      [("same symbol", same_sg), ("another symbol", ~same_sg)])
cit = df.cell_in_train.astype(bool)
csg = df.cellsg_in_train.astype(bool)
group("the prompt (cell composition) in the training split",
      [("not in the training split", ~cit),
       ("in it with the test CIF's space group", cit & csg),
       ("in it, only with other space groups", cit & ~csg)])
print(f"   (all prompts: not in training {(~cit).sum():,}; with the same space group {(cit & csg).sum():,}; "
      f"only with other space groups {(cit & ~csg).sum():,})")
order = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]
group("crystal system of the test structure", [(c, df.crystal_system == c) for c in order])
group("number of elements", [(str(n), df.n_elements == n) for n in sorted(df.n_elements.unique())])
bins_cit = [(BIN_LABEL[b] + ", prompt not in training", (df.size_bin == b) & ~cit) for b in BINS] + \
           [(BIN_LABEL[b] + ", prompt in training (other space groups)", (df.size_bin == b) & cit) for b in BINS]
group("cell size and training overlap of the prompt", bins_cit)

print("\n" + "=" * 100)
print("F. CHECKS")
noref = df.ref_source == "none"
print("lines without a reference structure (test CIF flagged by the reader and wrong in pymatgen too):")
print(df.loc[noref, ["truth_line", "cellcomp", "size_bin", "test_sg", "gen_sg", "resolved", "verdict"]]
      .assign(valid=valid[noref]).to_string(index=False))
vn = valid & ~noref
print(f"valid outputs with a reference {vn.sum():,}: matched {match[vn].sum():,} ({pct(match[vn].sum(), vn.sum())}); "
      f"resolved outputs with a reference {(resolved & ~noref).sum():,}: matched {match[resolved & ~noref].sum():,} "
      f"({pct(match[resolved & ~noref].sum(), (resolved & ~noref).sum())})")
dis = resolved & (df.gen_pm_atoms != df.gen_atoms)
print(f"resolved outputs whose repaired CIF parses to another atom count by the pymatgen route: {dis.sum()} "
      f"(valid among them {(dis & valid).sum()})")
print(df.loc[dis, ["truth_line", "cellcomp", "gen_sg", "gen_atoms", "gen_pm_atoms", "verdict", "fit"]].to_string(index=False))
dc = valid & ~noref & (df.gen_formula != df.ref_formula)
print(f"valid outputs with a reference whose reduced composition differs from the test structure's: {dc.sum()}")
mm = valid & match
print(f"valid matches whose declared space group symbol differs from the test CIF's: {(mm & ~same_sg).sum():,}; "
      f"valid non-matches that declare the test CIF's symbol: {(valid & ~match & same_sg).sum():,}")

cols = ["truth_line", "material_id", "test_id", "cellcomp", "cell_atoms", "size_bin", "resolved", "verdict",
        "cell_range_ok", "gen_sg", "test_sg", "gen_atoms", "ref_source", "ref_reader_atoms", "ref_pm_atoms",
        "ref_plain_atoms", "fit", "fit_note", "rms", "max_dist", "timeout", "crash"]
out = df[[c for c in cols if c in df]].copy()
out.insert(8, "valid", valid)
out.to_csv(OUT_CSV, index=False)
print(f"\nwrote {OUT_CSV} ({len(out):,} rows)")
