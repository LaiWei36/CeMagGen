"""count_harvest_2026-11-29.py -- the first two steps from the harvest to the candidate compositions, counted from the
500,000 kept samples of run_harvest40.slurm (gen_ce_focus40_500k.csv, which this repository does not include): the
samples reduce to 5,681 distinct compositions (multiples reduced), and 579 of them are dilute, with 85% or more of
their atoms on one element and outside every structure family, which leaves the 5,102 of directions_ce_focus40.csv.
The rules are those of directions_map_v2.py, imported from this folder: the reduction (reduced_key), the family within
6% of its ratio (assign_family, 'other' for none) and the dilute filter (max_frac at 0.85).

It writes one row per distinct composition: formula, n_samples (the samples that reduce to it), family,
max_element_fraction, dilute, kept. With --map it checks the kept rows against the directions map: the same
compositions, the same families and the same sample counts.

Usage: python count_harvest_2026-11-29.py <gen_ce_focus40_500k.csv> <out.csv> [--map directions_ce_focus40.csv]
"""
import argparse
import csv
import importlib.util
import os.path as osp
import sys

HERE = osp.dirname(osp.abspath(__file__))
spec = importlib.util.spec_from_file_location("directions_map_v2", osp.join(HERE, "directions_map_v2.py"))
dm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dm)
DILUTE = 0.85

ap = argparse.ArgumentParser()
ap.add_argument("samples")
ap.add_argument("out")
ap.add_argument("--map", default=None)
args = ap.parse_args()

agg = dm.collect([args.samples])
n_samples = sum(d["count"] for d in agg.values())
rows = []
for key, d in agg.items():
    els = dm.elements_of(key)
    if not els <= dm.ALLOWED_ELEMENTS or (dm.REQUIRE_ELEMENT and dm.REQUIRE_ELEMENT not in els):
        sys.exit(f"STOP: {dm.canonical_formula(key)} lies outside the Ce-Co-Fe-Cu system")
    fam, _ = dm.assign_family(key)
    mf = dm.max_frac(key)
    dilute = fam == "other" and mf >= DILUTE
    rows.append({"formula": dm.canonical_formula(key), "n_samples": d["count"], "family": fam,
                 "max_element_fraction": f"{mf:.3f}", "dilute": "yes" if dilute else "no",
                 "kept": "no" if dilute else "yes"})
rows.sort(key=lambda r: r["formula"])
with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
kept = [r for r in rows if r["kept"] == "yes"]
print(f"samples {n_samples:,}; distinct compositions {len(rows):,}; dilute {len(rows) - len(kept):,}; kept {len(kept):,}")
if args.map:
    with open(args.map, newline="") as fh:
        m = {r["formula"]: r for r in csv.DictReader(fh)}
    same = (set(m) == {r["formula"] for r in kept}
            and all(m[r["formula"]]["family"] == r["family"] and int(m[r["formula"]]["model_count"]) == r["n_samples"]
                    for r in kept))
    print(f"the kept rows against {osp.basename(args.map)}: "
          f"{'the same compositions, families and sample counts' if same else 'DIFFERENT'}")
    if not same:
        sys.exit(1)
