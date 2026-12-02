"""hull_from_labels.py -- convex hull of a chemical system built from the ChemGNN
TRAINING LABELS (mp_dataset.jsonl, formation_energy_per_atom on the Materials
Project summary scale), so that predictions and hull sit on ONE scale.

Why: the model learned formation energies from the MP summary collection, which
since the 2024.12 release mixes GGA, GGA+U and r2SCAN. A hull from GGA/GGA+U
entries only (deltaE_ref.py default) is offset from that scale by about +0.009
eV/atom on average and up to +0.064 in the Ce-Cu corner,
and the API's mixed thermo set collapses to the elements wherever a compound has
no r2SCAN calculation (test of 2026-09-26). Building the hull from the labels
themselves avoids both problems and can be validated: every training record's
own energy_above_hull must be reproduced.

Usage (stdlib + pymatgen; runs locally in hull_env or on the cluster):
    python hull_from_labels.py --infile batch2_score/hull/compositions_gga_ggau.data \
        --out batch2_score/hull/compositions_labelhull.data \
        --truth ../../<top-level folder>/v1_chemgnn_screening/reference/mp_reference_truth.csv
Input rows are `material_id, E_f[, old third column]` as deltaE_ref.py reads them;
the composition is the leading token of material_id. Output rows are
`material_id, E_f, deltaE` with deltaE = E_f - E_f^hull(composition), the same
convention as deltaE_ref.py, so a placeholder E_f of 0 yields minus the hull
formation energy at that composition.
"""
import argparse
import csv
import json
import os
import sys

from pymatgen.core import Composition
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram

HERE = os.path.dirname(os.path.abspath(__file__))


def load_label_entries(labels_path, elements):
    allowed = set(elements)
    entries, records = [], []
    with open(labels_path) as fh:
        for line in fh:
            r = json.loads(line)
            species = {t for t in r["poscar"].split("\n")[5].split() if t.isalpha()}
            if not species or not species <= allowed:
                continue
            comp = Composition(r["formula_pretty"])
            ef = float(r["formation_energy_per_atom"])
            entries.append(PDEntry(comp, ef * comp.num_atoms, name=r["material_id"]))
            records.append((r["material_id"], r["formula_pretty"], ef, float(r["energy_above_hull"])))
    for el in elements:                       # ground-state elements define zero formation energy
        entries.append(PDEntry(Composition(el), 0.0, name=f"{el}_ref"))
    return entries, records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=os.path.join(HERE, "..", "scripts", "dataset_mp", "mp_dataset.jsonl"))
    ap.add_argument("--elements", nargs="+", default=["Ce", "Co", "Fe", "Cu"])
    ap.add_argument("--infile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth", default=None, help="mp_reference_truth.csv: validate against MP energy_above_hull")
    a = ap.parse_args()

    entries, records = load_label_entries(a.labels, a.elements)
    pd_ = PhaseDiagram(entries)
    stable = sorted({e.name for e in pd_.stable_entries if not e.name.endswith("_ref")})
    print(f"label records in {'-'.join(a.elements)}: {len(records)}; stable compounds on the label hull: {len(stable)}")

    def hull_ef(comp):
        return pd_.get_hull_energy_per_atom(comp)       # element references are at 0, so this is E_f of the hull

    # ---- self-validation: each record's E_f - hull must equal its stored energy_above_hull
    worst = []
    for mid, formula, ef, eah in records:
        d = (ef - hull_ef(Composition(formula))) - eah
        worst.append((abs(d), mid, formula, ef, eah, d))
    worst.sort(reverse=True)
    n_bad = sum(1 for w in worst if w[0] > 0.002)
    print(f"self-validation over {len(records)} records: max |E_hull(label hull) - energy_above_hull(MP)| = {worst[0][0]:.4f} eV/atom; "
          f"records off by more than 0.002: {n_bad}")
    for w in worst[:5]:
        print(f"   {w[1]:<12} {w[2]:<10} E_f {w[3]:+.4f}  MP E_hull {w[4]:.4f}  diff {w[5]:+.4f}")

    # ---- optional validation on the reference benchmark
    if a.truth:
        n = 0; mx = 0.0
        with open(a.truth) as fh:
            for row in csv.DictReader(fh):
                comp = Composition(row["formula"])
                d = (float(row["mp_formation_energy_per_atom"]) - hull_ef(comp)) - float(row["mp_energy_above_hull"])
                n += 1; mx = max(mx, abs(d))
        print(f"reference file {os.path.basename(a.truth)}: {n} rows, max |diff| = {mx:.4f} eV/atom")

    # ---- write the hull column for the input compositions
    n_out = 0
    with open(a.infile) as fi, open(a.out, "w") as fo:
        for line in fi:
            p = [x.strip() for x in line.replace(",", " ").split()]
            if len(p) < 2:
                fo.write(line)
                continue
            mid, ef = p[0], float(p[1])
            comp = Composition(mid.split("_", 1)[0])
            delta = ef - hull_ef(comp)
            fo.write(f"{mid}, {ef:.6f}, {delta:.6f}\n")
            n_out += 1
    print(f"wrote {n_out} rows to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
