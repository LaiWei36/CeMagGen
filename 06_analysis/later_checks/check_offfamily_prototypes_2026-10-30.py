"""check_offfamily_prototypes_2026-10-30.py -- the structure-level novelty check of 2026-10-30:
is the arrangement of each off-family structure of the shortlist a known one?

For every off-family structure of the shortlist (family "other" in the comparison table of the second DFT return, 78
structures of 54 compositions) and for the 15 candidate structures (the 13 of Table 6 and the two BaCd11-type ones), the
DFT-relaxed structure of the second return is compared, species-blind (the StructureMatcher with the FrameworkComparator,
primitive cells scaled to one volume, supercells attempted), with three sets of known structures:
  (i)   every Materials Project entry of the Ce-Co, Ce-Fe, Ce-Cu, Ce-Co-Fe, Ce-Co-Cu, Ce-Fe-Cu and Ce-Co-Fe-Cu systems (the
        known phases of the system in their MP structures);
  (ii)  every Materials Project binary whose anonymous formula equals the structure's rare-earth to transition-metal ratio
        (Ce against all transition metals together, as in the species mapping of Methods 2.2.6), fetched by anonymous
        formula, so that a structure of ratio 1:11 is tested against every AB11 compound in the MP, BaCd11-type or other;
  (iii) the 288 prototypes of the AFLOW library of crystallographic prototypes (part 1) bundled with pymatgen, matched
        anonymously by its AflowPrototypeMatcher (the library holds the simple types only, so a miss here means little).
A structure that matches nothing in (i) and (ii) has an arrangement that no MP entry of its ratio shares. The API key is
read from the MP_API_KEY environment variable and never written. Writes offfamily_prototypes_2026-10-30.csv (one row per
structure) and mp_ratio_entries_2026-10-30.csv (the MP entries fetched by ratio) beside this script.

Usage (ChemGNN env): python -I -B check_offfamily_prototypes_2026-10-30.py
"""
import csv
import io
import math
import os
import os.path as osp
import sys
import time
from collections import Counter
from functools import reduce

import pandas as pd
from pymatgen.analysis.prototypes import AflowPrototypeMatcher
from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.stdout.reconfigure(encoding="utf-8")

ROOT = "<path to the project tree>"
HERE = osp.dirname(osp.abspath(__file__))
COMPARE = osp.join(ROOT, r"<top-level folder>\second manuscript draft\verification_records\dft_shortlist_round2_2026-10-29\compare_shortlist_dft_2026-10-29.csv")
TABLE6 = osp.join(ROOT, r"<top-level folder>\second manuscript draft\verification_records\results_rebase_2026-10-26\table8_percomp_2026-10-26.csv")
EXTRACTED = osp.join(ROOT, r"CIF_LLaMA\structure_generation\batch2_score\dft_results_shortlist_round2_2026-10-29\extracted\OPTIMIZED_STRCUTRES_OCT2026_SCOPE2_RELAXED_ALL_374")
CHEMSYS = ["Ce-Co", "Ce-Fe", "Ce-Cu", "Ce-Co-Fe", "Ce-Co-Cu", "Ce-Fe-Cu", "Ce-Co-Fe-Cu"]
EXTRA_N = [4, 147]
FIELDS = ["material_id", "formula_pretty", "structure", "symmetry", "energy_above_hull", "theoretical", "nsites"]
RE = {"Ce"}


def ratio_anon(structure):
    """The anonymous formula of the Ce : transition-metal ratio, the MP's convention (A the smaller count)."""
    comp = structure.composition.get_el_amt_dict()
    n_re = int(round(sum(v for e, v in comp.items() if e in RE)))
    n_tm = int(round(sum(v for e, v in comp.items() if e not in RE)))
    g = math.gcd(n_re, n_tm)
    a, b = sorted((n_re // g, n_tm // g))
    return f"A{a if a > 1 else ''}B{b if b > 1 else ''}", n_re // g, n_tm // g


def sg(structure, symprec=0.1):
    try:
        return SpacegroupAnalyzer(structure, symprec=symprec).get_space_group_symbol()
    except Exception:  # noqa: BLE001
        return "?"


def main():
    t0 = time.time()
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("STOP: MP_API_KEY is not set in the environment")
    from mp_api.client import MPRester

    d = pd.read_csv(COMPARE)
    off = d[(d.family == "other") & d.in_shortlist].sort_values("N")
    t6 = pd.read_csv(TABLE6)
    cand_N = list(t6.N.astype(int)) + EXTRA_N
    cands = d[d.N.isin(cand_N)].sort_values("N")
    print(f"off-family structures of the shortlist: {len(off)} in {off.formula.nunique()} compositions; "
          f"candidate structures: {len(cands)} ({len(t6)} of Table 6 + {len(EXTRA_N)})")
    work = [("off-family", r) for r in off.itertuples()] + [("candidate", r) for r in cands.itertuples()]

    structures = {}
    for _, r in work:
        p = osp.join(EXTRACTED, f"POSCAR_{int(r.N)}")
        structures[int(r.N)] = Structure.from_file(p)
    ratios = {}
    for N, s in structures.items():
        ratios[N] = ratio_anon(s)
    anon_set = sorted({v[0] for v in ratios.values()})
    print("ratios (anonymous formulas) to fetch:", anon_set)

    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True, attempt_supercell=True,
                               comparator=FrameworkComparator())
    aflow = AflowPrototypeMatcher()

    # the references
    with MPRester(key) as mpr:
        sys_docs = mpr.materials.summary.search(chemsys=CHEMSYS, fields=FIELDS)
        print(f"(i) MP entries of the system: {len(sys_docs)}  [{time.time() - t0:.0f} s]")
        ratio_docs = {}
        for anon in anon_set:
            docs = mpr.materials.summary.search(formula=anon, num_elements=2, fields=FIELDS)
            ratio_docs[anon] = docs
            print(f"(ii) MP binaries with anonymous formula {anon}: {len(docs)}  [{time.time() - t0:.0f} s]")
    rows_ref = []
    for anon, docs in ratio_docs.items():
        for doc in docs:
            rows_ref.append({"anonymous": anon, "material_id": str(doc.material_id), "formula_pretty": doc.formula_pretty,
                             "space_group": str(doc.symmetry.symbol) if doc.symmetry else "", "nsites": doc.nsites,
                             "energy_above_hull": doc.energy_above_hull, "theoretical": doc.theoretical})
    with io.open(osp.join(HERE, "mp_ratio_entries_2026-10-30.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_ref[0].keys()))
        w.writeheader()
        w.writerows(rows_ref)

    def label(doc):
        return f"{doc.material_id} {doc.formula_pretty} ({doc.symmetry.symbol if doc.symmetry else '?'}; " \
               f"E_hull {doc.energy_above_hull:.3f}; {'computed only' if doc.theoretical else 'experimental'})"

    rows = []
    for kind, r in work:
        N = int(r.N)
        s = structures[N]
        anon, n_re, n_tm = ratios[N]
        hits_sys = [label(doc) for doc in sys_docs if matcher.fit(doc.structure, s)]
        hits_ratio = [label(doc) for doc in ratio_docs[anon] if matcher.fit(doc.structure, s)]
        try:
            protos = aflow.get_prototypes(s) or []
            hits_aflow = [f"{p['tags'].get('aflow')} {p['tags'].get('mineral', '')} {p['tags'].get('strukturbericht', '')}".strip()
                          for p in protos]
        except Exception as ex:  # noqa: BLE001
            hits_aflow = [f"error {ex}"]
        verdict = "known arrangement" if (hits_sys or hits_ratio) else ("simple prototype" if hits_aflow else "no match")
        row = {"set": kind, "N": N, "formula": r.formula, "family": r.family, "cell_atoms": int(r.cell_atoms),
               "sg_0.1A": sg(s), "n_prim_sites": len(s.get_primitive_structure()), "ratio_Ce_TM": f"{n_re}:{n_tm}",
               "anonymous": anon, "support": int(r.support), "n_members": int(r.n_members),
               "dft_dE_labelhull": round(float(r.dft_dE_labelhull), 4), "dft_mag_muB_per_atom": round(abs(float(r.dft_mag_muB_per_atom)), 3),
               "mp_system_matches": "; ".join(hits_sys), "mp_ratio_matches": "; ".join(hits_ratio),
               "n_ratio_entries": len(ratio_docs[anon]), "aflow_prototypes": "; ".join(hits_aflow), "verdict": verdict}
        rows.append(row)
        print(f"{kind:10} N {N:3d} {r.formula:14} {int(r.cell_atoms):3d} at {row['sg_0.1A']:10} ratio {row['ratio_Ce_TM']:5} "
              f"({anon:5}, {len(ratio_docs[anon]):4d} MP binaries): {verdict}"
              + (f" | system: {hits_sys[0]}" if hits_sys else "")
              + (f" | ratio: {hits_ratio[0]}" + (f" (+{len(hits_ratio) - 1} more)" if len(hits_ratio) > 1 else "") if hits_ratio else "")
              + (f" | aflow: {hits_aflow[0]}" if hits_aflow else "") + f"  [{time.time() - t0:.0f} s]")
    with io.open(osp.join(HERE, "offfamily_prototypes_2026-10-30.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for kind in ("off-family", "candidate"):
        sub = [r for r in rows if r["set"] == kind]
        c = Counter(r["verdict"] for r in sub)
        print(f"\n{kind}: {len(sub)} structures; known arrangement {c.get('known arrangement', 0)}, simple prototype only "
              f"{c.get('simple prototype', 0)}, no match {c.get('no match', 0)}")
        for r in sub:
            if r["verdict"] == "known arrangement":
                src = r["mp_system_matches"] or r["mp_ratio_matches"]
                print(f"  N {r['N']:3d} {r['formula']:14} = {src.split(';')[0]}")
    print(f"\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
