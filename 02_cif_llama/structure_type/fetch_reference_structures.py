#!/usr/bin/env python3
"""
fetch_reference_structures.py — download known ground-state structures for the pilot
anchors from the Materials Project, to serve as StructureMatcher targets.

For each reduced formula it queries MP, picks the lowest energy-above-hull entry (the
ground state), and writes it as a CIF into <out-dir>/<formula>/<material_id>.cif. Those
folders are the --target-dir inputs for calculate_cif_similarity.py.

If you already have your own reference CIFs (e.g. from ICSD), skip this script and just
drop them into <out-dir>/<formula>/ instead.

Requires: mp-api, pymatgen, and an MP API key (--api-key or the MP_API_KEY env var).

Examples
--------
    python fetch_reference_structures.py --out-dir ./cif_target
    python fetch_reference_structures.py --formulas CeCo5 Ce2Co17 Ce2Fe17 \
        --out-dir ./cif_target --api-key $MP_API_KEY
    # also keep low-lying polymorphs (e.g. the hexagonal 2:17) within 0.05 eV/atom of the hull:
    python fetch_reference_structures.py --also-below-hull 0.05
"""

import os
import sys
import argparse
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser(
        description="Fetch MP ground-state structures for the pilot anchors -> cif_target/<formula>/.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--formulas", nargs="+", default=None,
                    help="Reduced formulas. Default: FORMULAS from pilot_config.py.")
    ap.add_argument("--out-dir", default="./cif_target", help="Root output dir (per-formula subfolders).")
    ap.add_argument("--api-key", default=os.environ.get("MP_API_KEY"),
                    help="Materials Project API key (or set MP_API_KEY).")
    ap.add_argument("--also-below-hull", type=float, default=None,
                    help="Also save every polymorph with energy_above_hull <= this (eV/atom).")
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.api_key:
        sys.exit("No MP API key. Pass --api-key or set MP_API_KEY.")

    if args.formulas:
        formulas = list(args.formulas)
    else:
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from pilot_config import FORMULAS
            formulas = list(FORMULAS)
        except Exception:  # noqa: BLE001
            formulas = ["CeCo5", "Ce2Co17", "Ce2Fe17"]

    try:
        from mp_api.client import MPRester
    except Exception as e:  # noqa: BLE001
        sys.exit(f"mp-api not available: {e}")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    fields = ["material_id", "formula_pretty", "energy_above_hull", "structure", "symmetry"]

    with MPRester(args.api_key) as mpr:
        for formula in formulas:
            try:
                docs = mpr.materials.summary.search(formula=formula, fields=fields)
            except Exception as e:  # noqa: BLE001
                print(f"  {formula}: MP query failed: {e}")
                continue

            if not docs:
                print(f"  {formula}: no MP entries found")
                continue

            docs = sorted(
                docs,
                key=lambda d: (d.energy_above_hull if d.energy_above_hull is not None else 1e9),
            )
            fdir = out_root / formula
            fdir.mkdir(parents=True, exist_ok=True)

            gs = docs[0]
            sg = getattr(getattr(gs, "symmetry", None), "symbol", "?")
            ehull = gs.energy_above_hull if gs.energy_above_hull is not None else float("nan")
            gs.structure.to(filename=str(fdir / f"{gs.material_id}.cif"))
            print(f"  {formula}: ground state {gs.material_id}  SG={sg}  "
                  f"E_hull={ehull:.3f} eV/atom -> {formula}/{gs.material_id}.cif")

            if args.also_below_hull is not None:
                for d in docs[1:]:
                    e = d.energy_above_hull
                    if e is not None and e <= args.also_below_hull:
                        d.structure.to(filename=str(fdir / f"{d.material_id}.cif"))
                        dsg = getattr(getattr(d, "symmetry", None), "symbol", "?")
                        print(f"       + polymorph {d.material_id}  SG={dsg}  E_hull={e:.3f}")

    print("Done.")


if __name__ == "__main__":
    main()
