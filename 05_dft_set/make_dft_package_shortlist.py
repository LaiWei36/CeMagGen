"""make_dft_package_shortlist.py -- the DFT hand-off package of the magnetism shortlist of the relaxed batch (decisions
of 2026-10-22: MACE-relaxed representatives, MagSieve variant B, the CeFe2 yardstick; the DFT set is the shortlist in
rank order up to the collaborator's budget, the seven held-out phases as controls).

Contents of <out>/ (zipped as <out>.zip; no README, the request goes to the collaborator in the message):
    manifest_shortlist.csv      one row per structure in the order to compute: N (the collaborator's numbering = the
                                shortlist rank order, the controls outside the shortlist last), the provenance, the
                                composition, the cell, the group, the support and value, the potential's dE, the
                                screen's moment, the control flag, the file
    relaxed_mace/POSCAR_<N>     the MACE-relaxed representative, comment line "<rep_file> mace_relaxed N=<N>"
    dft_results_template.csv    the columns to fill per structure (as in the relaxed-120 package)
Usage (hull_env, from this folder):
  python -I -B make_dft_package_shortlist.py --shortlist <shortlist csv> --poscars <regroup/poscars dir>
         --structures <umlip_relax_structures.csv.gz> --date 2026-10-22 [--out <dir>]
"""
import argparse
import csv
import io
import os
import os.path as osp
import zipfile

import pandas as pd
from pymatgen.io.vasp import Poscar

HERE = osp.dirname(osp.abspath(__file__))
TEMPLATE_COLS = ["N", "rep_file", "converged", "n_ionic_steps", "E_total_relaxed_eV_per_cell", "Ef_relaxed_eV_per_atom",
                 "Ehull_relaxed_eV_per_atom", "volume_sent_A3_per_atom", "volume_relaxed_A3_per_atom", "mag_total_muB_per_cell",
                 "mag_per_formula_unit_muB", "mag_per_atom_muB", "sum_site_magmoms_muB", "spacegroup_relaxed", "notes"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shortlist", required=True)
    ap.add_argument("--poscars", required=True)
    ap.add_argument("--structures", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or osp.join(HERE, "batch2_score", f"dft_shortlist_{a.date}")
    os.makedirs(osp.join(out, "relaxed_mace"), exist_ok=True)
    sl = pd.read_csv(a.shortlist).sort_values("rank").reset_index(drop=True)
    st = pd.read_csv(a.structures).set_index("material_id")
    grp = pd.read_csv(osp.join(osp.dirname(a.poscars.rstrip("/\\")), "groups.csv")).set_index("rep_material_id")
    rows = []
    for i, t in sl.iterrows():
        n = i + 1
        rep_file = grp.loc[t.material_id, "rep_file"]
        src = osp.join(a.poscars, rep_file + ".vasp")
        s = Poscar.from_file(src).structure
        fname = f"relaxed_mace/POSCAR_{n}"
        Poscar(s, comment=f"{rep_file} mace_relaxed N={n}").write_file(osp.join(out, fname))
        r = st.loc[t.material_id]
        rows.append({"N": n, "rank": int(t["rank"]), "in_shortlist": bool(t.in_shortlist), "control": bool(t.control), "rep_file": rep_file,
                     "material_id": t.material_id, "formula": t.formula, "family": t.family, "cell_atoms": len(s), "Z": int(round(len(s) / t.atoms_per_fu)),
                     "group_id": int(t.group_id), "n_members": int(t.n_members), "cells": t.cells, "support": int(t.support), "value_eV_per_atom": round(float(t.value), 6),
                     "mace_Ef_eV_per_atom": round(float(r.mace_Ef), 6), "mace_dE_eV_per_atom": round(float(r.mace_dE), 6), "mace_converged": bool(r.converged),
                     "sg_relaxed": t.rep_space_group, "volume_relaxed_A3_per_atom": round(float(s.volume / len(s)), 6),
                     "sdchemgnn_moment_muB_per_fu": round(float(t.undec_fu), 4), "sdchemgnn_moment_muB_per_atom": round(float(t.undec_atom), 4),
                     "magsieve_score_muB_per_atom": round(float(t.rank_atom), 4), "magsieve_routed_class": t.routed_cls, "magsieve_demoted": bool(t.acted),
                     "poscar_file": fname})
    man = pd.DataFrame(rows)
    man.to_csv(osp.join(out, "manifest_shortlist.csv"), index=False, lineterminator="\n")
    with io.open(osp.join(out, "dft_results_template.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh); w.writerow(TEMPLATE_COLS)
        for r in rows:
            w.writerow([r["N"], r["rep_file"]] + [""] * (len(TEMPLATE_COLS) - 2))
    zpath = out + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out):
            for f in sorted(files):
                p = osp.join(root, f)
                z.write(p, osp.relpath(p, osp.dirname(out)))
    print(f"package: {len(rows)} structures ({int(man.in_shortlist.sum())} in the shortlist, {int(man.control.sum())} controls, "
          f"{int((man.control & ~man.in_shortlist).sum())} controls outside the shortlist); atoms per cell median {int(man.cell_atoms.median())}, "
          f"max {int(man.cell_atoms.max())}; total atoms {int(man.cell_atoms.sum()):,}")
    print(f"folder {out}\nzip {zpath}")


if __name__ == "__main__":
    main()
