"""make_dft_package_fullopt_2026-10-30.py -- the DFT hand-off package of the FINAL round: the full optimization (cell and
positions) of the final candidates, kept to a small number of structures (2026-10-30).

The set, 16 structures in three priority tiers, in the order to compute (TRIMMED on the morning of 2026-10-30 to
13 + 2 + CeFe2; the first run of this script held 24 structures,
the nine controls of the 374-structure package as priority 3, its log kept as make_dft_package_fullopt_2026-10-30_v24.log):
  priority 1  the 13 novel top-tier compositions that DFT places within two bars of the MP hull (Table 6 of the manuscript),
              by the representative of their largest group, in Table 6's order (the DFT value at the fixed cell);
  priority 2  the two BaCd11-type off-family candidates of the shortlist (CeFe9Co2 N 4, CeFe2Co9 N 147), named in the
              Conclusions as candidates for the full optimization;
  priority 3  the yardstick CeFe2 (N 371) as the one control, so that the fully relaxed moments can again be read against
              CeFe2 computed in the same run; the other eight controls of the 374-structure package are left out.
The starting geometry of every structure is the collaborator's own positions-only result of the second return (the
DFT-relaxed positions at the MACE-MPA-0 cell, `POSCAR_<N>` of the return of 2026-10-29), read back, checked against the
comparison table (the first line, the cell composition, the atom count, the space group at 0.1 A) and rewritten without the
velocity block with the first line "<rep_file> fullopt_start N=<N>", N the number of the 374-structure package, which the
collaborator knows.

Contents of <out>/ (zipped as <out>.zip; no README, the request goes to the collaborator in the message):
    manifest_fullopt.csv              one row per structure in the order to compute: order, priority, role, N, the
                                      provenance, the composition, the structure type, the cell, the support, the
                                      potential's dE, the positions-only DFT values (E_f, dE on the MP hull, the
                                      magnetization per f.u. and per atom), the screen's moment, the MP entry of a control
                                      with its E_f and magnetization, the file
    start_dft_posonly/POSCAR_<N>      the starting structure
    dft_results_template_fullopt.csv  the columns to fill per structure
Usage (the ChemGNN env, from this folder):
  python -I -B make_dft_package_fullopt_2026-10-30.py --compare <compare_shortlist_dft_2026-10-29.csv>
         --returned <extracted folder of the second return> --date 2026-10-30 [--out <dir>]
"""
import argparse
import csv
import hashlib
import io
import os
import os.path as osp
import zipfile

from pymatgen.io.vasp import Poscar
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

HERE = osp.dirname(osp.abspath(__file__))

# the set, in the order to compute
PRIORITY_1 = [212, 182, 199, 175, 143, 235, 156, 345, 148, 82, 258, 109, 13]   # Table 6, the DFT value at the fixed cell
PRIORITY_2 = [4, 147]                                                           # the BaCd11-type candidates
PRIORITY_3 = [371]                                                              # the yardstick CeFe2, the one control (trimmed from nine)
ROLE = {1: "candidate (Table 6)", 2: "candidate (BaCd11 type, off-family)", 3: "control (held-out phase, the yardstick CeFe2)"}
STRUCTURE_TYPE = {13: "ThMn12", 82: "ThMn12", 109: "Th2Zn17", 143: "NaZn13", 148: "Th2Ni17", 156: "Ce2Ni7", 175: "ThMn12",
                  182: "Th2Zn17", 199: "Th2Zn17", 212: "Th2Zn17", 235: "PuNi3", 258: "PuNi3", 345: "Th2Ni17",
                  4: "BaCd11", 147: "BaCd11",
                  92: "Th2Ni17 (hexagonal Ce2Fe17)", 96: "Th2Zn17 (rhombohedral Ce2Fe17)", 253: "Th2Zn17 (rhombohedral Ce2Co17)",
                  260: "Th2Ni17 (hexagonal Ce2Co17)", 332: "CaCu5", 371: "MgCu2 (Laves)", 372: "Ce2Ni7 (hexagonal Ce2Co7)",
                  373: "PuNi3", 374: "MgCu2 (Laves)"}
# the MP entries of the controls (E_f in eV/atom, DFT magnetization in muB per formula unit)
MP_CONTROL = {92: ("mp-1195962", 0.016, 41.7, ""), 96: ("mp-654", 0.016, 36.6, ""), 253: ("mp-1105572", -0.062, 23.0, ""),
              260: ("mp-2216", 0.092, 0.56, "low-moment MP solution"), 332: ("mp-764", -0.088, 6.54, ""),
              371: ("mp-204", -0.080, 3.06, ""), 372: ("mp-1196386", -0.108, 0.00, "nonmagnetic MP solution"),
              373: ("mp-570872", -0.148, 2.84, ""), 374: ("mp-1112", -0.234, 0.00, "")}
TEMPLATE_COLS = ["N", "rep_file", "converged", "n_ionic_steps", "a_A", "b_A", "c_A", "alpha_deg", "beta_deg", "gamma_deg",
                 "volume_start_A3_per_atom", "volume_relaxed_A3_per_atom", "E_total_relaxed_eV_per_cell", "Ef_relaxed_eV_per_atom",
                 "mag_total_muB_per_cell", "mag_per_formula_unit_muB", "mag_per_atom_muB", "sum_site_magmoms_muB",
                 "spacegroup_relaxed", "notes"]
MANIFEST_COLS = ["order", "priority", "role", "N", "rep_file", "material_id", "formula", "family", "structure_type", "cell_atoms", "Z",
                 "sg_start", "support", "mace_dE_eV_per_atom", "dft_posonly_Ef_eV_per_atom", "dft_posonly_dE_eV_per_atom",
                 "sdchemgnn_moment_muB_per_atom", "dft_posonly_mag_muB_per_fu", "dft_posonly_mag_muB_per_atom",
                 "mp_entry", "mp_Ef_eV_per_atom", "mp_mag_muB_per_fu", "mp_note", "poscar_file"]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", required=True)
    ap.add_argument("--returned", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or osp.join(HERE, "batch2_score", f"dft_fullopt_{a.date}")
    if osp.exists(out) or osp.exists(out + ".zip"):
        raise SystemExit(f"STOP: {out} or its zip exists")
    rows_by_n = {int(r["N"]): r for r in csv.DictReader(io.open(a.compare, encoding="utf-8"))}
    plan = [(1, n) for n in PRIORITY_1] + [(2, n) for n in PRIORITY_2] + [(3, n) for n in PRIORITY_3]
    if len({n for _, n in plan}) != len(plan):
        raise SystemExit("STOP: a structure is listed twice")
    os.makedirs(osp.join(out, "start_dft_posonly"))
    rows, problems, atoms_by_priority = [], [], {1: 0, 2: 0, 3: 0}
    for order, (pri, n) in enumerate(plan, 1):
        r = rows_by_n[n]
        rep_file = r["rep_file"]
        src = osp.join(a.returned, f"POSCAR_{n}")
        p = Poscar.from_file(src, check_for_potcar=False, read_velocities=True)
        s = p.structure
        if p.comment.strip() != f"{rep_file} mace_relaxed N={n}":
            problems.append(f"N {n}: first line {p.comment.strip()!r}")
        if s.composition.formula.replace(" ", "") != r["dft_cellcomp"]:
            problems.append(f"N {n}: composition {s.composition.formula} against {r['dft_cellcomp']}")
        if len(s) != int(r["dft_n_atoms"]) or len(s) != int(r["cell_atoms"]):
            problems.append(f"N {n}: {len(s)} atoms against {r['dft_n_atoms']} and {r['cell_atoms']}")
        sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_symbol()
        if sg != r["sg_relaxed"]:
            problems.append(f"N {n}: space group {sg} against {r['sg_relaxed']}")
        if r["type_kept_vs_sent"] != "True":
            problems.append(f"N {n}: the type was not kept in the positions-only run")
        if (pri == 3) != (r["control"] == "True"):
            problems.append(f"N {n}: control flag {r['control']} against priority {pri}")
        ef = float(io.open(osp.join(a.returned, f"FORMATION_ENERGY_{n}"), encoding="utf-8").read().strip())
        mag_fu = float(io.open(osp.join(a.returned, f"MAGMOM_{n}"), encoding="utf-8").read().strip())
        if abs(ef - float(r["dft_Ef"])) > 1e-6 or abs(mag_fu - float(r["dft_mag_muB_per_fu"])) > 1e-4:
            problems.append(f"N {n}: the returned E_f or magnetization differs from the comparison table")
        fname = f"start_dft_posonly/POSCAR_{n}"
        Poscar(s, comment=f"{rep_file} fullopt_start N={n}").write_file(osp.join(out, fname))
        back = Poscar.from_file(osp.join(out, fname), check_for_potcar=False).structure
        if len(back) != len(s) or abs(back.volume - s.volume) > 1e-6:
            problems.append(f"N {n}: the written POSCAR does not read back")
        mp = MP_CONTROL.get(n, ("", "", "", ""))
        atoms_by_priority[pri] += len(s)
        rows.append({"order": order, "priority": pri, "role": ROLE[pri], "N": n, "rep_file": rep_file, "material_id": r["material_id"],
                     "formula": r["formula"], "family": r["family"], "structure_type": STRUCTURE_TYPE[n], "cell_atoms": len(s), "Z": int(r["Z"]),
                     "sg_start": sg, "support": int(r["support"]), "mace_dE_eV_per_atom": round(float(r["mace_dE_eV_per_atom"]), 4),
                     "dft_posonly_Ef_eV_per_atom": round(ef, 4), "dft_posonly_dE_eV_per_atom": round(float(r["dft_dE_labelhull"]), 4),
                     "sdchemgnn_moment_muB_per_atom": round(float(r["sdchemgnn_moment_muB_per_atom"]), 3),
                     "dft_posonly_mag_muB_per_fu": round(mag_fu, 3), "dft_posonly_mag_muB_per_atom": round(mag_fu * int(r["Z"]) / len(s), 3),
                     "mp_entry": mp[0], "mp_Ef_eV_per_atom": mp[1], "mp_mag_muB_per_fu": mp[2], "mp_note": mp[3], "poscar_file": fname})
    if problems:
        raise SystemExit("STOP, nothing zipped:\n  " + "\n  ".join(problems))
    with io.open(osp.join(out, "manifest_fullopt.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with io.open(osp.join(out, "dft_results_template_fullopt.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(TEMPLATE_COLS)
        for r in rows:
            w.writerow([r["N"], r["rep_file"]] + [""] * (len(TEMPLATE_COLS) - 2))
    zpath = out + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out):
            for f in sorted(files):
                p = osp.join(root, f)
                z.write(p, osp.relpath(p, osp.dirname(out)))
    n1, n2, n3 = len(PRIORITY_1), len(PRIORITY_2), len(PRIORITY_3)
    print(f"package: {len(rows)} structures, {n1} candidates of Table 6 ({atoms_by_priority[1]} atoms), {n2} BaCd11-type candidates "
          f"({atoms_by_priority[2]} atoms), {n3} controls ({atoms_by_priority[3]} atoms); total {sum(atoms_by_priority.values()):,} atoms; "
          f"cumulative atoms {atoms_by_priority[1]} after priority 1, {atoms_by_priority[1] + atoms_by_priority[2]} after priority 2")
    for r in rows:
        print(f"  {r['order']:2d} p{r['priority']} N {r['N']:3d} {r['formula']:12s} {r['structure_type']:34s} {r['cell_atoms']:3d} atoms {r['sg_start']:9s} "
              f"support {r['support']:3d} dE(MACE) {r['mace_dE_eV_per_atom']:+.3f} dE(DFT, fixed cell) {r['dft_posonly_dE_eV_per_atom']:+.3f} "
              f"mag {r['dft_posonly_mag_muB_per_fu']:6.2f} muB/f.u. {r['dft_posonly_mag_muB_per_atom']:.3f} muB/atom")
    print(f"folder {out}\nzip {zpath} ({osp.getsize(zpath):,} bytes, md5 {md5(zpath)})")


if __name__ == "__main__":
    main()
