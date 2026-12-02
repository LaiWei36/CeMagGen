"""dft_ingest_shortlist.py -- ingest the collaborator's return for the shortlist package (make_dft_package_shortlist.py,
dft_shortlist_2026-10-22.zip: 374 MACE-relaxed representatives, positions-only DFT at the MACE cells).

Expected return, per structure N: POSCAR_N (the relaxed positions, the first line kept: "<rep_file> mace_relaxed N=<N>"),
FORMATION_ENERGY_N (one number, eV/atom, the collaborator's elemental references) and MAGMOM_N (one number, the total
magnetization of the cell in Bohr magnetons). Identification by the comment line's first token against the package
manifest's rep_file, else by the N of the file name. Per N the table records the DFT formation energy, dE on the label
hull (the hull energy at the composition is the manifest's mace_Ef minus mace_dE, which the package computed on the same
label hull), the magnetization per cell, per formula unit (Z from the manifest) and per atom, whether the structure
type of the SENT structure survived, the volume change (positions-only expected 0) and the site displacements between
the sent and the returned positions.

Untrusted input: run with -I -B from outside the extracted folder, paths as arguments; nothing is written into it.

Usage (ChemGNN env): python -I -B dft_ingest_shortlist.py --extracted <dir> --package <dft_shortlist_2026-10-22 dir>
    --out <dir> --date <date>
"""
import argparse
import io
import os
import os.path as osp
import re
import sys
import warnings

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.io.vasp import Poscar

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
RE_POS = re.compile(r"^POSCAR_(\d+)$")
RE_EF = re.compile(r"^FORMATION_ENERGY_(\d+)$")
RE_MAG = re.compile(r"^MAGMOM_(\d+)$")
RE_FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--extracted", required=True)
ap.add_argument("--package", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--date", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
fh = io.open(osp.join(a.out, f"dft_ingest_shortlist_{a.date}.log"), "w", encoding="utf-8", newline="\n")


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s)
    fh.write(s + "\n")


def numbers(path):
    txt = io.open(path, encoding="utf-8", errors="replace").read()
    return [float(v) for v in RE_FLOAT.findall(txt)]


man = pd.read_csv(osp.join(a.package, "manifest_shortlist.csv"))
by_N = man.set_index("N")
by_rep = man.set_index("rep_file")
sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True, comparator=ElementComparator())

pos, efs, mags, other = {}, {}, {}, []
for root, _d, files in os.walk(a.extracted):
    for f in files:
        m1, m2, m3 = RE_POS.match(f), RE_EF.match(f), RE_MAG.match(f)
        if m1:
            pos[int(m1.group(1))] = osp.join(root, f)
        elif m2:
            efs[int(m2.group(1))] = osp.join(root, f)
        elif m3:
            mags[int(m3.group(1))] = osp.join(root, f)
        else:
            other.append(osp.relpath(osp.join(root, f), a.extracted))
allN = sorted(set(pos) | set(efs) | set(mags))
log(f"dft_ingest_shortlist.py {a.date}: POSCAR files {len(pos)}, FORMATION_ENERGY files {len(efs)}, MAGMOM files {len(mags)}, "
    f"distinct N {len(allN)}, other files {len(other)}")
log(f"package manifest: {len(man)} rows, N {man.N.min()}-{man.N.max()}; in_shortlist {int(man.in_shortlist.sum())}, controls {int(man.control.sum())}")
rows = []
n_comment = n_byN = n_mismatch = n_order = 0
for N in allN:
    r = dict(N=N)
    row = None
    if N in pos:
        try:
            p = Poscar.from_file(pos[N], check_for_potcar=False, read_velocities=False)
            s, comment = p.structure, (p.comment or "").strip()
            r.update(dft_comment=comment, dft_cellcomp=s.composition.formula.replace(" ", ""), dft_n_atoms=len(s),
                     dft_vol_per_atom=s.volume / len(s))
            tok = comment.split()[0] if comment.split() else ""
            if tok in by_rep.index:
                row, r["id_route"] = by_rep.loc[tok], "comment"
                n_comment += 1
            elif N in by_N.index:
                row, r["id_route"] = by_N.loc[N], "file_number"
                n_byN += 1
            else:
                r["id_route"] = "unknown"
            if row is not None:
                if r["id_route"] == "comment" and int(row.N) != N:
                    n_order += 1
                    r["N_mismatch"] = int(row.N)
                sent = Poscar.from_file(osp.join(a.package, row.poscar_file), check_for_potcar=False, read_velocities=False).structure
                r["sent_cellcomp"] = sent.composition.formula.replace(" ", "")
                if r["sent_cellcomp"] != r["dft_cellcomp"]:
                    n_mismatch += 1
                    r["composition_mismatch"] = True
                r["type_kept_vs_sent"] = bool(sm.fit(sent, s))
                r["vol_change_vs_sent_pct"] = 100.0 * (s.volume / sent.volume - 1.0)
                if len(sent) == len(s) and [sp.symbol for sp in sent.species] == [sp.symbol for sp in s.species]:
                    d = np.array([sent[i].distance(s[i]) for i in range(len(s))])  # minimum-image distance, A
                    r.update(disp_median_A=float(np.median(d)), disp_max_A=float(d.max()), disp_rms_A=float(np.sqrt((d ** 2).mean())))
                else:
                    r["site_order_differs"] = True
        except Exception as e:  # noqa: BLE001
            r["parse_error"] = f"{type(e).__name__}: {e}"
            log(f"  POSCAR_{N}: PARSE ERROR {r['parse_error']}")
    if row is None and N in by_N.index:
        row, r["id_route"] = by_N.loc[N], r.get("id_route", "file_number")
    if row is not None:
        for c in ("rank", "in_shortlist", "control", "rep_file", "material_id", "formula", "family", "cell_atoms", "Z", "group_id",
                  "n_members", "cells", "support", "value_eV_per_atom", "mace_Ef_eV_per_atom", "mace_dE_eV_per_atom", "mace_converged",
                  "sg_relaxed", "volume_relaxed_A3_per_atom", "sdchemgnn_moment_muB_per_fu", "sdchemgnn_moment_muB_per_atom",
                  "magsieve_score_muB_per_atom", "magsieve_routed_class", "magsieve_demoted"):
            r[c] = row.name if c == "rep_file" and r.get("id_route") == "comment" else row[c]
        r["hull_Ef_labelhull"] = row.mace_Ef_eV_per_atom - row.mace_dE_eV_per_atom
    if N in efs:
        vals = numbers(efs[N])
        r["dft_Ef"] = vals[0] if vals else None
        r["ef_n_numbers"] = len(vals)
    if N in mags:
        vals = numbers(mags[N])
        r["mag_returned_muB"] = vals[0] if vals else None
        r["mag_n_numbers"] = len(vals)
    if r.get("dft_Ef") is not None and "hull_Ef_labelhull" in r:
        r["dft_dE_labelhull"] = r["dft_Ef"] - r["hull_Ef_labelhull"]
        r["dft_minus_mace_Ef"] = r["dft_Ef"] - r["mace_Ef_eV_per_atom"]
    if r.get("mag_returned_muB") is not None and "Z" in r:
        # The returned number is read as the magnetization PER FORMULA UNIT (the results template's
        # mag_per_formula_unit_muB): across the cells of one composition it agrees to a few percent under this
        # reading and scatters with the cell size under a per-cell reading (reading_test_2026-10-26.log). Its sign is
        # a global convention and is dropped. Per atom = per f.u. / (atoms per f.u.); per cell = per f.u. x Z.
        x = abs(r["mag_returned_muB"])
        r["dft_mag_muB_per_fu"] = x
        r["dft_mag_muB_per_atom"] = x * float(r["Z"]) / float(r["cell_atoms"])
        r["dft_mag_muB_per_cell"] = x * float(r["Z"])
    rows.append(r)
df = pd.DataFrame(rows).sort_values("N")
log(f"identified by the comment line {n_comment}, by the file number {n_byN}, comment N differing from the file N {n_order}; "
    f"composition mismatches {n_mismatch}; energies read {int(df.dft_Ef.notna().sum())}; energy files with other than one number "
    f"{int((df.ef_n_numbers != 1).sum())}; magnetizations read {int(df.mag_returned_muB.notna().sum())}; magnetization files with "
    f"other than one number {int((df.mag_n_numbers != 1).sum())}; negative returned values {int((df.mag_returned_muB < 0).sum())}")
log("the returned magnetization is read as muB per formula unit (see the docstring and reading_test_2026-10-26.log)")
e = df.dft_Ef.dropna()
log(f"DFT E_f: n {len(e)}, median {e.median():+.4f}, min {e.min():+.4f}, max {e.max():+.4f} eV/atom" + ("  WARNING: per-cell magnitudes?" if e.abs().median() > 3 else ""))
d = df.dft_dE_labelhull.dropna()
log(f"dE on the label hull: n {len(d)}, median {d.median():+.4f}, p10 {d.quantile(.1):+.4f}, p90 {d.quantile(.9):+.4f}; below the hull {int((d < 0).sum())}, "
    f"within 0.042: {int((d <= 0.042).sum())}, within 0.10: {int((d <= 0.10).sum())}")
x = df.dft_minus_mace_Ef.dropna()
log(f"DFT minus MACE E_f at the same cells: n {len(x)}, median {x.median():+.4f}, MAE {x.abs().mean():.4f}, p10 {x.quantile(.1):+.4f}, p90 {x.quantile(.9):+.4f}")
m = df.dft_mag_muB_per_atom.dropna()
log(f"DFT magnetization per atom (per-f.u. reading): n {len(m)}, median {m.median():.3f}, p10 {m.quantile(.1):.3f}, p90 {m.quantile(.9):.3f}, min {m.min():.3f}, max {m.max():.3f} muB/atom")
log(f"type kept against the sent structure: {int(df.type_kept_vs_sent.sum())} of {int(df.type_kept_vs_sent.notna().sum())}; "
    f"volume change vs sent: median {df.vol_change_vs_sent_pct.median():+.3f} %, max |{df.vol_change_vs_sent_pct.abs().max():.3f}| %; "
    f"site displacement: median of medians {df.disp_median_A.median():.3f} A, median of maxima {df.disp_max_A.median():.3f} A, largest {df.disp_max_A.max():.3f} A")
out_csv = osp.join(a.out, f"dft_shortlist_results_{a.date}.csv")
df.to_csv(out_csv, index=False, lineterminator="\n")
log(f"wrote {out_csv} ({len(df)} rows)")
fh.close()
