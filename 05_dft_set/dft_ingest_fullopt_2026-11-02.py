"""dft_ingest_fullopt_2026-11-02.py -- ingest the collaborator's return for the final-round package (make_dft_package_fullopt_2026-10-30.py,
dft_fullopt_2026-10-30.zip: 16 structures, the full optimization of cell and positions started from the positions-only results).

Expected return, per structure N: POSCAR_N (the fully relaxed cell and positions), FORMATION_ENERGY_N (one number, eV/atom, the
collaborator's elemental references, the scale of the two positions-only rounds) and MAGMOM_N (one number, read as the magnetization
per formula unit, the reading settled on the second return of the 374, reading_test_2026-10-26.log; the reading is tested again here
against the positions-only values of the manifest). Per N the table records the lattice before and after (a, b, c, the angles, the
volume per atom and its change), the space group of the relaxed structure at 0.1 and 0.01 A, whether the structure type of the sent
structure survived (the StructureMatcher of the earlier ingests), the internal displacement (the sent fractional coordinates placed in
the relaxed cell against the relaxed positions, minimum image), the DFT formation energy after the full relaxation, its gain over the
positions-only value, dE on the MP hull (the hull energy at the composition is the manifest's positions-only Ef minus its dE, the
same hull as Table 6), the magnetization per formula unit, per atom and per cell, and the flags of the paper (within the window
0.10, within two bars 0.042, below the hull, at or above the yardstick CeFe2 computed in the same run).

Untrusted input: run with -I -B from outside the extracted folder, paths as arguments; nothing is written into it.

Usage (ChemGNN env): python -I -B dft_ingest_fullopt_2026-11-02.py --extracted <dir> --package <dft_fullopt_2026-10-30 dir>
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
from pymatgen.core import Structure
from pymatgen.io.vasp import Poscar
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
RE_FLOAT = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
RE_POS = re.compile(r"^POSCAR_(\d+)$")
RE_EF = re.compile(r"^FORMATION_ENERGY_(\d+)$")
RE_MAG = re.compile(r"^MAGMOM_(\d+)$")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--extracted", required=True)
ap.add_argument("--package", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--date", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
fh = io.open(osp.join(a.out, f"dft_ingest_fullopt_{a.date}.log"), "w", encoding="utf-8", newline="\n")


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s)
    fh.write(s + "\n")


def numbers(path):
    txt = io.open(path, encoding="utf-8", errors="replace").read()
    return [float(v) for v in RE_FLOAT.findall(txt)]


def spacegroup(s, symprec):
    try:
        return SpacegroupAnalyzer(s, symprec=symprec).get_space_group_symbol()
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}"


man = pd.read_csv(osp.join(a.package, "manifest_fullopt.csv"))
by_N = man.set_index("N")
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
log(f"dft_ingest_fullopt.py {a.date}: POSCAR files {len(pos)}, FORMATION_ENERGY files {len(efs)}, MAGMOM files {len(mags)}, other files {len(other)} {other[:5]}")
missing = sorted(set(by_N.index) - set(allN))
extra = sorted(set(allN) - set(by_N.index))
log(f"manifest structures {len(by_N)}; returned {len(allN)}; missing {missing}; not in the manifest {extra}")

rows = []
for N in allN:
    r = {"N": N}
    row = by_N.loc[N] if N in by_N.index else None
    if row is not None:
        for c in ("order", "priority", "role", "rep_file", "formula", "family", "structure_type", "cell_atoms", "Z", "sg_start", "support",
                  "mace_dE_eV_per_atom", "dft_posonly_Ef_eV_per_atom", "dft_posonly_dE_eV_per_atom", "sdchemgnn_moment_muB_per_atom",
                  "dft_posonly_mag_muB_per_fu", "dft_posonly_mag_muB_per_atom", "mp_entry", "mp_Ef_eV_per_atom", "mp_mag_muB_per_fu"):
            r[c] = row[c]
        r["hull_Ef"] = row.dft_posonly_Ef_eV_per_atom - row.dft_posonly_dE_eV_per_atom
    if N in pos:
        try:
            txt = io.open(pos[N], encoding="utf-8", errors="replace").read()
            r["comment_line"] = txt.splitlines()[0].strip()
            s = Poscar.from_file(pos[N], check_for_potcar=False, read_velocities=False).structure
            r["dft_n_atoms"] = len(s)
            r["dft_cellcomp"] = s.composition.formula.replace(" ", "")
            r["a_A"], r["b_A"], r["c_A"] = s.lattice.abc
            r["alpha_deg"], r["beta_deg"], r["gamma_deg"] = s.lattice.angles
            r["vol_relaxed_A3_per_atom"] = s.volume / len(s)
            r["sg_relaxed_0.1"] = spacegroup(s, 0.1)
            r["sg_relaxed_0.01"] = spacegroup(s, 0.01)
            if row is not None:
                sent = Poscar.from_file(osp.join(a.package, row.poscar_file), check_for_potcar=False, read_velocities=False).structure
                r["sent_cellcomp"] = sent.composition.formula.replace(" ", "")
                r["composition_mismatch"] = r["sent_cellcomp"] != r["dft_cellcomp"]
                r["a_start_A"], r["b_start_A"], r["c_start_A"] = sent.lattice.abc
                r["alpha_start_deg"], r["beta_start_deg"], r["gamma_start_deg"] = sent.lattice.angles
                r["vol_start_A3_per_atom"] = sent.volume / len(sent)
                r["vol_change_pct"] = 100.0 * (s.volume / sent.volume - 1.0)
                r["a_change_pct"] = 100.0 * (s.lattice.a / sent.lattice.a - 1.0)
                r["b_change_pct"] = 100.0 * (s.lattice.b / sent.lattice.b - 1.0)
                r["c_change_pct"] = 100.0 * (s.lattice.c / sent.lattice.c - 1.0)
                r["type_kept_vs_sent"] = bool(sm.fit(sent, s))
                if len(sent) == len(s) and [sp.symbol for sp in sent.species] == [sp.symbol for sp in s.species]:
                    t_in_s = Structure(s.lattice, sent.species, sent.frac_coords)
                    d = np.array([t_in_s[i].distance(s[i]) for i in range(len(s))])
                    r.update(disp_median_A=float(np.median(d)), disp_max_A=float(d.max()), disp_rms_A=float(np.sqrt((d ** 2).mean())))
                else:
                    r["site_order_differs"] = True
        except Exception as e:  # noqa: BLE001
            r["parse_error"] = f"{type(e).__name__}: {e}"
            log(f"  POSCAR_{N}: PARSE ERROR {r['parse_error']}")
    if N in efs:
        vals = numbers(efs[N])
        r["dft_full_Ef"] = vals[0] if vals else None
        r["ef_n_numbers"] = len(vals)
    if N in mags:
        vals = numbers(mags[N])
        r["mag_returned"] = vals[0] if vals else None
        r["mag_n_numbers"] = len(vals)
    if r.get("dft_full_Ef") is not None and "hull_Ef" in r:
        r["dft_full_dE"] = r["dft_full_Ef"] - r["hull_Ef"]
        r["full_minus_posonly_Ef"] = r["dft_full_Ef"] - r["dft_posonly_Ef_eV_per_atom"]
        r["full_dE_minus_posonly_dE"] = r["dft_full_dE"] - r["dft_posonly_dE_eV_per_atom"]
    if r.get("mag_returned") is not None and "Z" in r:
        x = abs(r["mag_returned"])
        r["dft_full_mag_muB_per_fu"] = x
        r["dft_full_mag_muB_per_atom"] = x * float(r["Z"]) / float(r["cell_atoms"])
        r["dft_full_mag_muB_per_cell"] = x * float(r["Z"])
        if r.get("dft_posonly_mag_muB_per_fu"):
            r["mag_ratio_to_posonly_perfu"] = x / float(r["dft_posonly_mag_muB_per_fu"])
            r["mag_ratio_to_posonly_percell"] = x / (float(r["dft_posonly_mag_muB_per_fu"]) * float(r["Z"]))
    rows.append(r)

df = pd.DataFrame(rows).sort_values("order" if "order" in pd.DataFrame(rows) else "N")
log("the returned magnetization is read as muB per formula unit (the reading of the second return); the reading test against the "
    "positions-only values: ratio per f.u. median {:.3f} (p10 {:.3f}, p90 {:.3f}), ratio per cell median {:.3f}".format(
        df.mag_ratio_to_posonly_perfu.median(), df.mag_ratio_to_posonly_perfu.quantile(.1), df.mag_ratio_to_posonly_perfu.quantile(.9),
        df.mag_ratio_to_posonly_percell.median()))
y = df.loc[df.N == 371]
yard = float(y.dft_full_mag_muB_per_atom.iloc[0]) if len(y) and pd.notna(y.dft_full_mag_muB_per_atom.iloc[0]) else None
log(f"yardstick CeFe2 (N 371) fully relaxed: {yard} muB/atom (positions-only 0.886; MP 1.02 per atom, 3.06 per f.u.)")
if yard is not None:
    df["at_or_above_yardstick"] = df.dft_full_mag_muB_per_atom >= yard
df["within_window"] = df.dft_full_dE <= 0.10
df["within_two_bars"] = df.dft_full_dE <= 0.042
df["below_hull"] = df.dft_full_dE < 0
log(f"energies: full-relaxation Ef minus positions-only Ef: median {df.full_minus_posonly_Ef.median():+.4f}, min {df.full_minus_posonly_Ef.min():+.4f}, "
    f"max {df.full_minus_posonly_Ef.max():+.4f} eV/atom; volume change: median {df.vol_change_pct.median():+.2f} %, min {df.vol_change_pct.min():+.2f}, "
    f"max {df.vol_change_pct.max():+.2f} %; type kept {int(df.type_kept_vs_sent.sum())} of {int(df.type_kept_vs_sent.notna().sum())}; "
    f"internal displacement: median of maxima {df.disp_max_A.median():.3f} A, largest {df.disp_max_A.max():.3f} A")
log(f"on the MP hull after the full relaxation: within the window {int(df.within_window.sum())}, within two bars {int(df.within_two_bars.sum())}, "
    f"below the hull {int(df.below_hull.sum())} of {len(df)}; at or above the yardstick {int(df.at_or_above_yardstick.sum()) if yard is not None else 'n/a'}")
cols = ["order", "N", "formula", "structure_type", "cell_atoms", "support", "dft_posonly_dE_eV_per_atom", "dft_full_dE", "full_minus_posonly_Ef",
        "vol_change_pct", "type_kept_vs_sent", "sg_start", "sg_relaxed_0.1", "disp_max_A", "dft_posonly_mag_muB_per_atom", "dft_full_mag_muB_per_atom",
        "dft_full_mag_muB_per_fu"]
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
log(df[cols].round({"dft_posonly_dE_eV_per_atom": 4, "dft_full_dE": 4, "full_minus_posonly_Ef": 4, "vol_change_pct": 2, "disp_max_A": 3,
                    "dft_posonly_mag_muB_per_atom": 3, "dft_full_mag_muB_per_atom": 3, "dft_full_mag_muB_per_fu": 2}).to_string(index=False))
out_csv = osp.join(a.out, f"dft_fullopt_results_{a.date}.csv")
df.to_csv(out_csv, index=False, lineterminator="\n")
log(f"wrote {out_csv} ({len(df)} rows, {len(df.columns)} columns)")
fh.close()
