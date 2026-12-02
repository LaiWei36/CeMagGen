#!/usr/bin/env python
"""
cif_read_repair.py — Branch 1: read generated CIFs with a tolerance matched to how the
training data was written, and make every downstream check agree on the same structure.

THE PROBLEM
-----------
CrystaLLM's training CIFs were produced with pymatgen at a symmetry tolerance of 0.1 A and
all floats rounded to 4 decimal places. A generated CIF lists an asymmetric unit plus
`_atom_site_symmetry_multiplicity`, and only an identity `_symmetry_equiv_pos_as_xyz`
loop; the declared space group supplies the operators.

When a site's exact special position falls BETWEEN two points of the 4-decimal grid, no
4-dp value satisfies its symmetry constraint. Images that should coincide end up one grid
step apart -- 0.844 mA in an a = 8.4375 A cell. pymatgen's CifParser merges duplicates at
`site_tolerance = 1e-4` FRACTIONAL, which in that same cell is 0.844 mA: exactly the
separation being tested, so the merge succeeds or fails essentially at random. The cell
then expands to the wrong atom count, and `is_valid_paper.py` reports `bond_length` --
the "bad bond" being a duplicated atom ~0.001 A from its partner.

Measured on Ce2Co16Cu Z=3 (Ce6Co48Cu3, R3m, 57 atoms, n=200):
    default reader : 81/200 expand to 57 atoms, 47 valid, 47 match Th2Zn17
    this reader    : 200/200 expand to 57 atoms, 132 match Th2Zn17
    median atom displacement introduced: 0.4 mA

THE METHOD
----------
Multiplicity-targeted centroid projection. For each listed site:

  1. expand the written coordinate under the declared space group's operators;
  2. cluster images closer than `tol` (Cartesian, minimum image);
  3. compare the cluster count with the site's DECLARED multiplicity;
  4. if they agree, replace each cluster by its CENTROID; if not, FLAG the site.

Averaging is what makes this work. Two images straddling a symmetry element sit
symmetrically about it, so their midpoint lands ON the constraint manifold exactly, while
the free Wyckoff parameters -- identical in both images -- are left untouched. No Wyckoff
table and no list of "nice fractions" is needed, and a free parameter is never snapped to
a rational it does not have.

Step 3 is the point. A plain distance merge asks an unsupervised question ("are these the
same atom?") and fails silently when the tolerance is wrong. Using the declared
multiplicity turns it into a check with an answer already written in the file, and a
mismatch becomes a report rather than a wrong structure. That flag IS the fifth validity
check the four CrystaLLM checks lack: none of them expands the sites and compares the
result with `_chemical_formula_sum`.

Limit, stated honestly: if the model wrote both the coordinates and the multiplicity
wrongly but consistently with each other, this passes. It needs two correlated errors
instead of one, so it is strictly stronger than distance alone -- not a proof of
correctness. The prototype match and the dE-above-hull screen remain the arbiters.

TOLERANCE
---------
Default 0.02 A, Cartesian, minimum image. The choice barely matters, because the two
populations are separated by three orders of magnitude:

    near-coincident images  ~0.0008 A   (one 4-decimal grid step -- rounding)
    genuinely distinct atoms ~2-4 A     (chemistry)

Measured stable over 0.001 - 0.15 A (identical results); the first over-merge appears at
0.4 A in the 26-atom cells. 0.02 A sits ~24x above the rounding scale and ~100x below the
chemistry scale. See `--tol` to override and `--audit-tol` to re-check the window on new
data.

USING IT
--------
As a library, for anything that needs a Structure:

    from cif_read_repair import read_generated_cif
    struct, rep = read_generated_cif(cif_text)
    if rep.resolved:  ...            # struct has the declared atom count
    else:             ...            # rep.reasons says which site failed and how

As a CLI, to produce a repaired JSONL the existing text-based pipeline can consume:

    python cif_read_repair.py --jsonl candidates_out/Ce2Co16Cu_cifs.jsonl \\
                              --out-jsonl candidates_out/Ce2Co16Cu_cifs_repaired.jsonl \\
                              --report    candidates_out/Ce2Co16Cu_repair_report.csv
    # then re-run is_valid_paper.py and compare_to_prototype.py against the repaired JSONL

For a consumer that reads a DIRECTORY of .cif files rather than a JSONL -- e.g.
calculate_cif_similarity.py --cif-dir, used by the pilot validation -- repair the
directory instead, filenames preserved:

    python cif_read_repair.py --cif-dir pilot_out/cifs/Ce2Co17 \\
                              --out-cif-dir pilot_out/cifs_repaired/Ce2Co17 \\
                              --report      pilot_out/Ce2Co17_repair_report.csv

--decimals is 5 and refuses to go lower. Writing repaired coordinates back at 4 dp
collapses the Ce2Co16Cu Z=3 result to 38/200 -- WORSE than not repairing -- because the
true special position is often the midpoint of two 4-dp values (the centroid of 0.1682 and
0.1683 is 0.16815). Measured over 1,526 projected sites: 83% are exactly representable at
4 dp, 100% at 5 dp.

Apply the same reader everywhere -- validity, prototype comparison, and the ChemGNN path
(cif2jsonl.py -> dataset_mp_generated.py). Parsing one way for validity and another for
the energy screen means screening a different structure than the one that was validated.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field, asdict

import numpy as np

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_TOL_ANG = 0.02      # clustering tolerance, Angstrom (see module docstring)
MIN_DECIMALS = 5            # below this the repair is worse than no repair
SANITY_MIN_DIST_ANG = 0.5   # a rebuilt cell with atoms closer than this is reported

_SPACEGROUP_OPS_CACHE: dict = {}


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

@dataclass
class SiteReport:
    label: str
    element: str
    declared_multiplicity: int
    obtained_multiplicity: int
    resolved: bool
    displacement_ang: float = 0.0


@dataclass
class ParseReport:
    material_id: str = ""
    space_group: str = ""
    resolved: bool = False
    n_sites: int = 0
    declared_total: int = 0          # sum of _atom_site_symmetry_multiplicity
    obtained_total: int = 0          # atoms actually produced by expansion
    formula_sum_total: int = 0       # atoms implied by _chemical_formula_sum
    max_displacement_ang: float = 0.0
    min_interatomic_ang: float = float("nan")
    reasons: list = field(default_factory=list)
    sites: list = field(default_factory=list)

    def as_row(self) -> dict:
        d = asdict(self)
        d["reasons"] = "; ".join(self.reasons)
        d["sites"] = len(self.sites)
        return d


# ---------------------------------------------------------------------------
# Space group operators — sourced exactly as is_valid_paper.postprocess does
# ---------------------------------------------------------------------------

def _extract_space_group_symbol(cif_text: str) -> str:
    """Same pattern is_valid_paper.extract_space_group_symbol uses (quoted or bare)."""
    m = re.search(r"_symmetry_space_group_name_H-M\s+('([^']+)'|\"([^\"]+)\"|(\S+))", cif_text)
    if not m:
        raise ValueError("no _symmetry_space_group_name_H-M")
    return next(g for g in (m.group(2), m.group(3), m.group(4)) if g)


def _ops(symbol: str):
    """Rotation/translation pairs for a space group symbol, cached.

    Falls back to _symmetry_Int_Tables_number handling via the caller.
    """
    if symbol not in _SPACEGROUP_OPS_CACHE:
        from pymatgen.symmetry.groups import SpaceGroup
        _SPACEGROUP_OPS_CACHE[symbol] = [
            (np.asarray(o.rotation_matrix, dtype=float),
             np.asarray(o.translation_vector, dtype=float))
            for o in SpaceGroup(symbol).symmetry_ops
        ]
    return _SPACEGROUP_OPS_CACHE[symbol]


def _resolve_ops(cif_text: str):
    """(symbol, ops). Tries the H-M symbol, then the international table number."""
    symbol = _extract_space_group_symbol(cif_text)
    try:
        return symbol, _ops(symbol)
    except Exception:
        pass
    m = re.search(r"_symmetry_Int_Tables_number\s+(\d+)", cif_text)
    if m:
        from pymatgen.symmetry.groups import SpaceGroup
        alt = SpaceGroup.from_int_number(int(m.group(1))).symbol
        return alt, _ops(alt)
    raise ValueError(f"unusable space group symbol {symbol!r}")


# ---------------------------------------------------------------------------
# CIF text parsing
# ---------------------------------------------------------------------------

def _lattice(cif_text: str):
    from pymatgen.core import Lattice

    def val(key):
        m = re.search(r"_cell_" + key + r"\s+([\d.eE+\-]+)", cif_text)
        if not m:
            raise ValueError(f"missing _cell_{key}")
        return float(m.group(1))

    return Lattice.from_parameters(val("length_a"), val("length_b"), val("length_c"),
                                   val("angle_alpha"), val("angle_beta"), val("angle_gamma"))


_ATOM_SITE_COLS = ("_atom_site_type_symbol", "_atom_site_label",
                   "_atom_site_symmetry_multiplicity", "_atom_site_fract_x",
                   "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_occupancy")


def _atom_site_loop(cif_text: str):
    """Locate the atom_site loop and return (columns, rows, body_span).

    Column order is read from the loop header rather than assumed, so a reordered
    or extended loop still parses. body_span is the (start, end) character range of
    the data rows, used by repair_cif_text to rewrite them in place.
    """
    blocks = list(re.finditer(r"^[ \t]*loop_[ \t]*$", cif_text, re.M))
    for i, b in enumerate(blocks):
        start = b.end()
        end = blocks[i + 1].start() if i + 1 < len(blocks) else len(cif_text)
        chunk = cif_text[start:end]
        if "_atom_site_fract_x" not in chunk:
            continue
        cols, off = [], start
        for line in chunk.splitlines(keepends=True):
            if line.strip().startswith("_"):
                cols.append(line.strip())
                off += len(line)
            elif not line.strip():
                off += len(line)
            else:
                break
        rows, body_start, cursor = [], off, off
        for line in cif_text[off:end].splitlines(keepends=True):
            s = line.strip()
            if not s or s.startswith("<|"):
                break
            parts = s.split()
            if len(parts) != len(cols):
                break
            rows.append((parts, cursor, cursor + len(line)))
            cursor += len(line)
        return cols, rows, (body_start, cursor)
    raise ValueError("no _atom_site loop")


def _formula_sum_total(cif_text: str) -> int:
    m = re.search(r"_chemical_formula_sum\s+'([^']*)'", cif_text) or \
        re.search(r"_chemical_formula_sum\s+\"([^\"]*)\"", cif_text)
    if not m:
        return 0
    total = 0
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", m.group(1)):
        if el:
            total += int(float(n)) if n else 1
    return total


# ---------------------------------------------------------------------------
# The core: expand, cluster, average
# ---------------------------------------------------------------------------

def _cluster_centroids(frac, lattice, tol_ang):
    """Group near-coincident images and return their centroids.

    Members are accumulated relative to the first member using minimum-image offsets,
    so the mean is well defined across a periodic boundary.
    """
    groups = []
    for p in frac:
        for g in groups:
            delta = ((p - g[0] + 0.5) % 1.0) - 0.5
            if np.linalg.norm(lattice.get_cartesian_coords(delta)) < tol_ang:
                g.append(g[0] + delta)
                break
        else:
            groups.append([p])
    return [np.mean(g, axis=0) % 1.0 for g in groups]


def _project_site(xyz, declared_mult, ops, lattice, tol_ang):
    """(centroids, representative, displacement, resolved)."""
    images = np.array([(R @ xyz + t) % 1.0 for R, t in ops])
    cents = _cluster_centroids(images, lattice, tol_ang)
    if len(cents) != declared_mult:
        return cents, None, 0.0, False
    dists = [np.linalg.norm(lattice.get_cartesian_coords(((c - xyz + 0.5) % 1.0) - 0.5))
             for c in cents]
    k = int(np.argmin(dists))
    return cents, cents[k], float(dists[k]), True


def read_generated_cif(cif_text, tol_ang=DEFAULT_TOL_ANG, material_id="", strict=True):
    """Parse a generated CIF into a Structure with the declared atom count.

    Returns (Structure | None, ParseReport). With strict=True (default) the Structure is
    returned only when every site resolved to its declared multiplicity; with strict=False
    a best-effort Structure is returned and `report.resolved` tells you it is suspect.
    """
    from pymatgen.core import Structure

    rep = ParseReport(material_id=material_id)
    try:
        sg, ops = _resolve_ops(cif_text)
        rep.space_group = sg
        lattice = _lattice(cif_text)
        cols, rows, _ = _atom_site_loop(cif_text)
    except Exception as exc:
        rep.reasons.append(f"parse_error:{type(exc).__name__}:{exc}")
        return None, rep

    missing = [c for c in _ATOM_SITE_COLS[:6] if c not in cols]
    if missing:
        rep.reasons.append("missing_columns:" + ",".join(missing))
        return None, rep
    idx = {c: cols.index(c) for c in cols}
    occ_i = idx.get("_atom_site_occupancy")

    rep.formula_sum_total = _formula_sum_total(cif_text)
    species, coords, occs = [], [], []

    for parts, _, _ in rows:
        el = parts[idx["_atom_site_type_symbol"]]
        label = parts[idx["_atom_site_label"]]
        try:
            mult = int(parts[idx["_atom_site_symmetry_multiplicity"]])
            xyz = np.array([float(parts[idx["_atom_site_fract_x"]]),
                            float(parts[idx["_atom_site_fract_y"]]),
                            float(parts[idx["_atom_site_fract_z"]])])
        except ValueError as exc:
            rep.reasons.append(f"bad_site:{label}:{exc}")
            return None, rep
        occ = float(parts[occ_i]) if occ_i is not None else 1.0
        if abs(occ - 1.0) > 1e-6:
            rep.reasons.append(f"partial_occupancy:{label}={occ}")

        cents, _, disp, ok = _project_site(xyz, mult, ops, lattice, tol_ang)
        rep.sites.append(SiteReport(label, el, mult, len(cents), ok, round(disp, 6)))
        rep.declared_total += mult
        rep.obtained_total += len(cents)
        rep.max_displacement_ang = max(rep.max_displacement_ang, disp)
        if not ok:
            rep.reasons.append(f"unresolved:{label}:expanded_to_{len(cents)}_declared_{mult}")
        species += [el] * len(cents)
        coords += list(cents)
        occs += [occ] * len(cents)

    rep.n_sites = len(rows)
    rep.resolved = not any(r for r in rep.reasons if r.startswith("unresolved"))

    if rep.formula_sum_total and rep.declared_total != rep.formula_sum_total:
        rep.reasons.append(
            f"declared_vs_formula_sum:{rep.declared_total}!={rep.formula_sum_total}")

    if not species:
        rep.reasons.append("no_sites")
        return None, rep

    struct = Structure(lattice, species, coords,
                       site_properties={"occupancy": occs} if occ_i is not None else None)

    if len(struct) > 1:
        dm = struct.distance_matrix
        rep.min_interatomic_ang = float(round(dm[dm > 0].min(), 5)) if (dm > 0).any() else 0.0
        if rep.min_interatomic_ang < SANITY_MIN_DIST_ANG:
            rep.reasons.append(f"short_contact:{rep.min_interatomic_ang}A")

    if strict and not rep.resolved:
        return None, rep
    return struct, rep


def repair_cif_text(cif_text, tol_ang=DEFAULT_TOL_ANG, decimals=MIN_DECIMALS,
                    material_id=""):
    """Rewrite the site coordinates in place, leaving the rest of the CIF untouched.

    For pipelines that consume CIF text rather than Structure objects. Returns
    (repaired_cif | None, ParseReport). `decimals` must be >= 5.
    """
    if decimals < MIN_DECIMALS:
        raise ValueError(
            f"decimals={decimals} < {MIN_DECIMALS}: a 4-decimal grid cannot hold a midpoint "
            "special position, which makes the repair worse than no repair at all.")

    rep = ParseReport(material_id=material_id)
    try:
        sg, ops = _resolve_ops(cif_text)
        rep.space_group = sg
        lattice = _lattice(cif_text)
        cols, rows, _ = _atom_site_loop(cif_text)
    except Exception as exc:
        rep.reasons.append(f"parse_error:{type(exc).__name__}:{exc}")
        return None, rep

    idx = {c: cols.index(c) for c in cols}
    for c in _ATOM_SITE_COLS[:6]:
        if c not in idx:
            rep.reasons.append(f"missing_column:{c}")
            return None, rep

    rep.formula_sum_total = _formula_sum_total(cif_text)
    rep.n_sites = len(rows)
    fmt = "{:." + str(decimals) + "f}"
    edits = []

    for parts, start, end in rows:
        label = parts[idx["_atom_site_label"]]
        el = parts[idx["_atom_site_type_symbol"]]
        try:
            mult = int(parts[idx["_atom_site_symmetry_multiplicity"]])
            xyz = np.array([float(parts[idx["_atom_site_fract_x"]]),
                            float(parts[idx["_atom_site_fract_y"]]),
                            float(parts[idx["_atom_site_fract_z"]])])
        except ValueError as exc:
            rep.reasons.append(f"bad_site:{label}:{exc}")
            return None, rep

        cents, best, disp, ok = _project_site(xyz, mult, ops, lattice, tol_ang)
        rep.sites.append(SiteReport(label, el, mult, len(cents), ok, round(disp, 6)))
        rep.declared_total += mult
        rep.obtained_total += len(cents)
        rep.max_displacement_ang = max(rep.max_displacement_ang, disp)
        if not ok:
            rep.reasons.append(f"unresolved:{label}:expanded_to_{len(cents)}_declared_{mult}")
            continue

        new = list(parts)
        new[idx["_atom_site_fract_x"]] = fmt.format(best[0])
        new[idx["_atom_site_fract_y"]] = fmt.format(best[1])
        new[idx["_atom_site_fract_z"]] = fmt.format(best[2])
        line = cif_text[start:end]
        lead = line[:len(line) - len(line.lstrip())]
        tail = "\n" if line.endswith("\n") else ""
        edits.append((start, end, lead + "  ".join(new) + tail))

    rep.resolved = not any(r for r in rep.reasons if r.startswith("unresolved"))
    if rep.formula_sum_total and rep.declared_total != rep.formula_sum_total:
        rep.reasons.append(
            f"declared_vs_formula_sum:{rep.declared_total}!={rep.formula_sum_total}")
    if not rep.resolved:
        return None, rep

    out = cif_text
    for start, end, text in sorted(edits, reverse=True):
        out = out[:start] + text + out[end:]
    return out, rep


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _audit_tolerance(records, tols, limit):
    print("tolerance audit — resolved records at each clustering tolerance")
    print(f"  {'tol (A)':>9s} {'resolved':>9s} {'of':>5s} {'median max-disp (A)':>20s}")
    for tol in tols:
        ok, disps = 0, []
        for _, cif in records[:limit]:
            _, rep = read_generated_cif(cif, tol_ang=tol, strict=True)
            if rep.resolved:
                ok += 1
                disps.append(rep.max_displacement_ang)
        med = float(np.median(disps)) if disps else float("nan")
        print(f"  {tol:9.4f} {ok:9d} {min(limit, len(records)):5d} {med:20.5f}")
    print("  A flat column means the tolerance is inside the gap between rounding scale "
          "(~0.001 A)\n  and chemistry scale (~2-4 A), which is where it should be.")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--jsonl", help="input <F>_cifs.jsonl")
    src.add_argument("--cif-dir",
                     help="directory of individual .cif files, repaired into --out-cif-dir "
                          "with filenames preserved. Use this for consumers that read a "
                          "directory rather than a JSONL, e.g. calculate_cif_similarity.py "
                          "--cif-dir.")
    ap.add_argument("--out-jsonl", help="repaired JSONL (omit to only write a report)")
    ap.add_argument("--out-cif-dir", help="output directory for --cif-dir mode")
    ap.add_argument("--report", help="per-structure CSV report")
    ap.add_argument("--site-report", help="optional per-SITE CSV report")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL_ANG,
                    help=f"clustering tolerance in Angstrom (default {DEFAULT_TOL_ANG}; "
                         "results are stable over 0.001-0.15, so this rarely needs tuning)")
    ap.add_argument("--decimals", type=int, default=MIN_DECIMALS,
                    help=f"decimals for repaired coordinates (default and minimum "
                         f"{MIN_DECIMALS}; 4 makes the repair worse than no repair)")
    ap.add_argument("--keep-unresolved", action="store_true",
                    help="pass unresolved records through unchanged instead of dropping "
                         "them (they stay flagged in the report either way)")
    ap.add_argument("--audit-tol", action="store_true",
                    help="sweep the tolerance and print resolved counts, then exit")
    ap.add_argument("--audit-limit", type=int, default=200, help="records per audit point")
    a = ap.parse_args(argv)

    if a.decimals < MIN_DECIMALS:
        ap.error(f"--decimals must be >= {MIN_DECIMALS}. A 4-decimal grid cannot hold a "
                 "midpoint special position; writing back at 4 dp measured WORSE than "
                 "not repairing at all.")

    if a.cif_dir and a.out_jsonl:
        ap.error("--cif-dir writes .cif files; use --out-cif-dir, not --out-jsonl")
    if a.jsonl and a.out_cif_dir:
        ap.error("--jsonl writes a JSONL; use --out-jsonl, not --out-cif-dir")

    # records: (id, cif_text, output_filename_or_None)
    records = []
    if a.cif_dir:
        from pathlib import Path
        paths = sorted(Path(a.cif_dir).glob("*.cif"))
        for pth in paths:
            records.append((pth.stem, pth.read_text(encoding="utf-8", errors="replace"),
                            pth.name))
        print(f"read {len(records)} .cif files from {a.cif_dir}")
    else:
        with open(a.jsonl) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    records.append((d.get("material_id", ""), d["cif"], None))
        print(f"read {len(records)} records from {a.jsonl}")

    if a.audit_tol:
        _audit_tolerance([(m, c) for m, c, _ in records],
                         [0.001, 0.005, 0.02, 0.05, 0.10, 0.15, 0.40], a.audit_limit)
        return 0

    out_fh = open(a.out_jsonl, "w") if a.out_jsonl else None
    out_dir = None
    if a.out_cif_dir:
        os.makedirs(a.out_cif_dir, exist_ok=True)
        out_dir = a.out_cif_dir
    rows, site_rows = [], []
    n_ok = n_pass = 0
    disps = []

    for mid, cif, fname in records:
        repaired, rep = repair_cif_text(cif, tol_ang=a.tol, decimals=a.decimals,
                                        material_id=mid)
        rows.append(rep.as_row())
        for s in rep.sites:
            site_rows.append({"material_id": mid, "space_group": rep.space_group, **asdict(s)})
        if rep.resolved:
            n_ok += 1
            disps.append(rep.max_displacement_ang)
        emit = repaired if repaired is not None else (cif if a.keep_unresolved else None)
        if emit is not None and out_fh:
            out_fh.write(json.dumps({"material_id": mid, "cif": emit}) + "\n")
            n_pass += 1
        elif emit is not None and out_dir:
            with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as fo:
                fo.write(emit)
            n_pass += 1
    if out_fh:
        out_fh.close()

    if a.report:
        import csv
        with open(a.report, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    if a.site_report:
        import csv
        with open(a.site_report, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(site_rows[0].keys()))
            w.writeheader()
            w.writerows(site_rows)

    print(f"resolved (every site matched its declared multiplicity): {n_ok}/{len(records)}")
    print(f"flagged  (at least one site did not)                   : {len(records) - n_ok}")
    if disps:
        print(f"atom displacement introduced (A): median {np.median(disps):.5f}  "
              f"max {np.max(disps):.5f}")
    if out_fh:
        print(f"wrote {n_pass} records to {a.out_jsonl}")
    if out_dir:
        print(f"wrote {n_pass} .cif files to {out_dir}")
    if a.report:
        print(f"wrote report {a.report}")
    if a.site_report:
        print(f"wrote site report {a.site_report}")
    print("Re-run the downstream scoring against the repaired output.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
