"""make_supp_data_2026-11-26.py -- Supplementary Data 1 of the paper: the atomic coordinates of the structures
of the DFT set, in one plain-text file.

It holds the input and the output structure of every DFT calculation of the set.

The file has three parts, tied together by the number N of a structure in the DFT set (Methods, "The DFT set"):
  A  the 374 structures as optimized by DFT with the atomic positions relaxed at the fixed cell
     (the return of 2026-10-29, POSCAR_N, FORMATION_ENERGY_N, MAGMOM_N);
  B  the 16 structures of the full optimization of cell and positions (the return of 2026-11-02);
  C  the 374 structures as relaxed by the potential, the inputs of the runs of part A
     (the package sent on 2026-10-22, relaxed_mace/POSCAR_N).
The inputs of the runs of part B are the structures of part A with the same N.

Each structure is a block: '#' header lines, then the structure in the POSCAR format of VASP. Lines 2 to the last
coordinate line are taken from the source file as they stand, with trailing blanks removed. Line 1, a free comment in
that format, is written here, since the returned files carry the label of the file that was sent. The zero velocity
block that follows the coordinates in the returned files is left out.

The returned archives are a collaborator's files and are treated as data: they are only read as text, the paths come
as arguments, and nothing in them is run. Every number of a header comes from the ingest tables of the two returns
(dft_shortlist_round2_2026-10-29 and dft_fullopt_return_2026-11-02 of the project's records), and is checked here against
the returned FORMATION_ENERGY and MAGMOM files.

Usage: python -I -B make_supp_data_2026-11-26.py <returned fixed-cell dir> <returned full-optimization dir>
           <sent relaxed_mace dir> <shortlist ingest csv> <fullopt ingest csv> <out file> <title of the paper>
"""
import hashlib
import io
import os.path as osp
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
DIR_A, DIR_B, DIR_C, CSV_A, CSV_B, OUT, TITLE = sys.argv[1:8]

a = pd.read_csv(CSV_A)
b = pd.read_csv(CSV_B)
assert len(a) == 374 and sorted(a.N) == list(range(1, 375)), "the shortlist table must hold N = 1 to 374"
assert len(b) == 16 and set(b.N) <= set(a.N)
a = a.set_index("N")
b = b.set_index("N")
HELD_OUT = {"CeCo5", "Ce2Co17", "CeCo3", "Ce2Co7", "CeCo2", "CeFe2", "Ce2Fe17"}
assert set(a[a.control].formula) == HELD_OUT

NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def read_poscar(path, labels_expected):
    """the lines of a POSCAR file up to its last coordinate line, checked; returns (lines 2.., species, counts)"""
    raw = open(path, "rb").read()
    if any(c > 127 for c in raw):
        sys.exit(f"STOP: {path} holds non-ASCII bytes")
    if raw.count(b"\r") != raw.count(b"\r\n"):
        sys.exit(f"STOP: {path} holds a CR that is not part of a CR LF line end")
    # the files of the package sent on 2026-10-22 were written on this machine with CR LF line ends; the line ends
    # are the only thing normalized
    ln = raw.replace(b"\r\n", b"\n").decode("ascii").split("\n")
    if not re.fullmatch(r"\s*1\.0+\s*", ln[1]):
        sys.exit(f"STOP: scale line of {path}: {ln[1]!r}")
    for k in (2, 3, 4):
        if not re.fullmatch(rf"\s*{NUM}\s+{NUM}\s+{NUM}\s*", ln[k]):
            sys.exit(f"STOP: lattice line of {path}: {ln[k]!r}")
    species = ln[5].split()
    counts = [int(x) for x in ln[6].split()]
    if len(species) != len(counts) or not all(re.fullmatch(r"Ce|Co|Fe|Cu", s) for s in species):
        sys.exit(f"STOP: species or counts of {path}: {ln[5]!r} {ln[6]!r}")
    if ln[7].strip().lower() != "direct":
        sys.exit(f"STOP: coordinate mode of {path}: {ln[7]!r}")
    n = sum(counts)
    order = [s for s, c in zip(species, counts) for _ in range(c)]
    for k in range(n):
        m = re.fullmatch(rf"\s*({NUM})\s+({NUM})\s+({NUM})(?:\s+([A-Z][a-z]?))?\s*", ln[8 + k])
        if not m:
            sys.exit(f"STOP: coordinate line {k + 1} of {path}: {ln[8 + k]!r}")
        if labels_expected and m.group(4) != order[k]:
            sys.exit(f"STOP: element label of line {k + 1} of {path}")
        if not labels_expected and m.group(4):
            sys.exit(f"STOP: unexpected label in {path}")
    rest = [x for x in ln[8 + n:] if x.strip()]
    for x in rest:
        vals = re.fullmatch(rf"\s*({NUM})\s+({NUM})\s+({NUM})\s*", x)
        if not vals or any(float(v) != 0.0 for v in vals.groups()):
            sys.exit(f"STOP: text after the coordinates of {path} that is not a zero velocity line: {x!r}")
    if rest and len(rest) != n:
        sys.exit(f"STOP: {len(rest)} velocity lines for {n} atoms in {path}")
    return [x.rstrip() for x in ln[1:8 + n]], species, counts


def one_number(path):
    t = open(path, "rb").read().decode("ascii").split()
    if len(t) != 1:
        sys.exit(f"STOP: {path} holds {len(t)} tokens")
    return float(t[0])


def cellcomp(species, counts):
    return "".join(f"{s}{c}" for s, c in zip(species, counts))


# The nine control structures of the seven held-out phases, by their N, with the structure type of their row in the
# manuscript's table of the held-out phases (Table 4): Methods, "The DFT set", says that the seven phases enter the
# set as nine control structures, Ce2Fe17 and Ce2Co17 with both polymorphs. Each is checked below by its formula and
# its cell, and a separate check compared its Delta E with the table's column.
CONTROL = {92: ("Ce2Fe17", 38, "Th2Ni17"), 96: ("Ce2Fe17", 57, "Th2Zn17"), 253: ("Ce2Co17", 57, "Th2Zn17"),
           260: ("Ce2Co17", 38, "Th2Ni17"), 332: ("CeCo5", 6, "CaCu5"), 371: ("CeFe2", 24, "MgCu2"),
           372: ("Ce2Co7", 36, "Ce2Ni7"), 373: ("CeCo3", 36, "PuNi3"), 374: ("CeCo2", 24, "MgCu2")}
# The BaCd11-type candidates outside Table 6: the three that Results and the Discussion name (CeFeCo10, CeCo10Cu,
# CeFe2Co9) and CeFe9Co2, which Methods names with CeFe2Co9 for the full
# optimization. All four are 48-atom cells in the space group I4_1/amd after relaxation.
BACD11 = {4: "CeFe9Co2", 118: "CeFeCo10", 147: "CeFe2Co9", 196: "CeCo10Cu"}
for n_, (f_, at_, _) in CONTROL.items():
    assert a.loc[n_, "formula"] == f_ and a.loc[n_, "dft_n_atoms"] == at_ and bool(a.loc[n_, "control"]), n_
for n_, f_ in BACD11.items():
    assert a.loc[n_, "formula"] == f_ and a.loc[n_, "dft_n_atoms"] == 48 and a.loc[n_, "sg_relaxed"] == "I4_1/amd", n_
assert {n_ for n_ in b.index if "BaCd11" in b.loc[n_, "role"]} == {4, 147}
assert set(a.index[~a.in_shortlist]) == {372, 373, 374}


def fam(r):
    """the family as the manuscript's tables print it: 'none' for an off-family composition"""
    return "none" if r.family == "other" else r.family


def note(n):
    out = []
    if n in b.index and b.loc[n, "role"].startswith("candidate (Table 6)"):
        out.append(f"candidate of Table 6, structure type {b.loc[n, 'structure_type']}")
    if n in BACD11:
        out.append("candidate of the BaCd11 type, outside Table 6")
    if n in CONTROL:
        out.append(f"control structure, the held-out phase {CONTROL[n][0]} in the {CONTROL[n][2]} type"
                   + (", the yardstick" if n == 371 else "")
                   + (", below the yardstick and not in the shortlist" if n >= 372 else ""))
    elif a.loc[n, "formula"] in HELD_OUT:
        out.append(f"another structure of the composition of the held-out phase {a.loc[n, 'formula']}")
    return "; ".join(out)


RULE = "#" + "=" * 99
blocks = {"A": [], "B": [], "C": []}
index = {"A": [], "B": [], "C": []}
natoms_total = {"A": 0, "B": 0, "C": 0}
table6 = []
negative = []

for n in range(1, 375):
    r = a.loc[n]
    # part A
    body, sp, ct = read_poscar(osp.join(DIR_A, f"POSCAR_{n}"), labels_expected=False)
    assert cellcomp(sp, ct) == r.dft_cellcomp and sum(ct) == r.dft_n_atoms, n
    ef, mg = one_number(osp.join(DIR_A, f"FORMATION_ENERGY_{n}")), one_number(osp.join(DIR_A, f"MAGMOM_{n}"))
    # the sign of the net magnetization of a collinear run is arbitrary: four runs returned a negative value, and
    # the ingest table and the paper take the magnitude
    assert abs(ef - r.dft_Ef) < 1e-9 and abs(mg - r.mag_returned_muB) < 1e-9 and abs(abs(mg) - r.dft_mag_muB_per_fu) < 1e-9, n
    assert abs((r.dft_Ef - r.hull_Ef_labelhull) - r.dft_dE_labelhull) < 1e-9, n
    nt = note(n)
    if mg < 0:
        negative.append(n)
        nt = (nt + "; " if nt else "") + "the run returned the magnetization with a negative sign"
    mg = abs(mg)
    head = [RULE,
            f"# A-{n:03d}   N = {n}   {r.formula}   cell {r.dft_cellcomp}, {int(r.dft_n_atoms)} atoms   family {fam(r)}",
            "# DFT, atomic positions optimized at the fixed cell",
            f"# formation energy = {r.dft_Ef:.6f} eV/atom",
            f"# Delta E = {r.dft_dE_labelhull:+.6f} eV/atom",
            f"# magnetization = {mg:.4f} mu_B per formula unit = {r.dft_mag_muB_per_atom:.4f} mu_B per atom"]
    if nt:
        head.append(f"# note: {nt}")
    head.append(RULE)
    blocks["A"].append("\n".join(head + [f"A-{n:03d} N={n} {r.formula} DFT fixed cell"] + body))
    index["A"].append(f"A-{n:03d} {n:4d}  {r.formula:<12s} {r.dft_cellcomp:<16s} {int(r.dft_n_atoms):4d}  {fam(r):<7s}"
                      f" {r.dft_Ef:10.6f} {r.dft_dE_labelhull:+10.6f} {r.dft_mag_muB_per_atom:8.4f}  {nt}")
    natoms_total["A"] += sum(ct)
    lat_a = body[1:4]
    # part C
    body_c, sp_c, ct_c = read_poscar(osp.join(DIR_C, f"POSCAR_{n}"), labels_expected=True)
    assert cellcomp(sp_c, ct_c) == r.dft_cellcomp, n
    for la, lc in zip(lat_a, body_c[1:4]):
        if max(abs(float(x) - float(y)) for x, y in zip(la.split(), lc.split())) > 1e-9:
            sys.exit(f"STOP: the cell of N = {n} differs between the sent and the returned structure")
    head = [RULE,
            f"# C-{n:03d}   N = {n}   {r.formula}   cell {r.dft_cellcomp}, {int(r.dft_n_atoms)} atoms   family {fam(r)}",
            "# relaxed by the potential MACE-MPA-0, the input of the run of A-%03d" % n,
            f"# formation energy by the potential = {r.mace_Ef_eV_per_atom:.6f} eV/atom",
            f"# Delta E by the potential = {r.mace_dE_eV_per_atom:+.6f} eV/atom",
            RULE]
    blocks["C"].append("\n".join(head + [f"C-{n:03d} N={n} {r.formula} relaxed by the potential"] + body_c))
    index["C"].append(f"C-{n:03d} {n:4d}  {r.formula:<12s} {r.dft_cellcomp:<16s} {int(r.dft_n_atoms):4d}  {fam(r):<7s}"
                      f" {r.mace_Ef_eV_per_atom:10.6f} {r.mace_dE_eV_per_atom:+10.6f}")
    natoms_total["C"] += sum(ct_c)

for n in sorted(b.index):
    r, q = a.loc[n], b.loc[n]
    body, sp, ct = read_poscar(osp.join(DIR_B, f"POSCAR_{n}"), labels_expected=False)
    assert cellcomp(sp, ct) == q.dft_cellcomp == r.dft_cellcomp, n
    ef, mg = one_number(osp.join(DIR_B, f"FORMATION_ENERGY_{n}")), one_number(osp.join(DIR_B, f"MAGMOM_{n}"))
    assert abs(ef - q.dft_full_Ef) < 1e-9 and abs(mg - q.mag_returned) < 1e-9 and abs(mg - q.dft_full_mag_muB_per_fu) < 1e-9, n
    # Delta E of part B is taken on the same hull value as in part A. The table of the full optimization holds a
    # Delta E on a hull value that was rebuilt there from two numbers rounded to four decimals (the fixed-cell
    # formation energy minus the fixed-cell Delta E). It differs from the value here by up to 0.0001 eV/atom and
    # prints the same at the three decimals of Table 6 for all 16.
    de_full = q.dft_full_Ef - r.hull_Ef_labelhull
    assert abs(de_full - q.dft_full_dE) < 1.1e-4 and f"{de_full:+.3f}" == f"{q.dft_full_dE:+.3f}", n
    nt = note(n)
    head = [RULE,
            f"# B-{n:03d}   N = {n}   {r.formula}   cell {q.dft_cellcomp}, {int(q.dft_n_atoms)} atoms   family {fam(r)}",
            "# DFT, cell and atomic positions optimized, started from A-%03d" % n,
            f"# formation energy = {q.dft_full_Ef:.6f} eV/atom",
            f"# Delta E = {de_full:+.6f} eV/atom",
            f"# magnetization = {mg:.4f} mu_B per formula unit = {q.dft_full_mag_muB_per_atom:.4f} mu_B per atom",
            f"# note: {nt}", RULE]
    blocks["B"].append("\n".join(head + [f"B-{n:03d} N={n} {r.formula} DFT full optimization"] + body))
    index["B"].append(f"B-{n:03d} {n:4d}  {r.formula:<12s} {q.dft_cellcomp:<16s} {int(q.dft_n_atoms):4d}  {fam(r):<7s}"
                      f" {q.dft_full_Ef:10.6f} {de_full:+10.6f} {q.dft_full_mag_muB_per_atom:8.4f}  {nt}")
    natoms_total["B"] += sum(ct)
    if q.role.startswith("candidate (Table 6)"):
        table6.append((r.formula, q.structure_type, r.mace_dE_eV_per_atom, r.dft_dE_labelhull, r.dft_mag_muB_per_atom,
                       de_full, q.dft_full_mag_muB_per_atom, n))

assert natoms_total["A"] == natoms_total["C"] == 13876, natoms_total
assert len(table6) == 13

COLS_AB = "id      N   composition  cell             atoms  family   E_form     Delta E    moment   note"
COLS_C = "id      N   composition  cell             atoms  family   E_form     Delta E"
top = f"""# Supplementary Data 1
# {TITLE}
#
# Atomic coordinates of the structures of the DFT set.
#
# Part A  374 structures as optimized by density functional theory (DFT), with the atomic positions relaxed at the
#         fixed cell, which is the cell of the structure as relaxed by the potential MACE-MPA-0.
# Part B  16 structures after the full optimization of cell and atomic positions by DFT: the 13 candidates of
#         Table 6, two candidates of the BaCd11 type, and the yardstick CeFe2. Each started from its structure of
#         part A.
# Part C  the same 374 structures as relaxed by the potential. They are the inputs of the DFT runs of part A.
#
# N is the number of a structure in the DFT set (Methods, "The DFT set"). N = 1 to 371 is the shortlist in the
# order of the MagSieve rank, and N = 372 to 374 are the three held-out phases that rank below the yardstick. The
# same N names the same structure in the three parts.
#
# Each structure is a block. Its header lines begin with '#'. The structure follows in the POSCAR format of VASP:
#   line 1      a comment with the identifier of the block
#   line 2      the scaling factor of the lattice vectors
#   lines 3-5   the three lattice vectors in angstrom
#   line 6      the element symbols
#   line 7      the number of atoms of each element, in the order of line 6
#   line 8      'Direct': the coordinates that follow are fractions of the lattice vectors
#   then        one line per atom, in the order of lines 6 and 7. In part C the element symbol ends each line.
# The lines from line 2 on are those of the DFT run's output (parts A and B) or of the file sent to it (part C).
#
# Quantities of the headers and of the three index tables:
#   E_form    formation energy per atom, in eV/atom, referred to the elemental references of the same method
#   Delta E   E_form minus the Materials Project hull at the composition (Eq. 1 of the paper), in eV/atom.
#             A negative value lies below the hull. The window of the paper is Delta E of at most 0.10.
#   moment    magnitude of the net magnetization, in Bohr magnetons (mu_B) per atom. The headers also give it per
#             formula unit. The sign of the net magnetization of a collinear calculation is arbitrary.
#   family    the structure family of the composition (Table 2 of the paper), or 'none' for a composition outside
#             the eight families
#   note      marks the 13 candidates of Table 6 with their structure type, the four candidates of the BaCd11
#             type outside Table 6, the nine control structures of the seven held-out phases (Table 4 of the
#             paper), the other structures at the composition of a held-out phase, and the four runs that
#             returned the magnetization with a negative sign
# In parts A and B the values are those of DFT. In part C they are those of the potential.
#
# The file is plain ASCII text with line feeds. Blocks: A {len(blocks['A'])}, B {len(blocks['B'])}, C {len(blocks['C'])}. Atoms: A {natoms_total['A']}, B {natoms_total['B']}, C {natoms_total['C']}.
#
"""
parts = [top.rstrip("\n")]
for key, title, cols in (("A", "INDEX OF PART A: DFT, positions optimized at the fixed cell", COLS_AB),
                         ("B", "INDEX OF PART B: DFT, cell and positions optimized", COLS_AB),
                         ("C", "INDEX OF PART C: relaxed by the potential, the inputs of part A", COLS_C)):
    parts.append("# " + title + "\n# " + cols + "\n" + "\n".join("# " + x.rstrip() for x in index[key]) + "\n#")
for key, title in (("A", "PART A: DFT, positions optimized at the fixed cell"),
                   ("B", "PART B: DFT, cell and positions optimized"),
                   ("C", "PART C: relaxed by the potential, the inputs of part A")):
    parts.append("#\n# " + title + "\n#")
    parts.extend(blocks[key])
text = "\n".join(parts) + "\n"
if any(ord(c) > 127 for c in text) or "\r" in text or "\t" in text:
    sys.exit("STOP: the output holds a non-ASCII character, a CR or a tab")
io.open(OUT, "w", encoding="ascii", newline="\n").write(text)
h = hashlib.md5(open(OUT, "rb").read()).hexdigest()
print(f"written {OUT}")
print(f"  {len(text.encode('ascii'))} bytes, {text.count(chr(10))} lines, md5 {h}")
print(f"  blocks: A {len(blocks['A'])}, B {len(blocks['B'])}, C {len(blocks['C'])}; atoms: {natoms_total}")
print(f"  runs of part A that returned a negative magnetization: {negative}")
print("  the 13 of Table 6 (composition, type, Delta E potential, Delta E DFT fixed, moment fixed, Delta E full, moment full, N):")
for t in sorted(table6, key=lambda x: x[3]):
    print(f"    {t[0]:<12s} {t[1]:<8s} {t[2]:+.3f} {t[3]:+.3f} {t[4]:.2f} {t[5]:+.3f} {t[6]:.2f}  N={t[7]}")
