#!/usr/bin/env python3
"""
is_valid_paper.py

Validate generated CIF files with the four-check procedure from the CrystaLLM
paper (Antunes, Butler & Grau-Crespo, "Crystal structure generation with
autoregressive large language modeling"), i.e. Algorithm 1 / ``is_valid``:

    1. formula consistency        - the printed formulas agree
                                    (data_ line, _chemical_formula_sum,
                                     _chemical_formula_structural)
    2. atom-site multiplicity     - the printed _atom_site_symmetry_multiplicity
                                    values sum to the cell composition
    3. bond-length reasonableness - CrystalNN Voronoi bonding; every bond must be
                                    within +/-``tolerance`` of the expected length
                                    (score must be >= ``bond_length_acceptability_cutoff``)
    4. space-group consistency    - SpacegroupAnalyzer's detected symbol matches
                                    the declared _symmetry_space_group_name_H-M

The four check functions are the reference implementations from CrystaLLM
(``crystallm/_metrics.py``, MIT license), reproduced here (lightly adapted for
current pymatgen, where ``CifParser.from_string`` was renamed to ``from_str``)
so this script is self-contained and depends only on pymatgen.

IMPORTANT - checks run AFTER postprocess.
The model emits each CIF with a *placeholder* symmetry loop that contains only
the P1 identity operator ("1 'x, y, z'"); the real operators are filled in by
``postprocess``, which replaces that placeholder with the full operator list of
the space group declared in ``_symmetry_space_group_name_H-M``. Checks 3 and 4
are only meaningful on that expanded structure -- e.g. a declared P4/mmm cell
parsed with only the identity operator collapses to a lower-symmetry,
wrong-composition structure and would spuriously fail check 4. ``is_valid_paper``
therefore sanitizes and postprocesses the CIF by default before validating.

FORGIVING operator regex.
The original CrystaLLM pattern required the two loop-header tags flush-left and
the identity written exactly as ``1 'x, y, z'``:

    loop_\\n_symmetry_equiv_pos_site_id\\n_symmetry_equiv_pos_as_xyz\\n1 'x, y, z'

Real generators indent loop bodies and vary the spacing/quoting, so the pattern
here (``_P1_SYMOP_LOOP_RE``) tolerates leading indentation on ``loop_`` and both
header tags, arbitrary horizontal whitespace around the site id and operator,
comma spacing inside the operator ('x,y,z' or 'x, y, z'), and single or double
quotes. Without this, an indented placeholder never matches, the operators are
never expanded, and every declared non-P1 cell silently collapses to P1.

Usage
-----
As a library:
    from is_valid_paper import is_valid_paper
    ok = is_valid_paper(cif_text)                         # True / False
    ok, reason = is_valid_paper(cif_text, return_reason=True)

As a script (over a JSONL of generated CIFs, one record per line):
    python is_valid_paper.py --jsonl ./cif_out/<combo>/BaCoSiO4_cifs.jsonl
    python is_valid_paper.py --jsonl data.jsonl --log verdicts.csv --limit 500
    python is_valid_paper.py --cif one_structure.cif
"""

import re
import sys
import json
import argparse
import warnings
import time
from collections import Counter

from pymatgen.core import Composition, Structure
from pymatgen.core.operations import SymmOp
from pymatgen.symmetry.groups import SpaceGroup
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.io.cif import CifParser, CifBlock

# Current-pymatgen compatibility: CifParser.from_string was renamed to from_str.
# The reference checks below call from_string verbatim, so alias it if missing.
if not hasattr(CifParser, "from_string"):
    CifParser.from_string = CifParser.from_str


# ===========================================================================
# 1. Sanitize + postprocess (expand the declared space group's operators)
# ===========================================================================

_CIF_END_MARKERS = ("<|end_of_cif|>", "<|endoftext|>")
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]*\|>")


def sanitize_cif_text(text: str) -> str:
    """Strip generation artifacts from raw model output.

    Drops everything from the first end-of-sequence marker onward and removes
    any remaining ``<|...|>`` special tokens. A no-op for already-clean CIFs.
    """
    for marker in _CIF_END_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
    text = _SPECIAL_TOKEN_RE.sub("", text)
    return text.strip() + "\n"


# The placeholder P1 identity-operator loop that postprocess replaces. This is
# the FORGIVING version of the fixed CrystaLLM pattern (see module docstring):
#   * leading indentation on loop_ and both header tags,
#   * any horizontal whitespace before/after the site id and operator,
#   * comma spacing inside the operator, and single OR double quotes.
_P1_SYMOP_LOOP_RE = re.compile(
    r"loop_[ \t]*\n"
    r"[ \t]*_symmetry_equiv_pos_site_id[ \t]*\n"
    r"[ \t]*_symmetry_equiv_pos_as_xyz[ \t]*\n"
    r"[ \t]*1[ \t]+['\"]x,[ \t]*y,[ \t]*z['\"][ \t]*"
)


def extract_space_group_symbol(cif_str: str) -> str:
    """Read the declared space group symbol from _symmetry_space_group_name_H-M."""
    match = re.search(r"_symmetry_space_group_name_H-M\s+('([^']+)'|(\S+))", cif_str)
    if match:
        return match.group(2) if match.group(2) else match.group(3)
    raise Exception(f"could not extract space group from:\n{cif_str}")


def replace_symmetry_operators(cif_str: str, space_group_symbol: str) -> str:
    """Replace the placeholder P1 identity operator loop with the full operator
    list of ``space_group_symbol``. If the placeholder loop is not found (the
    forgiving regex did not match), the CIF is returned unchanged."""
    space_group = SpaceGroup(space_group_symbol)
    symmops = [
        SymmOp.from_rotation_and_translation(op.rotation_matrix, op.translation_vector)
        for op in space_group.symmetry_ops
    ]
    ops = [op.as_xyz_str() for op in symmops]

    data = {
        "_symmetry_equiv_pos_site_id": [str(i) for i in range(1, len(ops) + 1)],
        "_symmetry_equiv_pos_as_xyz": ops,
    }
    loops = [["_symmetry_equiv_pos_site_id", "_symmetry_equiv_pos_as_xyz"]]
    symm_block = str(CifBlock(data, loops, "")).replace("data_\n", "")

    # A lambda replacement avoids backslash / \g<..> interpretation in symm_block.
    return _P1_SYMOP_LOOP_RE.sub(lambda _m: symm_block, cif_str)


def remove_atom_props_block(cif: str) -> str:
    """Remove the atom-type-properties loop that precedes the symmetry section."""
    pattern = re.compile(
        r"(data_[^\n]*\n)loop_[\s\S]*?(_symmetry_space_group_name_H-M)", re.MULTILINE
    )
    return re.sub(pattern, r"\1\2", cif)


def postprocess(cif: str, fname: str = "is_valid_paper") -> str:
    """Expand the declared space group's operators and drop the atom-props block.

    On any failure the CIF is returned with a leading ``# WARNING`` line (as in
    CrystaLLM), which callers can treat as a postprocess failure.
    """
    try:
        space_group_symbol = extract_space_group_symbol(cif)
        if space_group_symbol is not None and space_group_symbol != "P 1":
            cif = replace_symmetry_operators(cif, space_group_symbol)
        cif = remove_atom_props_block(cif)
    except Exception as e:
        cif = "# WARNING: could not post-process this CIF properly!\n" + cif
        print(f"error post-processing CIF '{fname}': {e}", file=sys.stderr)
    return cif


# ===========================================================================
# 2. The paper's four checks
#    (CrystaLLM crystallm/_metrics.py, MIT license; reproduced verbatim except
#     for the from_string->from_str compatibility aliased above)
# ===========================================================================

def extract_data_formula(cif_str: str):
    match = re.search(r"data_([A-Za-z0-9]+)\n", cif_str)
    if match:
        return match.group(1)


def bond_length_reasonableness_score(cif_str, tolerance=0.32, h_factor=2.5):
    """
    If a bond length is 30% shorter or longer than the sum of the atomic radii,
    the score is lower. Returns the fraction of bonds within tolerance.
    """
    structure = Structure.from_str(cif_str, fmt="cif")
    crystal_nn = CrystalNN()

    min_ratio = 1 - tolerance
    max_ratio = 1 + tolerance

    score = 0
    bond_count = 0
    for i, site in enumerate(structure):
        bonded_sites = crystal_nn.get_nn_info(structure, i)
        for connected_site_info in bonded_sites:
            j = connected_site_info['site_index']
            if i == j:  # skip if they're the same site
                continue
            connected_site = connected_site_info['site']
            bond_length = site.distance(connected_site)

            is_hydrogen_bond = "H" in [site.specie.symbol, connected_site.specie.symbol]

            electronegativity_diff = abs(site.specie.X - connected_site.specie.X)
            # Pauling: electronegativity difference >= 1.7 -> significant ionic
            # character (use ionic radii); otherwise covalent (atomic radii).
            if electronegativity_diff >= 1.7:
                if site.specie.X < connected_site.specie.X:
                    expected_length = site.specie.average_cationic_radius + connected_site.specie.average_anionic_radius
                else:
                    expected_length = site.specie.average_anionic_radius + connected_site.specie.average_cationic_radius
            else:
                expected_length = site.specie.atomic_radius + connected_site.specie.atomic_radius

            bond_ratio = bond_length / expected_length

            # penalize bonds that are too short or too long; looser for hydrogen
            if is_hydrogen_bond:
                if bond_ratio < h_factor:
                    score += 1
            else:
                if min_ratio < bond_ratio < max_ratio:
                    score += 1

            bond_count += 1

    normalized_score = score / bond_count
    return normalized_score


def is_space_group_consistent(cif_str):
    structure = Structure.from_str(cif_str, fmt="cif")
    parser = CifParser.from_string(cif_str)
    cif_data = parser.as_dict()

    stated_space_group = cif_data[list(cif_data.keys())[0]]['_symmetry_space_group_name_H-M']
    spacegroup_analyzer = SpacegroupAnalyzer(structure, symprec=0.1)
    detected_space_group = spacegroup_analyzer.get_space_group_symbol()

    return stated_space_group.strip() == detected_space_group.strip()


def is_formula_consistent(cif_str):
    parser = CifParser.from_string(cif_str)
    cif_data = parser.as_dict()

    formula_data = Composition(extract_data_formula(cif_str))
    formula_sum = Composition(cif_data[list(cif_data.keys())[0]]["_chemical_formula_sum"])
    formula_structural = Composition(cif_data[list(cif_data.keys())[0]]["_chemical_formula_structural"])

    return formula_data.reduced_formula == formula_sum.reduced_formula == formula_structural.reduced_formula


def is_atom_site_multiplicity_consistent(cif_str):
    parser = CifParser.from_string(cif_str)
    cif_data = parser.as_dict()

    formula_sum = cif_data[list(cif_data.keys())[0]]["_chemical_formula_sum"]
    expected_atoms = Composition(formula_sum).as_dict()

    actual_atoms = {}
    for key in cif_data:
        if "_atom_site_type_symbol" in cif_data[key] and "_atom_site_symmetry_multiplicity" in cif_data[key]:
            for atom_type, multiplicity in zip(cif_data[key]["_atom_site_type_symbol"],
                                               cif_data[key]["_atom_site_symmetry_multiplicity"]):
                if atom_type in actual_atoms:
                    actual_atoms[atom_type] += int(multiplicity)
                else:
                    actual_atoms[atom_type] = int(multiplicity)

    return expected_atoms == actual_atoms


# ===========================================================================
# 3. is_valid_paper: postprocess, then run the four checks in is_valid order
# ===========================================================================

# reason -> human-readable label (also defines the report order)
_REASONS = [
    ("valid",             "PASS (all four checks)"),
    ("formula",           "fail 1: formula consistency"),
    ("multiplicity",      "fail 2: atom-site multiplicity"),
    ("bond_length",       "fail 3: bond-length reasonableness"),
    ("space_group",       "fail 4: space-group consistency"),
    ("postprocess_error", "postprocess error (operators not expanded)"),
    ("error",             "error (unparseable / scorer raised)"),
]


def is_valid_paper(cif_str,
                   bond_length_acceptability_cutoff=1.0,
                   tolerance=0.32,
                   symprec=0.1,
                   do_postprocess=True,
                   return_reason=False,
                   return_score=False):
    """Validate a generated CIF with the paper's four checks (CrystaLLM Algorithm 1).

    Runs, short-circuiting in order: formula consistency, atom-site
    multiplicity, bond-length reasonableness (fraction of bonds within
    +/-``tolerance`` must be >= ``bond_length_acceptability_cutoff``), and
    space-group consistency.

    By default the CIF is first sanitized and POST-PROCESSED -- the declared
    space group's symmetry operators replace the placeholder P1 identity
    operator -- because checks 3 and 4 are only meaningful on the expanded
    structure. Pass ``do_postprocess=False`` if ``cif_str`` is already expanded.

    Parameters mirror the reference defaults (``bond_length_acceptability_cutoff=1.0``
    means every bond must be within tolerance; ``tolerance=0.32``; ``symprec=0.1``).

    Returns
    -------
    By default ``bool``. With ``return_reason=True`` -> ``(bool, reason)``; with
    ``return_score=True`` -> ``(bool, score)``; with both -> ``(bool, reason, score)``.
    ``reason`` is one of 'valid', 'formula', 'multiplicity', 'bond_length',
    'space_group', 'postprocess_error', 'error'. ``score`` is the raw
    ``bond_length_reasonableness_score`` (a fraction in [0, 1]) of the
    post-processed structure, or ``None`` if it could not be built/scored. The
    score is computed independently of the verdict, so it is present even for
    structures that fail the formula or multiplicity checks.
    """
    def _out(ok, reason, score):
        if return_reason and return_score:
            return (ok, reason, score)
        if return_reason:
            return (ok, reason)
        if return_score:
            return (ok, score)
        return ok

    # -- prepare the CIF (sanitize + expand operators) -----------------------
    try:
        cif = sanitize_cif_text(cif_str) if do_postprocess else cif_str
        if do_postprocess:
            cif = postprocess(cif, "is_valid_paper")
            if cif.lstrip().startswith("# WARNING"):
                return _out(False, "postprocess_error", None)
    except Exception:
        return _out(False, "postprocess_error", None)

    # -- bond-length score: computed ONCE, independent of the pass/fail verdict,
    #    so every buildable structure gets a score (None if pymatgen cannot build
    #    or score it -- e.g. occupancy > 1). This does NOT change any verdict: the
    #    checks below are still evaluated in is_valid order, and a structure whose
    #    score could not be computed is still classified 'error' at the
    #    bond-length stage (after formula/multiplicity), exactly as before.
    score = None
    score_error = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score = bond_length_reasonableness_score(cif, tolerance=tolerance)
    except Exception:
        score_error = True

    # -- verdict: the four checks in is_valid order (outcomes unchanged) ------
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # silence noisy pymatgen CIF warnings
            if not is_formula_consistent(cif):
                return _out(False, "formula", score)
            if not is_atom_site_multiplicity_consistent(cif):
                return _out(False, "multiplicity", score)
            if score_error:                       # bond-length stage raised
                return _out(False, "error", score)
            if score < bond_length_acceptability_cutoff:
                return _out(False, "bond_length", score)
            if not is_space_group_consistent(cif):
                return _out(False, "space_group", score)
    except Exception:
        # unparseable structure, missing radii, zero bonds, etc. -> invalid
        return _out(False, "error", score)

    return _out(True, "valid", score)


# ===========================================================================
# 4. Calling code
# ===========================================================================

def _iter_jsonl(path, cif_field, id_field):
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cif = rec.get(cif_field)
            if not cif:
                continue
            yield (rec.get(id_field) or f"line{lineno}"), cif


def _count_records(path, cif_field, id_field):
    """Count the records _iter_jsonl will yield, so the bar can show a total/ETA."""
    return sum(1 for _ in _iter_jsonl(path, cif_field, id_field))


def _fmt_time(s):
    s = int(max(s, 0)); h, r = divmod(s, 3600); m, sec = divmod(r, 60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


class _SimpleBar:
    """Minimal single-line progress bar (fallback when tqdm is not installed).

    Renders to stderr so stdout stays clean for the final summary. Supports the
    same .update(k)/.close() interface as tqdm.
    """
    def __init__(self, total=None, desc="", min_interval=0.3, width=30):
        self.total = total; self.desc = desc
        self.min_interval = min_interval; self.width = width
        self.n = 0; self.start = time.time(); self.last = 0.0

    def update(self, k=1):
        self.n += k
        now = time.time()
        if now - self.last >= self.min_interval:
            self._render(); self.last = now

    def close(self):
        self._render(final=True)

    def _render(self, final=False):
        elapsed = time.time() - self.start
        rate = self.n / elapsed if elapsed > 0 else 0.0
        if self.total:
            frac = self.n / self.total if self.total else 0.0
            filled = int(self.width * frac)
            bar = "#" * filled + "-" * (self.width - filled)
            eta = (self.total - self.n) / rate if rate > 0 else 0.0
            msg = (f"\r{self.desc} |{bar}| {self.n}/{self.total} {100 * frac:5.1f}% "
                   f"[{_fmt_time(elapsed)}<{_fmt_time(eta)}, {rate:4.1f} cif/s]")
        else:
            msg = f"\r{self.desc} {self.n} [{_fmt_time(elapsed)}, {rate:4.1f} cif/s]"
        sys.stderr.write(msg); sys.stderr.flush()
        if final:
            sys.stderr.write("\n"); sys.stderr.flush()


def _make_bar(total=None, desc="validating"):
    """Return a tqdm bar if tqdm is available, else the built-in _SimpleBar."""
    try:
        from tqdm import tqdm
        return tqdm(total=total, desc=desc, unit="cif")
    except Exception:
        return _SimpleBar(total=total, desc=desc)


def main():
    ap = argparse.ArgumentParser(
        description="Validate generated CIFs with the paper's 4 checks "
                    "(CrystaLLM is_valid), run after postprocess.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--jsonl", help="JSONL of generated CIFs (one record per line).")
    ap.add_argument("--cif", help="Validate a single .cif file instead of a JSONL.")
    ap.add_argument("--cif-field", default="cif", help="JSONL field holding the CIF text.")
    ap.add_argument("--id-field", default="material_id", help="JSONL field holding the id.")
    ap.add_argument("--cutoff", type=float, default=1.0,
                    help="bond_length_acceptability_cutoff (1.0 = every bond must pass).")
    ap.add_argument("--tolerance", type=float, default=0.32,
                    help="bond-length tolerance (fraction) around the expected length.")
    ap.add_argument("--no-postprocess", action="store_true",
                    help="Assume CIFs are already postprocessed (do NOT expand operators).")
    ap.add_argument("--limit", type=int, default=None, help="Validate only the first N records.")
    ap.add_argument("--log", default="is_valid_paper_log.csv",
                    help="CSV of per-record 'material_id,reason,bond_length_score' "
                         "(default: is_valid_paper_log.csv; pass --log '' to disable).")
    args = ap.parse_args()

    do_pp = not args.no_postprocess

    # -- single CIF mode -----------------------------------------------------
    if args.cif:
        with open(args.cif) as f:
            cif = f.read()
        ok, reason, score = is_valid_paper(cif, bond_length_acceptability_cutoff=args.cutoff,
                                           tolerance=args.tolerance, do_postprocess=do_pp,
                                           return_reason=True, return_score=True)
        score_str = "n/a" if score is None else f"{score:.4f}"
        print(f"{args.cif}: {'VALID' if ok else 'INVALID'}  "
              f"(reason={reason}, bond_length_score={score_str})")
        sys.exit(0 if ok else 1)

    if not args.jsonl:
        ap.error("provide --jsonl <file> (or --cif <file> for a single structure)")

    # -- JSONL batch mode ----------------------------------------------------
    counts = Counter()
    logf = open(args.log, "w") if args.log else None
    if logf:
        logf.write("material_id,reason,bond_length_score\n")

    # count records up front so the progress bar can show total + percent + ETA
    total = _count_records(args.jsonl, args.cif_field, args.id_field)
    if args.limit:
        total = min(total, args.limit)

    bar = _make_bar(total=total, desc="validating CIFs")
    n = 0
    try:
        for mid, cif in _iter_jsonl(args.jsonl, args.cif_field, args.id_field):
            ok, reason, score = is_valid_paper(cif, bond_length_acceptability_cutoff=args.cutoff,
                                               tolerance=args.tolerance, do_postprocess=do_pp,
                                               return_reason=True, return_score=True)
            counts[reason] += 1
            n += 1
            if logf:
                score_str = "" if score is None else f"{score:.6f}"
                logf.write(f"{mid},{reason},{score_str}\n")
            bar.update(1)
            if args.limit and n >= args.limit:
                break
    finally:
        bar.close()
        if logf:
            logf.close()

    if n == 0:
        print(f"No CIF records found in {args.jsonl} (field '{args.cif_field}').")
        sys.exit(1)

    valid = counts["valid"]
    print(f"\nis_valid_paper over {n} CIFs from {args.jsonl}"
          f"  (bond-length cutoff={args.cutoff}, tolerance={args.tolerance},"
          f" postprocess={'on' if do_pp else 'off'})")
    print("=" * 64)
    for key, label in _REASONS:
        if counts[key]:
            print(f"  {label:44s} {counts[key]:6d}  {100 * counts[key] / n:5.1f}%")
    print("-" * 64)
    print(f"  PASSING RATE: {valid}/{n} = {100 * valid / n:.1f}%")
    if args.log:
        print(f"  per-record verdicts written to: {args.log}")


if __name__ == "__main__":
    main()

