"""
cif2jsonl.py
============
Convert model-generated CIFs into a single JSONL file that
``dataset_mp_generated.py`` can consume to build a PyG dataset for ChemGNN.

Two input modes (choose exactly one):

  * FOLDER mode  (--cif-dir DIR):   every ``*.cif`` file in DIR.
                 material_id = "<id_prefix>-<filename_stem>".

  * JSONL  mode  (--cif-jsonl FILE): a ``*_cifs.jsonl`` produced by the
                 generation sweep, where each line is
                 ``{"material_id": ..., "cif": "data_...<|end_of_cif|>"}``.
                 The CIF text is taken from each record's ``cif`` field and the
                 record's ``material_id`` is CARRIED THROUGH UNCHANGED, so ids
                 stay e.g. ``Ba2Co2Si2O8_sample_98`` and downstream steps keep
                 working (deltaE_ref parses the composition as the leading
                 token before ``_``; get_info joins predictions back to the CIF
                 jsonl by exact material_id).

For each CIF the pipeline is identical in both modes:

    step a  _sanitize_cif_text(...)           -> strip CrystaLLM markers
    step b  postprocess(cif_str, name)         -> fix symmetry ops / strip props
    step c  is_sensible(...) gate +            -> pymatgen Structure
            Structure.from_str(cif, "cif")
    step d  Structure -> POSCAR string         -> VASP5, ase.io.vasp-readable
    step e  write one JSON object per line     -> <out_dir>/<out_name>

Output schema (matches what dataset_mp_generated.py documents and reads):

    material_id, formula_pretty, poscar,
    formation_energy_per_atom (null), energy_above_hull (null),
    n_sites, crystal_system, space_group, space_group_number

Only ``poscar``, ``material_id`` and ``formula_pretty`` are strictly required by
the consumer; the energy fields are intentionally null.

Usage:
    # folder of .cif files (original behavior)
    python cif2jsonl.py --cif-dir ./cif_out --out-name generated_cifs.jsonl

    # a *_cifs.jsonl from the sweep (new); writes generated_poscar.jsonl beside it
    python cif2jsonl.py --cif-jsonl ./cif_out/T0.8_k50_p0.90_rp1.05/BaCoSiO4_cifs.jsonl \
        --out-name generated_poscar.jsonl
"""

import os
import re
import glob
import json
import warnings
import argparse

from pymatgen.core import Structure, Composition
from pymatgen.io.vasp import Poscar
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# The project's utilities (postprocess + is_sensible + space-group symbol reader)
# live in utils.py.
from utils import postprocess, is_sensible, extract_space_group_symbol


# CrystaLLM emits special generation markers (e.g. an end-of-sequence token)
# that are NOT valid CIF and that postprocess does not strip. If left in, the
# stray token gets folded into the final loop_ and pymatgen fails with
# "len(items)=... is not a multiple of n=...". Truncate at known end markers
# and remove any residual <|...|> special tokens before parsing.
_CIF_END_MARKERS = ("<|end_of_cif|>", "<|endoftext|>")
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]*\|>")


def _sanitize_cif_text(text: str) -> str:
    """Strip CrystaLLM generation artifacts from raw CIF text.

    - Drop everything from the first end-of-sequence marker onward (anything
      the model emitted after it is not part of the structure).
    - Remove any remaining ``<|...|>`` special tokens.
    """
    for marker in _CIF_END_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
    text = _SPECIAL_TOKEN_RE.sub("", text)
    return text.strip() + "\n"


def _structure_to_poscar(structure: Structure) -> str:
    """Return a VASP5 POSCAR string (ase.io.vasp.read_vasp-compatible).

    Prefer Structure.to(fmt="poscar"); fall back to Poscar for older/newer
    pymatgen (get_string was renamed to get_str)."""
    try:
        s = structure.to(fmt="poscar")
        if isinstance(s, str) and s.strip():
            return s
    except Exception:
        pass
    poscar = Poscar(structure)
    return poscar.get_str() if hasattr(poscar, "get_str") else poscar.get_string()


def _symmetry_metadata(structure: Structure):
    """Best-effort (crystal_system, space_group_symbol, space_group_number).

    Returns (None, None, None) if symmetry analysis is unavailable/fails — these
    fields are metadata only and are not required by the consumer."""
    try:
        sga = SpacegroupAnalyzer(structure)
        return (sga.get_crystal_system(),
                sga.get_space_group_symbol(),
                sga.get_space_group_number())
    except Exception:
        return (None, None, None)


def _norm_sg(symbol: str) -> str:
    """Normalize a space-group symbol for P1 comparison ('P 1' -> 'P1')."""
    return (symbol or "").replace(" ", "").upper()


def _count_symmetry_ops(cif_str: str) -> int:
    """Count entries in the CIF's ``_symmetry_equiv_pos_as_xyz`` loop.

    Must be read from the POST-``postprocess`` CIF: ``postprocess`` expands a
    declared (non-P1) space group into its full list of operators, so a
    correctly handled structure shows that space group's full multiplicity here,
    while a genuine P1 structure shows a single identity operator. Returns 0 if
    no symmetry-operator loop is present (e.g. a CIF ``postprocess`` could not
    fix, which prepends a warning header instead of the operator loop).

    The loop looks like::

        loop_
        _symmetry_equiv_pos_site_id
        _symmetry_equiv_pos_as_xyz
          1  'x, y, z'
          2  '-x, -y, -z'
          ...

    one data line per operator, so the operator count is simply the number of
    data lines after the ``_symmetry_equiv_pos_as_xyz`` header, up to the blank
    line / next tag / next loop that terminates the loop.
    """
    lines = cif_str.splitlines()
    xyz_idx = None
    for i, ln in enumerate(lines):
        if ln.strip() == "_symmetry_equiv_pos_as_xyz":
            xyz_idx = i
            break
    if xyz_idx is None:
        return 0
    count = 0
    for ln in lines[xyz_idx + 1:]:
        s = ln.strip()
        # blank line, a new CIF tag, a new loop_, a new data_ block, or a comment
        # all terminate the operator loop.
        if not s or s.startswith(("_", "loop_", "data_", "#")):
            break
        count += 1
    return count


def _check_stoichiometry(structure, material_id, processed_cif):
    """Composition-validity gate, with diagnostics for logging.

    Returns ``(reason, info)``:
      * ``reason`` is ``'stoichiometry_mismatch'`` when the parsed structure's
        reduced composition disagrees with the composition encoded in
        ``material_id`` (else ``None``);
      * ``info`` is a diagnostic dict describing the dropped structure (only
        populated on a mismatch, else ``None``).

    The material_id's leading token is the intended composition
    (e.g. 'Ba9Co9Si9O36_sample_5' -> 'Ba9Co9Si9O36'). If the parsed structure
    reduces to a DIFFERENT formula (e.g. overlapping atoms merged so the O count
    is wrong), the structure no longer represents the material_id it carries,
    and its downstream deltaE_ref -- whose hull reference is taken from the
    material_id -- would be meaningless. Comparing REDUCED compositions makes a
    legitimate primitive-cell reduction (same formula, fewer atoms) pass while
    genuine stoichiometry errors fail. No-op (returns ``(None, None)``) if the
    leading token isn't a valid formula (e.g. folder-mode ids), so those
    structures are never judged.

    On a mismatch, ``info`` records the declared space-group symbol and the
    operator count read from ``processed_cif`` (NOT the raw CIF) so a large drop
    can be triaged. The two fields separate a real symmetry bug from genuine
    off-stoichiometry output:
      * ``declared=P1  | ops=1``  -> genuine P1 structure (expected; NOT a bug),
      * ``declared!=P1 | ops=1``  -> symmetry-expansion bug (ops NOT applied),
      * ``declared!=P1 | ops>1``  -> real symmetry, genuine stoichiometry mismatch.
    """
    lead = material_id.split("_", 1)[0]
    try:
        expected = Composition(lead)
    except Exception:
        return None, None
    if structure.composition.reduced_composition == expected.reduced_composition:
        return None, None

    # Mismatch: build the diagnostic record. The operator count is read from the
    # POST-postprocess CIF -- that is the whole point of the check (a declared
    # non-P1 structure should show its full operator count here).
    try:
        declared = extract_space_group_symbol(processed_cif)
    except Exception:
        declared = "unknown"
    ops = _count_symmetry_ops(processed_cif)
    info = {
        "material_id": material_id,
        "declared": declared,                 # e.g. "P 1", "P4/mmm", "unknown"
        "ops": ops,                           # operator count in processed_cif
        "is_p1": ops == 1,                    # identity-only operator set?
        "expected": expected.reduced_formula,             # from material_id
        "parsed": structure.composition.reduced_formula,  # from parsed structure
    }
    return "stoichiometry_mismatch", info


def _cif_text_to_record(cif_str: str, material_id: str, postprocess_name: str,
                        check_stoichiometry: bool = False, stoich_log=None):
    """Process one CIF string into an output record dict.

    Returns
    -------
    (record_dict, None)  on success, or
    (None, reason_str)   if the structure is filtered out / unparseable.

    ``postprocess_name`` is the name passed to ``postprocess`` (the real .cif
    filename in folder mode; a synthesized ``<material_id>.cif`` in jsonl mode).

    ``stoich_log``, when a list is passed, collects a diagnostic dict for every
    structure dropped by the stoichiometry gate (see ``_check_stoichiometry``),
    so the caller can write a per-structure log of the drops.

    pymatgen emits many UserWarnings while parsing imperfect model-generated
    CIFs (incorrect stoichiometry, coordinate rounding, occupancy > 1, ...).
    These are expected for generative outputs and are silenced here. Structures
    that genuinely cannot be built still raise (counted as 'parse_error'), and
    -- when ``check_stoichiometry`` is on -- structures that parse into a
    different composition than their material_id are dropped as
    'stoichiometry_mismatch' rather than passed through with a wrong formula.
    """
    # step a: strip generation markers (e.g. <|end_of_cif|>).
    cif_str = _sanitize_cif_text(cif_str)

    # step b: fix symmetry operators / strip atom-props block.
    processed_cif = postprocess(cif_str, postprocess_name)

    # Silence pymatgen's CIF-quality warnings for the parsing/symmetry work
    # below (surgically -- only around these calls, so other warnings are kept).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # step c: is_sensible gate + parse to a pymatgen Structure.
        try:
            if not is_sensible(processed_cif):
                return None, "not_sensible"
            structure = Structure.from_str(processed_cif, fmt="cif")
        except Exception:
            return None, "parse_error"

        # step c2: reject structures whose parsed composition disagrees with the
        # material_id (see _check_stoichiometry). This is the one "warning" that
        # flags a real problem, so we drop those rows instead of only hiding it.
        # On a mismatch we also record a diagnostic (declared space group +
        # operator count from the post-postprocess CIF) into stoich_log, so the
        # caller can log every dropped structure and separate genuine
        # off-stoichiometry output from a symmetry-expansion bug.
        if check_stoichiometry:
            reason, info = _check_stoichiometry(structure, material_id, processed_cif)
            if reason is not None:
                if stoich_log is not None and info is not None:
                    stoich_log.append(info)
                return None, reason

        # step d: Structure -> POSCAR string (ASE-readable VASP5).
        try:
            poscar = _structure_to_poscar(structure)
            if not poscar.strip():
                raise ValueError("empty POSCAR")
        except Exception:
            return None, "poscar_error"

        crystal_system, space_group, space_group_number = _symmetry_metadata(structure)

    record = {
        "material_id": material_id,
        "formula_pretty": structure.composition.reduced_formula,
        "poscar": poscar,
        # Generated structures carry no target -> nulls (no y is built).
        "formation_energy_per_atom": None,
        "energy_above_hull": None,
        "n_sites": len(structure),
        "crystal_system": crystal_system,
        "space_group": space_group,
        "space_group_number": space_group_number,
    }
    return record, None


def _iter_folder_cifs(cif_dir: str, id_prefix: str):
    """Yield (cif_str, material_id, postprocess_name) for each *.cif in a folder.

    Yields ('', None, 'read_error') as a sentinel when a file cannot be read.
    """
    cif_paths = sorted(glob.glob(os.path.join(cif_dir, "*.cif")))
    if not cif_paths:
        raise FileNotFoundError(f"No .cif files found in {cif_dir}")
    for cif_path in cif_paths:
        fname = os.path.basename(cif_path)
        stem = os.path.splitext(fname)[0]
        try:
            with open(cif_path, "r") as in_f:
                cif_str = in_f.read()
        except Exception:
            yield "", None, "read_error"
            continue
        yield cif_str, f"{id_prefix}-{stem}", fname


def _iter_jsonl_cifs(cif_jsonl: str, cif_field: str, id_field: str, id_prefix: str):
    """Yield (cif_str, material_id, postprocess_name) for each record in a jsonl.

    The record's ``material_id`` is preserved verbatim (fallback to
    ``<id_prefix>-<lineno>`` only if the field is absent). Yields sentinels
    ('', None, reason) for malformed lines / missing CIF field.
    """
    if not os.path.isfile(cif_jsonl):
        raise FileNotFoundError(f"CIF jsonl file does not exist: {cif_jsonl}")
    with open(cif_jsonl, "r") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                yield "", None, "json_error"
                continue
            cif_str = rec.get(cif_field)
            if not cif_str:
                yield "", None, f"missing_field:{cif_field}"
                continue
            material_id = rec.get(id_field) or f"{id_prefix}-{lineno}"
            yield cif_str, material_id, f"{material_id}.cif"


def _write_stoichiometry_log(log_path: str, entries: list, source: str):
    """Write a per-structure log of everything dropped by the stoichiometry gate.

    ``entries`` is the list of diagnostic dicts collected by
    ``_check_stoichiometry`` (via the ``stoich_log`` passed into
    ``_cif_text_to_record``). Each dropped structure gets one line:

        material_id | declared | ops | P1 | expected -> parsed

    A breakdown at the top separates a genuine large drop (real off-stoichiometry
    generation, or genuine P1 cells) from a symmetry-expansion BUG (a structure
    declares a non-P1 space group yet its post-postprocess CIF carries only the
    single identity operator). Also prints a one-line summary to stdout.
    """
    genuine_p1 = sum(1 for e in entries
                     if e["ops"] == 1 and _norm_sg(e["declared"]) == "P1")
    bug_like = sum(1 for e in entries
                   if e["ops"] == 1 and _norm_sg(e["declared"]) != "P1")
    real_sym = sum(1 for e in entries if e["ops"] > 1)
    no_loop = sum(1 for e in entries if e["ops"] == 0)

    with open(log_path, "w") as f:
        f.write("# stoichiometry_check_log.txt\n")
        f.write(f"# source: {source}\n")
        f.write("# Structures DROPPED by the stoichiometry gate "
                "(parsed reduced composition != material_id composition).\n")
        f.write("# 'ops' = number of symmetry operators in the POST-postprocess CIF.\n")
        f.write("#   declared=P1  & ops=1  -> genuine P1 structure (expected; NOT a code bug)\n")
        f.write("#   declared!=P1 & ops=1  -> symmetry-expansion BUG (operators were NOT applied)\n")
        f.write("#   declared!=P1 & ops>1  -> real symmetry, genuine stoichiometry mismatch\n")
        f.write("#   ops=0                 -> no symmetry loop (unparseable / postprocess failed)\n")
        f.write("#\n")
        f.write(f"# total dropped                     : {len(entries)}\n")
        f.write(f"#   genuine P1  (declared=P1, ops=1) : {genuine_p1}\n")
        f.write(f"#   BUG-LIKE (declared!=P1, ops=1)   : {bug_like}\n")
        f.write(f"#   genuine non-P1 (ops>1)           : {real_sym}\n")
        f.write(f"#   no symmetry loop (ops=0)         : {no_loop}\n")
        f.write("#\n")
        f.write("# material_id | declared | ops | P1 | expected -> parsed\n")
        for e in entries:
            p1 = "yes" if e["ops"] == 1 else ("no" if e["ops"] > 1 else "?")
            f.write(f'{e["material_id"]} | {e["declared"]} | {e["ops"]} | {p1} | '
                    f'{e["expected"]} -> {e["parsed"]}\n')

    print(f"  stoichiometry log : {os.path.abspath(log_path)}")
    print(f"      dropped={len(entries)}  genuine-P1={genuine_p1}  "
          f"BUG-LIKE={bug_like}  non-P1={real_sym}  no-loop={no_loop}")


def cif2jsonl(cif_dir: str = None,
              cif_jsonl: str = None,
              out_name: str = "generated_cifs.jsonl",
              out_dir: str = None,
              id_prefix: str = "generated",
              cif_field: str = "cif",
              id_field: str = "material_id",
              check_stoichiometry: bool = False) -> str:
    """Convert CIFs (folder of .cif OR a *_cifs.jsonl) to one POSCAR JSONL.

    Provide EXACTLY ONE of ``cif_dir`` (folder mode) or ``cif_jsonl`` (jsonl
    mode). See module docstring for the schema and id-handling differences.

    Parameters
    ----------
    cif_dir : str
        Folder of ``.cif`` files (folder mode).
    cif_jsonl : str
        Path to a ``*_cifs.jsonl`` with ``{material_id, cif}`` records (jsonl mode).
    out_name : str
        Output JSONL filename (default ``generated_cifs.jsonl``).
    out_dir : str
        Directory to write the output into. Defaults to ``cif_dir`` (folder
        mode) or the directory containing ``cif_jsonl`` (jsonl mode).
    id_prefix : str
        Prefix for material_id in FOLDER mode; only a fallback in jsonl mode.
    cif_field, id_field : str
        JSONL record keys for the CIF text and material_id (jsonl mode).

    Returns
    -------
    str : absolute path to the written JSONL file.
    """
    if (cif_dir is None) == (cif_jsonl is None):
        raise ValueError("Provide exactly one of cif_dir (folder mode) or "
                         "cif_jsonl (jsonl mode).")

    if cif_jsonl is not None:
        mode = "jsonl"
        source = os.path.abspath(cif_jsonl)
        base_dir = out_dir or os.path.dirname(source)
        record_iter = _iter_jsonl_cifs(cif_jsonl, cif_field, id_field, id_prefix)
    else:
        if not os.path.isdir(cif_dir):
            raise FileNotFoundError(f"CIF folder does not exist: {cif_dir}")
        mode = "folder"
        source = os.path.abspath(cif_dir)
        base_dir = out_dir or cif_dir
        record_iter = _iter_folder_cifs(cif_dir, id_prefix)

    os.makedirs(base_dir, exist_ok=True)
    out_path = os.path.join(base_dir, out_name)

    n_seen = 0
    n_written = 0
    n_skipped = 0
    skip_reasons: dict = {}
    # Diagnostics for every structure dropped by the stoichiometry gate (only
    # filled when check_stoichiometry is on); written to stoichiometry_check_log.txt.
    stoich_log: list = []

    def _skip(reason: str):
        nonlocal n_skipped
        n_skipped += 1
        skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

    with open(out_path, "w") as out_f:
        for cif_str, material_id, postprocess_name in record_iter:
            n_seen += 1
            # sentinel for read/parse errors surfaced by the iterators
            if material_id is None:
                _skip(postprocess_name)
                continue
            record, reason = _cif_text_to_record(cif_str, material_id, postprocess_name,
                                                 check_stoichiometry=check_stoichiometry,
                                                 stoich_log=stoich_log)
            if record is None:
                _skip(reason)
                continue
            out_f.write(json.dumps(record) + "\n")   # JSONL: one object per line
            n_written += 1

    print(f"\ncif2jsonl summary ({mode} mode)")
    print(f"  source        : {source}")
    print(f"  CIFs seen     : {n_seen}")
    print(f"  records written: {n_written}")
    print(f"  skipped       : {n_skipped}")
    for reason, count in sorted(skip_reasons.items(), key=lambda kv: -kv[1]):
        print(f"      {count:>5}  {reason}")
    print(f"  output (JSONL): {os.path.abspath(out_path)}")

    # When the stoichiometry gate ran, log every dropped structure into the SAME
    # directory as the output, so a large drop can be inspected / debugged
    # (genuine off-stoichiometry vs. a symmetry-expansion bug). Written even when
    # zero were dropped, so the file confirms the gate ran on this folder.
    if check_stoichiometry:
        _write_stoichiometry_log(os.path.join(base_dir, "stoichiometry_check_log.txt"),
                                 stoich_log, source)

    return os.path.abspath(out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert generated CIFs (a folder of .cif files OR a "
                    "*_cifs.jsonl) into a POSCAR JSONL consumable by "
                    "dataset_mp_generated.py.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--cif-dir", default=None,
                     help="Folder with .cif files (folder mode).")
    src.add_argument("--cif-jsonl", default=None,
                     help="A *_cifs.jsonl file of {material_id, cif} records "
                          "(jsonl mode; material_id is preserved verbatim).")
    parser.add_argument("--out-name", default="generated_cifs.jsonl",
                        help="Output JSONL filename (default generated_cifs.jsonl)")
    parser.add_argument("--out-dir", default=None,
                        help="Directory to write the output into (default: the "
                             "input folder, or the jsonl's directory).")
    parser.add_argument("--id-prefix", default="generated",
                        help="material_id prefix in folder mode; jsonl fallback only "
                             "(default 'generated')")
    parser.add_argument("--cif-field", default="cif",
                        help="JSONL key holding the CIF text (jsonl mode, default 'cif')")
    parser.add_argument("--id-field", default="material_id",
                        help="JSONL key holding the material_id (jsonl mode, "
                             "default 'material_id')")
    parser.add_argument("--check-stoichiometry", action="store_true",
                        help="Drop structures whose parsed composition disagrees "
                             "with their material_id (counted as "
                             "'stoichiometry_mismatch'). OFF by default: pymatgen "
                             "often reconstructs a different composition from these "
                             "generated CIFs, so this can reject most structures.")
    args = parser.parse_args()

    cif2jsonl(cif_dir=args.cif_dir,
              cif_jsonl=args.cif_jsonl,
              out_name=args.out_name,
              out_dir=args.out_dir,
              id_prefix=args.id_prefix,
              cif_field=args.cif_field,
              id_field=args.id_field,
              check_stoichiometry=args.check_stoichiometry)
