#!/usr/bin/env python3
"""
compare_to_prototype.py — turn the Cu-substituted candidate run into a real RECOVERY
test instead of a validity count.

WHY THIS EXISTS
---------------
The pilot could be scored with `calculate_cif_similarity.py` because each anchor had a
same-composition Materials Project ground state to match against. The five candidates
(CeCo4Cu, CeFe4Cu, Ce2Co16Cu, CeCo11Cu, CeFe11Cu) have no such reference, so the earlier
plan read only `is_valid` pass rates and the declared space-group histogram. That measures
whether the model emitted a well-formed crystal — not whether it put the composition into
the structure type we asked about.

But "no same-composition reference" does not mean "no structural comparison". For a
recovery run the right reference is the PARENT PROTOTYPE at the candidate's own
stoichiometry, built by `build_prototype_templates.py`:

    CeCo4Cu    -> CaCu5-type   "CeCo5"    P6/mmm
    CeFe4Cu    -> CaCu5-type   "CeFe5"    P6/mmm
    Ce2Co16Cu  -> Th2Zn17-type "Ce2Co17"  R-3m    AND  Th2Ni17-type  P6_3/mmc
    CeCo11Cu   -> ThMn12-type  "CeCo12"   I4/mmm
    CeFe11Cu   -> ThMn12-type  "CeFe12"   I4/mmm

TWO COMPARISON MODES (both reported; they answer different questions)
---------------------------------------------------------------------
  unsub      PRIMARY. Un-substitute the generated structure — map the substituent species
             (Cu) back to the host metal (Co or Fe) — and then run the STOCK
             StructureMatcher with its default SpeciesComparator against the template.
             Because the chemistry now matches the template exactly, this yields a real
             RMS on the same footing as the pilot's numbers, and `primitive_cell=True`
             collapses an ordered Cu supercell back onto the parent cell automatically.
             Read this as the recovery verdict.

  framework  SECONDARY. `StructureMatcher(comparator=FrameworkComparator())` on the
             UNMODIFIED structure: species-blind, so it asks only "is this the same
             topology/geometry?".
             *** This comparator is permissive: being species-blind it also treats Ce and
             Co as interchangeable, so a Ce/Co-scrambled cell can pass. NEVER report a
             framework match rate on its own — it is a corroborator for `unsub`, and it is
             informative mainly where `unsub` fails. It also cannot see through an ordered
             Cu superstructure (primitive reduction is species-aware and will not fold a
             Cu-decorated supercell), so framework rates read LOWER than unsub rates for
             ordered cells. Both effects are expected; the summary repeats this warning.

WHAT IS AND IS NOT CLAIMED
--------------------------
A match here means the generated cell reproduces a known prototype's geometry. It is NOT
a stability claim and NOT a discovery. These remain candidate structures pending the
ChemGNN dE-above-hull screen.

INPUTS
------
  --jsonl        candidates_out/<F>_cifs.jsonl from generate_structures.py.
                 One record per line: {"material_id": "<cellcomp>_sample_<k>", "cif": ...}
                 The cell composition in `material_id` is the ONLY place Z survives — the
                 individual CIF filenames carry the reduced formula, so Z is read here.
  --template-dir the per-composition folder from build_prototype_templates.py
                 (or --template-root, and the composition folder is appended).
  --verdicts     candidates_out/<F>_verdicts.csv from is_valid_paper.py (optional). When
                 given, only rows with reason == "valid" are compared; the rest are
                 recorded with note "skipped_invalid". Pass --include-invalid to compare
                 everything (the summary then reports both populations).

OUTPUTS (next to the JSONL unless --out-dir)
--------------------------------------------
  <F>_prototype_match.csv     one row per (structure, template, mode)
  <F>_prototype_summary.txt   match fraction, RMS distribution and the space groups of
                              the matched subset, broken out by Z and by template

  *** DO NOT OPEN THESE IN EXCEL AND SAVE. *** Excel rewrites values on save. To keep it
  from mangling this file the flag columns are written as text tokens (MATCH/NO_MATCH,
  PASS/FAIL/NA) rather than booleans, but ratio-like strings and floats are still at risk.
  Read them with pandas/csv.

EXAMPLES
--------
    # one composition
    python compare_to_prototype.py \
        --jsonl candidates_out/CeCo4Cu_cifs.jsonl \
        --template-root ./cif_prototype \
        --verdicts candidates_out/CeCo4Cu_verdicts.csv

    # explicit substitution map, compare every structure including invalid ones
    python compare_to_prototype.py --jsonl candidates_out/CeFe11Cu_cifs.jsonl \
        --template-root ./cif_prototype --unsubstitute Cu:Fe --include-invalid
"""

import os

# Pin BLAS to one thread per process BEFORE numpy/pymatgen load: we parallelize with
# processes, so threaded BLAS would oversubscribe the node (same as
# calculate_cif_similarity.py).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import re
import sys
import csv
import json
import math
import argparse
import statistics
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

# StructureMatcher tolerances — identical to calculate_cif_similarity.py and to the
# pilot, so the candidate RMS numbers sit on the same scale as the pilot's.
LTOL      = 0.2
STOL      = 0.3
ANGLE_TOL = 5.0
SYMPREC   = 0.1     # SpacegroupAnalyzer, matches is_valid_paper.py

MODES = ("unsub", "framework")

# Declared space group as written in the CIF (free — no symmetry analysis needed).
_SG_RE = re.compile(
    r"_(?:symmetry_space_group_name_H-M|space_group_name_H-M_alt)\s+"
    r"['\"]?\s*([^'\"\n]+?)\s*['\"]?\s*$",
    re.MULTILINE | re.IGNORECASE,
)

# Worker-process globals, populated by _worker_init.
_W_TEMPLATES = None    # list of dicts: tag, struct, target_formula, host, species
_W_OPTS      = None    # dict: modes, unsub_map, attempt_supercell, formula, scripts_dir
_W_PARSE     = None    # calculate_cif_similarity.parse_structure, imported per worker


# ---------------------------------------------------------------------------
# Small helpers (no pymatgen needed)
# ---------------------------------------------------------------------------

def declared_sg(cif_text):
    """Space-group symbol as declared in the CIF text, or '' if absent."""
    m = _SG_RE.search(cif_text or "")
    if not m:
        return ""
    sym = m.group(1).strip()
    return sym if sym and sym.lower() not in ("?", ".") else ""


def split_material_id(material_id):
    """
    'Ce2Co8Cu2_sample_17' -> ('Ce2Co8Cu2', 17).
    Returns (cellcomp, sample_index); either may be None if unparseable.
    """
    if not material_id:
        return None, None
    if "_sample_" in material_id:
        head, _, tail = material_id.rpartition("_sample_")
        try:
            return head, int(tail)
        except ValueError:
            return head, None
    # tolerate the '<F>_sample<k>' spelling used by the individual CIF filenames
    m = re.match(r"^(.*?)_sample(\d+)$", material_id)
    if m:
        return m.group(1), int(m.group(2))
    return material_id, None


def load_verdicts(path):
    """
    is_valid_paper.py's CSV: material_id,reason,bond_length_score.
    Returns {material_id: (is_valid_bool, reason)}. reason == 'valid' is the PASS.
    """
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            mid = (row.get("material_id") or "").strip()
            if not mid:
                continue
            reason = (row.get("reason") or "").strip()
            out[mid] = (reason.lower() == "valid", reason)
    return out


def fmt_float(x, nd=6):
    return "NA" if x is None else f"{x:.{nd}f}"


def quantiles(vals):
    """(min, median, max) of a list, or (None, None, None) if empty."""
    if not vals:
        return None, None, None
    s = sorted(vals)
    return s[0], statistics.median(s), s[-1]


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _worker_init(templates_payload, opts):
    """
    Runs once per worker process.

    Templates arrive as CIF TEXT (not Structure objects) and the CIF normalizer is
    imported here rather than passed in — both keep the pickled payload to plain data, so
    this works under 'spawn' as well as the Linux default 'fork'.
    """
    global _W_TEMPLATES, _W_OPTS, _W_PARSE
    from pymatgen.core import Structure

    if opts.get("scripts_dir") and opts["scripts_dir"] not in sys.path:
        sys.path.insert(0, opts["scripts_dir"])
    from calculate_cif_similarity import parse_structure
    _W_PARSE = parse_structure

    parsed = []
    for t in templates_payload:
        st = Structure.from_str(t["cif_text"], fmt="cif")
        parsed.append(dict(t, struct=st))
    _W_TEMPLATES = parsed
    _W_OPTS = opts


def _matchers():
    """Build the two matchers once per call site (cheap; keeps imports local)."""
    from pymatgen.analysis.structure_matcher import StructureMatcher, FrameworkComparator
    kw = dict(ltol=LTOL, stol=STOL, angle_tol=ANGLE_TOL,
              primitive_cell=True, scale=True,
              attempt_supercell=_W_OPTS["attempt_supercell"])
    return {
        "unsub": StructureMatcher(**kw),
        "framework": StructureMatcher(comparator=FrameworkComparator(), **kw),
    }


def _unsubstitute(struct, template, explicit_map):
    """
    Map the substituent species back onto the host metal so the stock SpeciesComparator
    can be used.

    Rule (auto): every species present in the generated structure but ABSENT from the
    template maps to the template's MAJORITY species (the host transition metal). Then the
    resulting reduced formula must equal the template's, else we refuse the comparison
    rather than silently scoring a different compound.

    Returns (structure_or_None, swap_dict, note).
    """
    from pymatgen.core import Composition

    gen_species = {str(el) for el in struct.composition.elements}
    tpl_species = set(template["species"])

    if explicit_map:
        swap = {k: v for k, v in explicit_map.items() if k in gen_species}
        unknown = (gen_species - tpl_species) - set(swap)
        if unknown:
            return None, swap, f"unsub_unmapped:{'+'.join(sorted(unknown))}"
    else:
        extra = gen_species - tpl_species
        swap = {sp: template["host"] for sp in sorted(extra)}

    if not swap:
        # Already at the template's chemistry (e.g. the model dropped Cu entirely).
        out = struct.copy()
    else:
        out = struct.copy()
        try:
            out.replace_species({k: v for k, v in swap.items()})
        except Exception as e:                                          # noqa: BLE001
            return None, swap, f"unsub_error:{type(e).__name__}"

    got = out.composition.reduced_formula
    want = Composition(template["target_formula"]).reduced_formula
    if got != want:
        return None, swap, f"unsub_formula:{got}!={want}"
    return out, swap, ""


def _process_one(task):
    """
    task = (material_id, cif_text, cellcomp, z_value, is_valid_token)
    Returns a list of result rows (dicts), one per (template, mode).
    """
    material_id, cif_text, cellcomp, z_value, valid_token = task

    rows = []
    base = dict(material_id=material_id, formula=_W_OPTS["formula"],
                Z=z_value, cellcomp=cellcomp,
                declared_sg=declared_sg(cif_text), is_valid=valid_token)

    struct, err = _W_PARSE(cif_text, material_id)
    if struct is None:
        for t in _W_TEMPLATES:
            for mode in _W_OPTS["modes"]:
                rows.append(dict(base, template=t["tag"], mode=mode,
                                 is_match="NO_MATCH", rms=None, max_dist=None,
                                 matched_sg="", note=f"parse_error:{err}"))
        return rows

    matchers = _matchers()
    sga_cache = {}

    for t in _W_TEMPLATES:
        # Un-substituted structure is shared by every mode that needs it.
        unsub_struct, swap, unsub_note = (None, {}, "")
        if "unsub" in _W_OPTS["modes"]:
            unsub_struct, swap, unsub_note = _unsubstitute(
                struct, t, _W_OPTS["unsub_map"])

        for mode in _W_OPTS["modes"]:
            note, rms, max_dist, matched = "", None, None, False

            if mode == "unsub":
                if unsub_struct is None:
                    rows.append(dict(base, template=t["tag"], mode=mode,
                                     is_match="NO_MATCH", rms=None, max_dist=None,
                                     matched_sg="", note=unsub_note))
                    continue
                probe = unsub_struct
                note = ("swap:" + "+".join(f"{k}->{v}" for k, v in sorted(swap.items()))
                        if swap else "swap:none")
            else:
                probe = struct
                # A framework match on a structure whose chemistry does not even reduce
                # to the template's is the classic false positive this comparator invites.
                # Carry the reason across so the row cannot be read in isolation.
                if unsub_note:
                    note = f"unsub_refused:{unsub_note}"

            try:
                res = matchers[mode].get_rms_dist(t["struct"], probe)
                if res is not None:
                    rms, max_dist = float(res[0]), float(res[1])
                    matched = matchers[mode].fit(t["struct"], probe)
            except Exception as e:                                      # noqa: BLE001
                note = (note + "; " if note else "") + f"match_error:{type(e).__name__}"

            matched_sg = ""
            if matched:
                # Symmetry analysis is the expensive part — only for hits. Cache on
                # (mode, template) because the un-substituted probe depends on which
                # template's chemistry it was mapped onto.
                key = (mode, t["tag"])
                if key not in sga_cache:
                    try:
                        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
                        sga_cache[key] = SpacegroupAnalyzer(
                            probe, symprec=SYMPREC).get_space_group_symbol()
                    except Exception:                                   # noqa: BLE001
                        sga_cache[key] = "?"
                matched_sg = sga_cache[key]

            rows.append(dict(base, template=t["tag"], mode=mode,
                             is_match="MATCH" if matched else "NO_MATCH",
                             rms=rms, max_dist=max_dist,
                             matched_sg=matched_sg, note=note))
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Score generated candidate structures against their parent-prototype "
                    "templates (recovery test), per composition and per Z.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Templates come from build_prototype_templates.py. Modes: 'unsub' "
               "(primary, un-substitutes Cu then uses the stock SpeciesComparator) and "
               "'framework' (secondary, species-blind and permissive — never report it "
               "alone).")
    p.add_argument("--jsonl", required=True,
                   help="candidates_out/<F>_cifs.jsonl from generate_structures.py")
    p.add_argument("--formula", default=None,
                   help="Reduced formula of the run (default: inferred from the JSONL "
                        "filename, e.g. CeCo4Cu_cifs.jsonl -> CeCo4Cu)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--template-dir", default=None,
                   help="Folder of template CIFs for THIS composition")
    g.add_argument("--template-root", default="./cif_prototype",
                   help="build_prototype_templates.py --out-dir; the composition folder "
                        "is appended (default: ./cif_prototype)")
    p.add_argument("--verdicts", default=None,
                   help="<F>_verdicts.csv from is_valid_paper.py. When given, only "
                        "reason=='valid' structures are compared.")
    p.add_argument("--include-invalid", action="store_true",
                   help="Compare every structure, not just the valid ones")
    p.add_argument("--unsubstitute", default="auto",
                   help="'auto' (default: species absent from the template map to the "
                        "template's majority element) or an explicit map like 'Cu:Fe' "
                        "(comma-separate several)")
    p.add_argument("--modes", default="unsub,framework",
                   help="Comma-separated subset of: unsub, framework")
    p.add_argument("--out-dir", default=None,
                   help="Where to write the CSV/summary (default: next to the JSONL)")
    p.add_argument("--scripts-dir", default=None,
                   help="Folder holding calculate_cif_similarity.py, whose CIF "
                        "normalization is reused (default: this script's folder and its "
                        "parent)")
    p.add_argument("--workers", type=int, default=None,
                   help="Worker processes (default: allocated CPUs)")
    p.add_argument("--attempt-supercell", action="store_true",
                   help="Let StructureMatcher try supercell matches. Slow; usually "
                        "unnecessary because un-substitution + primitive_cell already "
                        "folds ordered Cu supercells onto the parent cell.")
    p.add_argument("--limit", type=int, default=None,
                   help="Only process the first N records (smoke test)")
    return p.parse_args(argv)


def resolve_parse_structure(scripts_dir):
    """
    Import the CIF normalizer from calculate_cif_similarity.py.

    This is NOT optional politeness: its _remove_identity_symmetry_loop step strips the
    identity-only symmetry loop the model emits, without which a CIF that DECLARES a
    non-P1 space group is parsed as P1 and every comparison silently degrades. If the
    import fails we stop and say so rather than quietly using a weaker parser.
    """
    here = Path(__file__).resolve().parent
    cands = [Path(scripts_dir).resolve()] if scripts_dir else []
    cands += [here, here.parent]
    found = ""
    for c in cands:
        if (c / "calculate_cif_similarity.py").is_file():
            found = str(c)
            sys.path.insert(0, found)
            break
    try:
        from calculate_cif_similarity import parse_structure, ProgressIndicator
    except Exception as e:                                              # noqa: BLE001
        sys.exit(
            f"ERROR: could not import calculate_cif_similarity ({type(e).__name__}: {e}).\n"
            f"       Looked in: {', '.join(str(c) for c in cands)}\n"
            f"       Pass --scripts-dir <folder containing calculate_cif_similarity.py>.\n"
            f"       Its CIF normalization (identity-symmetry-loop removal) is required; "
            f"without it,\n       structures that declare a non-P1 space group collapse to "
            f"P1 and all match rates are wrong.")
    return parse_structure, ProgressIndicator, found


def load_templates(tpl_dir, Structure, Composition, SpacegroupAnalyzer):
    """Parse every *.cif in the composition's template folder into a payload dict."""
    cifs = sorted(Path(tpl_dir).glob("*.cif"))
    if not cifs:
        sys.exit(f"ERROR: no template CIFs in {tpl_dir}\n"
                 f"       Run build_prototype_templates.py first "
                 f"(--out-dir is the --template-root here).")
    payload = []
    for path in cifs:
        text = path.read_text(encoding="utf-8")
        st = Structure.from_str(text, fmt="cif")
        comp = st.composition
        # 'host' = majority element; the substituent is mapped onto it.
        host = max(comp.get_el_amt_dict().items(), key=lambda kv: (kv[1], kv[0]))[0]
        try:
            sg = SpacegroupAnalyzer(st, symprec=SYMPREC).get_space_group_symbol()
        except Exception:                                               # noqa: BLE001
            sg = "?"
        payload.append(dict(
            tag=path.stem, cif_text=text, target_formula=comp.reduced_formula,
            species=sorted(str(el) for el in comp.elements), host=host,
            n_sites=len(st), sg=sg, path=str(path),
        ))
    return payload


def read_manifest(template_root, formula):
    """
    build_prototype_templates.py's manifest.json entries for this composition (or []).
    Reading it is what lets the summary flag an IDEALIZED template, so it is looked for in
    the template root and, failing that, one level up from the template folder.
    """
    for cand in (Path(template_root) / "manifest.json",
                 Path(template_root).parent / "manifest.json"):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8")).get(formula, [])
            except Exception:                                           # noqa: BLE001
                return []
    return []


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def build_summary(rows, formula, templates, manifest, opts, counts):
    """Human-readable report; returns a list of lines."""
    L = []
    add = L.append
    bar = "=" * 96

    add(bar)
    add(f"PROTOTYPE RECOVERY — {formula}")
    add(bar)
    add(f"  structures in JSONL   : {counts['total']}")
    add(f"  compared              : {counts['compared']}"
        + ("" if opts["include_invalid"] else "   (valid only)"))
    if counts["skipped_invalid"]:
        add(f"  skipped (is_valid=FAIL): {counts['skipped_invalid']}")
    if counts["parse_errors"]:
        add(f"  parse errors          : {counts['parse_errors']}")
    add(f"  StructureMatcher      : ltol={LTOL} stol={STOL} angle_tol={ANGLE_TOL} "
        f"primitive_cell=True scale=True"
        + ("  attempt_supercell=True" if opts["attempt_supercell"] else ""))
    add("")
    add("  Templates:")
    idealized = []
    for t in templates:
        mrec = next((m for m in manifest if m.get("cif", "").endswith(t["tag"] + ".cif")
                     or m.get("tag") == t["tag"].split("_")[0]), None)
        extra = ""
        if mrec:
            extra = (f"  <- {mrec.get('source')}:{mrec.get('source_id')} "
                     f"donor={mrec.get('donor')}")
            if mrec.get("idealized"):
                extra += "  ** IDEALIZED **"
                idealized.append(t["tag"])
        add(f"    {t['tag']:<24} {t['target_formula']:<10} {t['sg']:<10} "
            f"{t['n_sites']:>3} sites{extra}")
    add("")

    templates_tags = [t["tag"] for t in templates]
    z_values = sorted({r["Z"] for r in rows}, key=lambda z: (z is None, z))

    for mode in opts["modes"]:
        add(bar)
        if mode == "unsub":
            add("MODE: unsub  (PRIMARY — Cu mapped back to the host metal, then the stock "
                "SpeciesComparator)")
        else:
            add("MODE: framework  (SECONDARY — species-blind; permissive, see the warning "
                "below)")
        add(bar)
        add(f"  {'Template':<24} {'Z':>4} {'n':>6} {'match':>6} {'rate':>7}   "
            f"{'RMS min':>8} {'RMS med':>8} {'RMS max':>8}")
        add(f"  {'-'*24} {'-'*4} {'-'*6} {'-'*6} {'-'*7}   {'-'*8} {'-'*8} {'-'*8}")
        for tag in templates_tags:
            for z in list(z_values) + ["ALL"]:
                sub = [r for r in rows if r["mode"] == mode and r["template"] == tag
                       and (z == "ALL" or r["Z"] == z)]
                if not sub:
                    continue
                hits = [r for r in sub if r["is_match"] == "MATCH"]
                rmss = [r["rms"] for r in hits if r["rms"] is not None]
                lo, md, hi = quantiles(rmss)
                zlab = "ALL" if z == "ALL" else ("?" if z is None else str(z))
                rate = len(hits) / len(sub) if sub else 0.0
                add(f"  {tag:<24} {zlab:>4} {len(sub):>6} {len(hits):>6} "
                    f"{rate*100:>6.1f}%   {fmt_float(lo,4):>8} {fmt_float(md,4):>8} "
                    f"{fmt_float(hi,4):>8}")
            add("")

        # Space groups of the matched subset — the interpretive payload.
        add("  Space groups of the MATCHED subset "
            "(declared in the CIF / detected by SpacegroupAnalyzer):")
        any_hit = False
        for tag in templates_tags:
            hits = [r for r in rows if r["mode"] == mode and r["template"] == tag
                    and r["is_match"] == "MATCH"]
            if not hits:
                continue
            any_hit = True
            hist = {}
            for r in hits:
                key = (r["declared_sg"] or "?", r["matched_sg"] or "?")
                hist[key] = hist.get(key, 0) + 1
            add(f"    {tag}  (n={len(hits)})")
            for (dsg, msg), n in sorted(hist.items(), key=lambda kv: -kv[1]):
                add(f"      declared {dsg:<12} detected {msg:<12} {n:>5}  "
                    f"({n/len(hits)*100:.1f}%)")
        if not any_hit:
            add("    (no matches)")
        add("")

    add(bar)
    add("HOW TO READ THIS")
    add(bar)
    add("  * 'unsub' is the recovery verdict. A match means the generated cell IS the")
    add("    parent prototype once Cu is put back to the host metal, at the stated RMS.")
    add("  * 'framework' is species-blind and PERMISSIVE: it also treats Ce and Co as")
    add("    interchangeable, so a Ce/Co-scrambled cell can pass it. Never quote a")
    add("    framework rate on its own. It also cannot fold an ordered Cu superstructure")
    add("    (primitive reduction is species-aware), so it reads LOWER than unsub for")
    add("    ordered cells. Use it to interpret unsub failures, not to replace unsub.")
    add("  * A low match rate is a RESULT, not a bug: for the exploratory rows (CeFe4Cu,")
    add("    CeCo11Cu, CeFe11Cu) it says the model does not place that composition in the")
    add("    parent prototype — which is the question those rows were run to ask.")
    add("  * Templates are GEOMETRIC references. CeFe5 and CeFe12 are not stable")
    add("    compounds; scale=True absorbs the volume difference. Matching one is not a")
    add("    stability claim. These stay candidate structures pending the ChemGNN")
    add("    dE-above-hull screen.")
    if idealized:
        add("")
        add("  ** WARNING: idealized (builtin) templates were used for: "
            + ", ".join(sorted(set(idealized))))
        add("     Their free positional parameters are literature-typical, not refined for")
        add("     this chemistry. Treat their RMS values as upper bounds; match RATES are")
        add("     still meaningful. Prefer re-running build_prototype_templates.py with a")
        add("     real donor (--from-dir or --source mp).")
    add("")
    return L


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # Heavy imports live here so --help works without pymatgen installed.
    try:
        from pymatgen.core import Structure, Composition
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        from pymatgen.analysis.structure_matcher import FrameworkComparator  # noqa: F401
    except Exception as e:                                              # noqa: BLE001
        sys.exit(f"ERROR: pymatgen import failed ({type(e).__name__}: {e}).\n"
                 f"       Activate the environment first: conda activate crystal_LLaMA_new")

    parse_structure, ProgressIndicator, scripts_dir = \
        resolve_parse_structure(args.scripts_dir)

    jsonl = Path(args.jsonl)
    if not jsonl.is_file():
        sys.exit(f"ERROR: no such JSONL: {jsonl}")

    formula = args.formula or re.sub(r"_cifs$", "", jsonl.stem)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad:
        sys.exit(f"ERROR: unknown mode(s) {bad}; choose from {list(MODES)}")

    tpl_dir = Path(args.template_dir) if args.template_dir \
        else Path(args.template_root) / formula
    if not tpl_dir.is_dir():
        sys.exit(f"ERROR: no template folder {tpl_dir}\n"
                 f"       Run:  python build_prototype_templates.py --out-dir "
                 f"{args.template_root}")

    out_dir = Path(args.out_dir) if args.out_dir else jsonl.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{formula}_prototype_match.csv"
    txt_path = out_dir / f"{formula}_prototype_summary.txt"

    # --- explicit un-substitution map ------------------------------------------------
    unsub_map = {}
    if args.unsubstitute and args.unsubstitute.strip().lower() != "auto":
        for tok in args.unsubstitute.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" not in tok:
                sys.exit(f"ERROR: --unsubstitute expects 'From:To' pairs, got '{tok}'")
            a, b = (s.strip() for s in tok.split(":", 1))
            unsub_map[a] = b

    # --- templates -------------------------------------------------------------------
    templates = load_templates(tpl_dir, Structure, Composition, SpacegroupAnalyzer)
    manifest = read_manifest(args.template_dir or args.template_root, formula)

    print("=" * 96)
    print(f"PROTOTYPE RECOVERY — {formula}")
    print("=" * 96)
    print(f"  JSONL      : {jsonl}")
    print(f"  templates  : {tpl_dir}  ({len(templates)} found)")
    for t in templates:
        print(f"      {t['tag']:<24} {t['target_formula']:<10} {t['sg']:<10} "
              f"{t['n_sites']:>3} sites   host={t['host']}")
    print(f"  modes      : {', '.join(modes)}")
    print(f"  unsubstitute: {'auto' if not unsub_map else unsub_map}")
    print()

    # --- Z from the cell composition in material_id ----------------------------------
    reduced_atoms = Composition(formula).reduced_composition.num_atoms

    def z_of(cellcomp):
        if not cellcomp:
            return None
        try:
            z = Composition(cellcomp).num_atoms / reduced_atoms
        except Exception:                                               # noqa: BLE001
            return None
        return int(round(z)) if math.isclose(z, round(z), abs_tol=1e-6) else None

    # --- verdicts --------------------------------------------------------------------
    verdicts = {}
    if args.verdicts:
        vpath = Path(args.verdicts)
        if not vpath.is_file():
            sys.exit(f"ERROR: no such verdicts CSV: {vpath}")
        verdicts = load_verdicts(vpath)
        print(f"  verdicts   : {vpath}  ({sum(1 for v in verdicts.values() if v[0])} "
              f"valid / {len(verdicts)})")

    # --- build the task list ---------------------------------------------------------
    tasks, counts = [], dict(total=0, compared=0, skipped_invalid=0, parse_errors=0)
    skipped_rows = []
    with open(jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            counts["total"] += 1
            if args.limit and counts["total"] > args.limit:
                counts["total"] -= 1
                break
            mid = rec.get("material_id", "")
            cif = rec.get("cif", "")
            cellcomp, _ = split_material_id(mid)
            z = z_of(cellcomp)

            if verdicts:
                is_valid, _reason = verdicts.get(mid, (None, "missing"))
                token = "PASS" if is_valid else ("FAIL" if is_valid is False else "NA")
            else:
                token = "NA"

            if verdicts and token != "PASS" and not args.include_invalid:
                counts["skipped_invalid"] += 1
                for t in templates:
                    for mode in modes:
                        skipped_rows.append(dict(
                            material_id=mid, formula=formula, Z=z, cellcomp=cellcomp,
                            template=t["tag"], mode=mode, is_match="NO_MATCH",
                            rms=None, max_dist=None, declared_sg=declared_sg(cif),
                            matched_sg="", is_valid=token, note="skipped_invalid"))
                continue

            tasks.append((mid, cif, cellcomp, z, token))

    counts["compared"] = len(tasks)
    if not tasks:
        sys.exit("ERROR: nothing to compare (all records skipped or the JSONL is empty).")

    n_workers = args.workers or len(os.sched_getaffinity(0))
    n_workers = max(1, min(n_workers, len(tasks)))
    print(f"  comparing  : {len(tasks)} structures x {len(templates)} templates x "
          f"{len(modes)} modes  on {n_workers} workers")
    print()

    opts = dict(modes=modes, unsub_map=unsub_map, formula=formula,
                attempt_supercell=args.attempt_supercell, scripts_dir=scripts_dir,
                include_invalid=args.include_invalid)

    # --- run -------------------------------------------------------------------------
    rows = []
    progress = ProgressIndicator(len(tasks), label="Compared")
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init,
                             initargs=(templates, opts)) as ex:
        pending = {ex.submit(_process_one, t) for t in tasks}
        while pending:
            done_set, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not done_set:
                progress.heartbeat()
                continue
            for fut in done_set:
                try:
                    rows.extend(fut.result())
                except Exception as e:                                  # noqa: BLE001
                    print(f"\n  worker error: {type(e).__name__}: {e}")
                progress.update(1)
    progress.finish()
    print()

    counts["parse_errors"] = len({r["material_id"] for r in rows
                                  if r["note"].startswith("parse_error")})
    rows.extend(skipped_rows)

    # --- write the per-structure CSV -------------------------------------------------
    # Flags are text tokens (MATCH/NO_MATCH, PASS/FAIL/NA) rather than booleans so that an
    # accidental Excel round-trip cannot silently rewrite them.
    fields = ["material_id", "formula", "Z", "cellcomp", "template", "mode",
              "is_match", "rms", "max_dist", "declared_sg", "matched_sg",
              "is_valid", "note"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["template"], r["mode"],
                                             r["Z"] if r["Z"] is not None else -1,
                                             r["material_id"])):
            w.writerow({**r,
                        "Z": "" if r["Z"] is None else r["Z"],
                        "rms": fmt_float(r["rms"]),
                        "max_dist": fmt_float(r["max_dist"])})

    # --- summary ---------------------------------------------------------------------
    scored = [r for r in rows if r["note"] != "skipped_invalid"]
    lines = build_summary(scored, formula, templates, manifest, opts, counts)
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"  per-structure CSV -> {csv_path}")
    print(f"  summary           -> {txt_path}")
    print("  (do not open these in Excel and save — see the docstring)")


if __name__ == "__main__":
    main()
