#!/usr/bin/env python3
"""
build_prototype_templates.py — build the PARENT-PROTOTYPE reference structures that
compare_to_prototype.py scores the Cu-substituted candidates against.

WHY THIS EXISTS
---------------
The candidate run is a RECOVERY run (decided 2026-07-25): it asks whether CIF-LLaMA
places a Cu-substituted composition into a plausible, KNOWN structure type. A recovery
run needs a reference to match against — but the candidates themselves (CeCo4Cu,
CeFe4Cu, Ce2Co16Cu, CeCo11Cu, CeFe11Cu) have no known ground-state structure, so there
is nothing to download for them directly.

The reference we actually want is the PARENT PROTOTYPE at the candidate's own
stoichiometry, e.g. the CaCu5-type cell of "CeCo5" for CeCo4Cu, or the ThMn12-type cell
of "CeFe12" for CeFe11Cu. Two facts make that buildable:

  1. A template is a GEOMETRIC reference, not a claim of stability. CeFe5 and CeFe12 are
     not stable compounds and it does not matter: we only need the prototype's site
     topology at the right chemistry, so the template is built by ELEMENT SWAP from a
     real member of the same prototype (e.g. CaCu5-type CeCo5 with Co -> Fe).
  2. StructureMatcher is run with scale=True, so the volume difference between the donor
     chemistry and the target chemistry is absorbed and does not cause false negatives.

Nothing here is presented as a discovered or stable compound; the outputs are reference
geometries for structural comparison only.

WHAT IT BUILDS  (one folder per candidate composition)

    <out-dir>/CeCo4Cu/    CaCu5-type   "CeCo5"     P6/mmm
    <out-dir>/CeFe4Cu/    CaCu5-type   "CeFe5"     P6/mmm
    <out-dir>/Ce2Co16Cu/  Th2Zn17-type "Ce2Co17"   R-3m        <- BOTH 2:17 polymorphs,
                          Th2Ni17-type "Ce2Co17"   P6_3/mmc       because the pilot showed
                                                                  the model produces both
    <out-dir>/CeCo11Cu/   ThMn12-type  "CeCo12"    I4/mmm
    <out-dir>/CeFe11Cu/   ThMn12-type  "CeFe12"    I4/mmm

    <out-dir>/manifest.json   what each template is, where it came from, and how it was
                              built — read this before trusting a match rate.

SOURCES (tried in this order; --source pins one)
    dir      : your own reference CIFs in --from-dir/<donor formula>/*.cif (e.g. ICSD, or
               the pilot's cif_target/). Highest precedence — nothing is invented.
    mp       : Materials Project, via --api-key or the MP_API_KEY env var. Entries are
               filtered client-side on the required space group; e_above_hull is used
               ONLY to pick among several hits, never to reject one (a metastable or
               hypothetical donor is a perfectly good geometric template).
    builtin  : idealized prototype cells generated from their published Wyckoff sets.
               OPT-IN ONLY (--allow-builtin), because the free positional parameters are
               literature-typical values, not this system's. Every builtin template is
               flagged as such in the manifest and in the console summary.

If no source yields a template, the script says so and exits non-zero rather than
silently leaving a family unscored.

NOTE ON mp-api ON THE CLUSTER
    Importing mp_api pulls SciPy's HiGHS solver, which trips the conda CXXABI_1.3.15 /
    libstdc++ mismatch. Before running with --source mp:
        export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
    (or make it permanent in $CONDA_PREFIX/etc/conda/activate.d/zz_libstdcxx.sh).
    The MP API key is read from --api-key or MP_API_KEY and is never written to disk or
    embedded in this file.

EXAMPLES
--------
    # list what would be built, touch nothing
    python build_prototype_templates.py --list

    # normal use, on a login node with network
    export MP_API_KEY=...            # never commit the key
    python build_prototype_templates.py --out-dir ./cif_prototype

    # offline, reusing the pilot's downloaded references where they fit
    python build_prototype_templates.py --out-dir ./cif_prototype \
        --from-dir ./cif_target --allow-builtin
"""

import os
import sys
import json
import argparse
from pathlib import Path

# ---------------------------------------------------------------------------
# Prototype template specifications
# ---------------------------------------------------------------------------
# For each candidate composition, the parent prototype(s) whose geometry a *recovered*
# structure should reproduce, expressed at the candidate's own un-substituted chemistry.
#
#   target      : reduced formula the finished template must have. This is what the
#                 generated structure becomes after Cu is un-substituted back to the host
#                 metal, so compare_to_prototype.py can use the stock SpeciesComparator.
#   donors      : real compounds of this prototype to source geometry from, best first.
#                 The first one found (with the required space group) wins; if it is not
#                 already `target`, its elements are swapped role-for-role onto `target`.
#   sg          : space group the donor MUST have, else it is not this prototype.
#   builtin     : key into _BUILTIN_PROTOTYPES for the idealized fallback cell.
#   n_sites     : atoms in the conventional cell — a hard check on whatever we build.
_PROTOTYPES = {
    "CeCo4Cu": [
        dict(tag="CaCu5", family="1:5 CaCu5", sg="P6/mmm", target="CeCo5",
             donors=["CeCo5", "CeCu5", "LaCo5", "SmCo5"],
             builtin="CaCu5", n_sites=6),
    ],
    "CeFe4Cu": [
        # CeFe5 is not a stable binary; the template is CaCu5-type CeCo5 with Co -> Fe.
        dict(tag="CaCu5", family="1:5 CaCu5", sg="P6/mmm", target="CeFe5",
             donors=["CeFe5", "CeCo5", "CeCu5", "LaCo5", "SmCo5"],
             builtin="CaCu5", n_sites=6),
    ],
    "Ce2Co16Cu": [
        # Both 2:17 polymorphs: the pilot produced R-3m Th2Zn17 AND P6_3/mmc Th2Ni17
        # cells for Ce2Co17, so scoring against only the MP ground state would count
        # the genuine Th2Ni17 polytype as a miss.
        dict(tag="Th2Zn17", family="2:17 Th2Zn17", sg="R-3m", target="Ce2Co17",
             donors=["Ce2Co17", "Sm2Co17", "Ce2Fe17", "Th2Zn17"],
             builtin="Th2Zn17", n_sites=57),
        dict(tag="Th2Ni17", family="2:17 Th2Ni17", sg="P6_3/mmc", target="Ce2Co17",
             donors=["Ce2Co17", "Ce2Ni17", "Sm2Co17", "Th2Ni17", "Ce2Fe17"],
             builtin="Th2Ni17", n_sites=38),
    ],
    "CeCo11Cu": [
        # ThMn12-type binaries normally need a Ti/V/Mo stabilizer, so the donor is very
        # likely a computed metastable entry. That is fine: geometry, not stability.
        # The AB11X stabilized ternaries at the end of each list are the REAL members of
        # this prototype; build_swap() folds the stabilizer onto the host to give AB12.
        # They are tried last, so a genuine binary always wins if one exists.
        dict(tag="ThMn12", family="1:12 ThMn12", sg="I4/mmm", target="CeCo12",
             donors=["CeCo12", "CeFe12", "LaCo12", "ThMn12", "CeMn12",
                     "CeFe11Ti", "NdFe11Ti", "SmFe11Ti", "CeFe11V", "NdFe11Mo"],
             builtin="ThMn12", n_sites=26),
    ],
    "CeFe11Cu": [
        dict(tag="ThMn12", family="1:12 ThMn12", sg="I4/mmm", target="CeFe12",
             donors=["CeFe12", "SmFe12", "NdFe12", "CeCo12", "ThMn12",
                     "CeFe11Ti", "NdFe11Ti", "SmFe11Ti", "CeFe11V", "NdFe11Mo"],
             builtin="ThMn12", n_sites=26),
    ],
}

# ---------------------------------------------------------------------------
# Idealized prototype cells (opt-in fallback)
# ---------------------------------------------------------------------------
# Published Wyckoff sets with literature-typical lattice/free parameters for the Ce-Co
# chemistry. These reproduce the prototype TOPOLOGY; the free parameters are not refined
# for any specific candidate, which is why using them requires --allow-builtin and is
# flagged everywhere it is used. StructureMatcher's stol absorbs small deviations, but a
# real donor is always preferable.
#
#   lattice : ("hex"|"tet", a, c)
#   sites   : list of (role, x, y, z) — role "A" = the 1a/2b/6c/2a electropositive site,
#             "B" = the transition-metal sites. from_spacegroup expands each to its orbit.
_BUILTIN_PROTOTYPES = {
    "CaCu5": dict(   # P6/mmm (#191), Z=1, 6 atoms
        sg="P6/mmm", lattice=("hex", 4.926, 4.025), n_sites=6,
        sites=[("A", 0.0,     0.0,     0.0),      # 1a
               ("B", 1 / 3.,  2 / 3.,  0.0),      # 2c
               ("B", 0.5,     0.0,     0.5)],     # 3g
    ),
    "Th2Zn17": dict( # R-3m (#166), hexagonal setting, Z=3, 57 atoms
        sg="R-3m", lattice=("hex", 8.36, 12.21), n_sites=57,
        sites=[("A", 0.0,    0.0,    0.3425),     # 6c   Ce
               ("B", 0.0,    0.0,    0.0972),     # 6c   dumbbell
               ("B", 0.5,    0.0,    0.5),        # 9d
               ("B", 0.2895, 0.0,    0.0),        # 18f
               ("B", 0.1665, 0.8335, 0.4880)],    # 18h  (x, -x, z)
    ),
    "Th2Ni17": dict( # P6_3/mmc (#194), Z=2, 38 atoms
        sg="P6_3/mmc", lattice=("hex", 8.34, 8.11), n_sites=38,
        sites=[("A", 0.0,    0.0,    0.25),       # 2b   Ce
               ("A", 1 / 3., 2 / 3., 0.75),       # 2d   Ce
               ("B", 1 / 3., 2 / 3., 0.105),      # 4f
               ("B", 0.5,    0.0,    0.0),        # 6g
               ("B", 0.3283, 0.9608, 0.25),       # 12j
               ("B", 0.1673, 0.3346, 0.9808)],    # 12k
    ),
    "ThMn12": dict(  # I4/mmm (#139), conventional cell 26 atoms (primitive 13)
        sg="I4/mmm", lattice=("tet", 8.50, 4.70), n_sites=26,
        sites=[("A", 0.0,   0.0,  0.0),           # 2a
               ("B", 0.25,  0.25, 0.25),          # 8f
               ("B", 0.361, 0.0,  0.0),           # 8i
               ("B", 0.277, 0.5,  0.0)],          # 8j
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _norm_sg(symbol):
    """Normalize a space-group symbol for comparison (P6_3/mmc == P63/mmc == P6₃/mmc)."""
    if symbol is None:
        return ""
    s = str(symbol).strip().replace(" ", "").replace("_", "")
    s = s.replace("₁", "1").replace("₂", "2").replace("₃", "3")
    s = s.replace("₄", "4").replace("₅", "5").replace("₆", "6")
    return s.lower()


def _roles_by_amount(comp):
    """Elements of a Composition ordered by decreasing amount (ties broken by symbol).

    Every prototype here is AB5 / A2B17 / AB12, so the amounts are distinct and this
    ordering unambiguously identifies each element's structural role.
    """
    red = comp.reduced_composition
    return [el for el, _ in sorted(red.items(), key=lambda kv: (-kv[1], kv[0].symbol))]


def build_swap(donor_formula, target_formula, Composition):
    """{donor Element -> target Element} mapping donor roles onto target roles.

    Returns ({} , None) when no swap is needed, or (None, reason) if the donor cannot be
    mapped onto the target (in which case the donor is rejected).

    STABILIZER COLLAPSE. A donor with exactly one element more than the target is
    accepted if folding its least-abundant element onto its most-abundant one reproduces
    the target's anonymous formula. This is what makes the ThMn12 family buildable at
    all: the binary AB12 phases are largely unstable, and the real members of the
    prototype are stabilized ternaries (CeFe11Ti, NdFe11Ti, ...). Folding Ti onto Fe
    gives the AB12 site topology we need, and is the same role-for-role element swap
    already used to build a CeFe5 template from CaCu5-type CeCo5.

    The result is a hypothetical composition on a real prototype geometry — a geometric
    reference, never a stability claim. main() flags every collapsed template in its
    output and in the manifest.
    """
    dcomp, tcomp = Composition(donor_formula), Composition(target_formula)
    d_roles, t_roles = _roles_by_amount(dcomp), _roles_by_amount(tcomp)

    if dcomp.anonymized_formula == tcomp.anonymized_formula:
        return {d: t for d, t in zip(d_roles, t_roles) if d != t}, None

    if len(d_roles) == len(t_roles) + 1:
        # Identify the roles. The B sublattice is the most abundant element. Among the
        # rest, the A site is the ELECTROPOSITIVE one (a rare earth here) and anything
        # else is a substitutional stabilizer on B.
        #
        # Abundance alone cannot separate them: in AB11X the A site and the stabilizer
        # BOTH have amount 1, so "least abundant" is decided by an alphabetical
        # tie-break — which happens to be right for CeFe11Ti and wrong for NdFe11Mo.
        # Electronegativity separates them unambiguously for this chemistry
        # (Ce 1.12, Nd 1.14 vs Ti 1.54, V 1.63, Mo 2.16).
        host = d_roles[0]
        others = [el for el in dcomp.reduced_composition if el != host]
        a_site = min(others, key=lambda el: (el.X if el.X is not None else 9.9, el.symbol))
        stabilizers = [el for el in others if el != a_site]

        amounts = dict(dcomp.reduced_composition.as_dict())
        for st in stabilizers:
            amounts[str(host)] = amounts.get(str(host), 0.0) + amounts.pop(str(st))
        collapsed = Composition(amounts)
        if collapsed.anonymized_formula == tcomp.anonymized_formula:
            c_roles = _roles_by_amount(collapsed)
            swap = {d: t for d, t in zip(c_roles, t_roles) if d != t}
            for st in stabilizers:
                swap[st] = t_roles[0]                       # stabilizer -> TARGET host
            return swap, None
        return None, (f"stabilizer collapse of {donor_formula} (folding "
                      f"{'+'.join(str(s) for s in stabilizers)} onto {host}) gives "
                      f"{collapsed.reduced_formula} ({collapsed.anonymized_formula}), "
                      f"still not {target_formula} ({tcomp.anonymized_formula})")

    return None, (f"anonymous formula mismatch: {donor_formula} is "
                  f"{dcomp.anonymized_formula}, {target_formula} is "
                  f"{tcomp.anonymized_formula}")


def apply_swap(struct, swap):
    """Return a copy of struct with species replaced per `swap` ({} -> unchanged copy)."""
    out = struct.copy()
    if swap:
        out.replace_species(dict(swap))
    return out


# ---------------------------------------------------------------------------
# Source: user-supplied CIFs on disk
# ---------------------------------------------------------------------------

def source_from_dir(spec, from_dir, Structure, SpacegroupAnalyzer, symprec):
    """Look for <from-dir>/<donor>/*.cif or <from-dir>/<donor>*.cif, best donor first."""
    if not from_dir:
        return None
    root = Path(from_dir)
    if not root.is_dir():
        return None

    for donor in spec["donors"]:
        cands = sorted((root / donor).glob("*.cif")) if (root / donor).is_dir() else []
        cands += sorted(root.glob(f"{donor}.cif")) + sorted(root.glob(f"{donor}_*.cif"))
        for path in cands:
            try:
                struct = Structure.from_file(str(path))
                sg = SpacegroupAnalyzer(struct, symprec=symprec).get_space_group_symbol()
            except Exception as e:                                          # noqa: BLE001
                print(f"      ! {path.name}: unreadable ({type(e).__name__}: {e})")
                continue
            if _norm_sg(sg) != _norm_sg(spec["sg"]):
                print(f"      - {path.name}: SG {sg} != required {spec['sg']}, skipped")
                continue
            return dict(struct=struct, donor=donor, source="dir",
                        source_id=path.stem, detected_sg=sg, note=str(path))
    return None


# ---------------------------------------------------------------------------
# Source: Materials Project
# ---------------------------------------------------------------------------

def source_from_mp(spec, api_key, Structure, symprec):
    """Query MP for each donor formula, keep entries whose symmetry matches spec['sg'].

    e_above_hull only ORDERS the hits — it never rejects one. A hypothetical or
    metastable donor is a valid geometric template.
    """
    if not api_key:
        return None
    try:
        from mp_api.client import MPRester
    except Exception as e:                                                  # noqa: BLE001
        print(f"      ! mp-api unavailable ({type(e).__name__}: {e}). "
              f"If this is the conda CXXABI/libstdc++ error, run "
              f"'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH' first.")
        return None

    fields = ["material_id", "formula_pretty", "energy_above_hull", "structure", "symmetry"]
    with MPRester(api_key) as mpr:
        for donor in spec["donors"]:
            try:
                docs = mpr.materials.summary.search(formula=donor, fields=fields)
            except Exception as e:                                          # noqa: BLE001
                print(f"      ! MP query for {donor} failed: {type(e).__name__}: {e}")
                continue
            if not docs:
                continue
            hits = [d for d in docs
                    if _norm_sg(getattr(getattr(d, "symmetry", None), "symbol", None))
                    == _norm_sg(spec["sg"])]
            if not hits:
                have = sorted({str(getattr(getattr(d, "symmetry", None), "symbol", "?"))
                               for d in docs})
                print(f"      - {donor}: no {spec['sg']} entry (MP has {', '.join(have)})")
                continue
            hits.sort(key=lambda d: (d.energy_above_hull
                                     if d.energy_above_hull is not None else 1e9))
            best = hits[0]
            ehull = (best.energy_above_hull
                     if best.energy_above_hull is not None else float("nan"))
            kind = ("ground state" if ehull <= 1e-6
                    else "metastable/hypothetical — geometry only")
            return dict(struct=best.structure, donor=donor, source="mp",
                        source_id=str(best.material_id),
                        detected_sg=getattr(getattr(best, "symmetry", None), "symbol", "?"),
                        note=f"E_above_hull={ehull:.3f} eV/atom ({kind})")
    return None


# ---------------------------------------------------------------------------
# Source: idealized builtin prototype (opt-in)
# ---------------------------------------------------------------------------

def source_builtin(spec, target_formula, Structure, Lattice, Composition):
    """Generate the prototype from its published Wyckoff set at the target chemistry."""
    key = spec.get("builtin")
    if not key or key not in _BUILTIN_PROTOTYPES:
        return None
    proto = _BUILTIN_PROTOTYPES[key]

    roles = _roles_by_amount(Composition(target_formula))   # [A, B] by decreasing amount
    if len(roles) < 2:
        return None
    el_for = {"A": roles[-1], "B": roles[0]}   # A = minority (Ce), B = majority (Co/Fe)

    kind, a, c = proto["lattice"]
    lattice = Lattice.hexagonal(a, c) if kind == "hex" else Lattice.tetragonal(a, c)

    species = [el_for[role] for role, *_ in proto["sites"]]
    coords = [[x, y, z] for _, x, y, z in proto["sites"]]
    struct = Structure.from_spacegroup(proto["sg"], lattice, species, coords)

    return dict(struct=struct, donor=f"{key} (idealized)", source="builtin",
                source_id=f"{key}_builtin", detected_sg=proto["sg"],
                note="IDEALIZED prototype from published Wyckoff positions; free "
                     "parameters are literature-typical, not refined for this system")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="Build parent-prototype reference structures for the candidate "
                    "recovery test (element-swapped geometric templates).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--out-dir", default="./cif_prototype",
                    help="Root output dir; one subfolder per candidate composition.")
    ap.add_argument("--compositions", nargs="+", default=None,
                    help="Subset of candidate compositions to build. Default: all.")
    ap.add_argument("--source", choices=["auto", "dir", "mp", "builtin"], default="auto",
                    help="Pin a single source, or 'auto' to try dir -> mp -> builtin.")
    ap.add_argument("--from-dir", default=None,
                    help="Your own reference CIFs, as <from-dir>/<donor formula>/*.cif "
                         "(e.g. the pilot's cif_target/). Highest precedence.")
    ap.add_argument("--api-key", default=os.environ.get("MP_API_KEY"),
                    help="Materials Project API key (or set MP_API_KEY). Never embedded.")
    ap.add_argument("--allow-builtin", action="store_true",
                    help="Permit the idealized Wyckoff-generated prototypes as a last "
                         "resort. Off by default so a missing donor fails loudly instead "
                         "of silently scoring against an unrefined cell.")
    ap.add_argument("--symprec", type=float, default=0.1,
                    help="SpacegroupAnalyzer symprec when checking a donor's space group "
                         "(0.1 matches is_valid_paper.py).")
    ap.add_argument("--list", action="store_true",
                    help="Print the template specification table and exit.")
    return ap.parse_args()


def print_spec_table(compositions):
    print(f"{'Composition':<12} {'Prototype':<9} {'Target':<10} {'SG':<10} "
          f"{'Sites':>5}  Donors (best first)")
    print("-" * 100)
    for comp in compositions:
        for spec in _PROTOTYPES[comp]:
            print(f"{comp:<12} {spec['tag']:<9} {spec['target']:<10} {spec['sg']:<10} "
                  f"{spec['n_sites']:>5}  {', '.join(spec['donors'])}")
    print("-" * 100)
    print("A template is a GEOMETRIC reference, not a stability claim: donors that are "
          "not\nthe target chemistry are element-swapped role-for-role, and "
          "StructureMatcher's\nscale=True absorbs the resulting volume difference.")


def main():
    args = parse_args()

    compositions = args.compositions or list(_PROTOTYPES)
    unknown = [c for c in compositions if c not in _PROTOTYPES]
    if unknown:
        sys.exit(f"Unknown composition(s): {', '.join(unknown)}. "
                 f"Known: {', '.join(_PROTOTYPES)}")

    if args.list:
        print_spec_table(compositions)
        return

    try:
        from pymatgen.core import Structure, Lattice, Composition
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    except Exception as e:                                                  # noqa: BLE001
        sys.exit(f"pymatgen is required: {e}")

    allow = {"auto": ["dir", "mp", "builtin"],
             "dir": ["dir"], "mp": ["mp"], "builtin": ["builtin"]}[args.source]
    if "builtin" in allow and not args.allow_builtin and args.source != "builtin":
        allow = [s for s in allow if s != "builtin"]

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("Building parent-prototype templates (geometric references for the recovery test)")
    print("=" * 100)
    print(f"Output dir     : {out_root}")
    print(f"Sources tried  : {' -> '.join(allow)}"
          + ("" if "builtin" in allow else "   (builtin disabled; pass --allow-builtin)"))
    print(f"From dir       : {args.from_dir or '(none)'}")
    print(f"MP key         : {'set' if args.api_key else 'NOT set (MP source unavailable)'}")
    print()

    manifest, failures, used_builtin, used_collapsed = {}, [], [], []

    for comp in compositions:
        print(f"[{comp}]")
        comp_dir = out_root / comp
        comp_dir.mkdir(parents=True, exist_ok=True)
        entries = []

        for spec in _PROTOTYPES[comp]:
            print(f"  {spec['tag']} ({spec['family']}) -> target {spec['target']} "
                  f"[{spec['sg']}, {spec['n_sites']} sites]")
            found = None
            for src in allow:
                if src == "dir":
                    found = source_from_dir(spec, args.from_dir, Structure,
                                            SpacegroupAnalyzer, args.symprec)
                elif src == "mp":
                    found = source_from_mp(spec, args.api_key, Structure, args.symprec)
                else:
                    found = source_builtin(spec, spec["target"], Structure,
                                           Lattice, Composition)
                if found:
                    break

            if not found:
                print(f"      FAILED: no donor found for {spec['tag']} via "
                      f"{' -> '.join(allow)}")
                failures.append((comp, spec["tag"]))
                continue

            # --- element swap onto the target chemistry -------------------------------
            swap, why = build_swap(found["donor"].split(" ")[0], spec["target"], Composition) \
                if found["source"] != "builtin" else ({}, None)
            if why:
                print(f"      FAILED: {why}")
                failures.append((comp, spec["tag"]))
                continue

            struct = apply_swap(found["struct"], swap)

            # --- normalize the SETTING before checking the site count -----------------
            # MP, and most CIF sources, store the PRIMITIVE cell. For a CENTRED lattice
            # that is not the conventional cell the prototype is defined by:
            #     R-3m  Th2Zn17 arrives as 19 sites against a spec of 57
            #     I4/mmm ThMn12  arrives as 13 sites against a spec of 26
            # Both are the correct structure in a different setting, but the site-count
            # check below rejects them -- which is exactly what silently dropped the
            # Th2Zn17 and ThMn12 templates on 2026-07-25, with no fallback to another
            # source because the source loop had already committed to this donor.
            # Primitive (P) lattices are unaffected: CaCu5 and Th2Ni17 pass unchanged.
            n_before = len(struct)
            try:
                struct = SpacegroupAnalyzer(
                    struct, symprec=args.symprec).get_conventional_standard_structure()
                if len(struct) != n_before:
                    print(f"      setting: primitive {n_before} sites "
                          f"-> conventional {len(struct)} sites")
            except Exception as e:                                          # noqa: BLE001
                print(f"      ! could not standardize the setting "
                      f"({type(e).__name__}: {e}); using the donor cell as supplied")

            # --- verify what we actually built ---------------------------------------
            got_formula = struct.composition.reduced_formula
            want_formula = Composition(spec["target"]).reduced_formula
            problems = []
            # A partially-occupied donor cannot be used: StructureMatcher needs an
            # ordered cell, and a stabilized ternary (CeFe11Ti and friends) is exactly
            # where a disordered MP entry is likely to turn up.
            if not struct.is_ordered:
                problems.append("donor is disordered (partial site occupancies)")
            if got_formula != want_formula:
                problems.append(f"formula {got_formula} != {want_formula}")
            if len(struct) != spec["n_sites"]:
                problems.append(f"{len(struct)} sites != expected {spec['n_sites']}")
            try:
                final_sg = SpacegroupAnalyzer(
                    struct, symprec=args.symprec).get_space_group_symbol()
            except Exception:                                               # noqa: BLE001
                final_sg = "?"
            if _norm_sg(final_sg) != _norm_sg(spec["sg"]):
                problems.append(f"SG {final_sg} != {spec['sg']}")

            if problems:
                # A site-count or formula mismatch means this is not the prototype we
                # asked for. Refuse it rather than scoring candidates against it.
                print(f"      FAILED verification: {'; '.join(problems)}")
                failures.append((comp, spec["tag"]))
                continue

            path = comp_dir / f"{spec['tag']}_{found['source_id']}.cif"
            struct.to(filename=str(path))

            # A donor with more elements than the target went through the stabilizer
            # collapse in build_swap(); say so, because the template is then a
            # hypothetical composition sitting on a real prototype geometry.
            collapsed = (found["source"] != "builtin" and
                         len(Composition(found["donor"].split(" ")[0]).elements)
                         > len(Composition(spec["target"]).elements))
            if collapsed:
                used_collapsed.append(f"{comp}/{spec['tag']} (donor {found['donor']})")

            swap_s = (", ".join(f"{k}->{v}" for k, v in swap.items())
                      if swap else "(none)")
            flag = ("  ** IDEALIZED **" if found["source"] == "builtin"
                    else ("  ** STABILIZER COLLAPSED **" if collapsed else ""))
            print(f"      OK  {found['source']}:{found['source_id']}  donor={found['donor']}"
                  f"  swap={swap_s}  SG={final_sg}  sites={len(struct)}{flag}")
            print(f"          {found['note']}")
            print(f"          -> {path}")
            if found["source"] == "builtin":
                used_builtin.append(f"{comp}/{spec['tag']}")

            entries.append(dict(
                tag=spec["tag"], family=spec["family"], required_sg=spec["sg"],
                target_formula=spec["target"], donor=found["donor"],
                source=found["source"], source_id=found["source_id"],
                swap={str(k): str(v) for k, v in swap.items()},
                detected_sg=final_sg, n_sites=len(struct),
                stabilizer_collapsed=bool(collapsed),
                volume=round(struct.volume, 4), note=found["note"],
                cif=str(path.relative_to(out_root)),
                idealized=(found["source"] == "builtin"),
            ))

        manifest[comp] = entries
        print()

    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    # --- summary ------------------------------------------------------------------
    print("=" * 100)
    print("SUMMARY")
    print("=" * 100)
    print(f"  {'Composition':<12} {'Prototype':<9} {'Target':<10} {'SG':<10} "
          f"{'Sites':>5}  Source")
    print(f"  {'-'*12} {'-'*9} {'-'*10} {'-'*10} {'-'*5}  {'-'*40}")
    for comp, entries in manifest.items():
        if not entries:
            print(f"  {comp:<12} {'(none built)':<9}")
            continue
        for e in entries:
            src = f"{e['source']}:{e['source_id']}"
            if e["idealized"]:
                src += "  ** IDEALIZED **"
            elif e.get("stabilizer_collapsed"):
                src += "  ** STABILIZER COLLAPSED **"
            print(f"  {comp:<12} {e['tag']:<9} {e['target_formula']:<10} "
                  f"{e['detected_sg']:<10} {e['n_sites']:>5}  {src}")
    print()
    print(f"  manifest -> {out_root / 'manifest.json'}")

    if used_builtin:
        print()
        print("  WARNING: idealized builtin prototypes were used for: "
              + ", ".join(used_builtin))
        print("  Their free positional parameters are literature-typical values, not "
              "refined for")
        print("  this chemistry. Match RATES against them are meaningful; the RMS values "
              "are not")
        print("  comparable to the pilot's MP-referenced numbers. Prefer a real donor "
              "(--from-dir")
        print("  or --source mp) before quoting these in a manuscript.")

    if used_collapsed:
        print()
        print("  NOTE: a stabilized ternary donor was folded to the binary prototype for: "
              + ", ".join(used_collapsed))
        print("  The minority stabilizer (Ti/V/Mo) was mapped onto the target host metal, "
              "giving the")
        print("  prototype's site topology at a hypothetical binary composition. This is a "
              "REAL")
        print("  prototype geometry -- unlike --allow-builtin -- but the composition is "
              "hypothetical,")
        print("  so it remains a geometric reference and never a stability claim. Say so "
              "wherever")
        print("  the resulting match rates are reported.")

    if failures:
        print()
        print("  FAILED (no template built): "
              + ", ".join(f"{c}/{t}" for c, t in failures))
        print("  compare_to_prototype.py will have nothing to score these against. "
              "Supply a")
        print("  reference CIF via --from-dir, set MP_API_KEY, or pass --allow-builtin.")
        sys.exit(1)

    print("\nDone.")


if __name__ == "__main__":
    main()
