"""
Build Comp-Broad and Magnet-NNk per the V1 design spec, and report their
actual sizes and composition statistics.

Usage:
    python build_datasets.py --selftest
    python build_datasets.py --sources mp,jarvis,nemad,curated,magndata   # quick build
    python build_datasets.py                          # v1.1 default: ALL sources (overnight)

Outputs (data/out/):
    comp_broad.csv        pretraining corpus (canonical compositions)
    magnet_nnk.csv        magnetic fine-tuning corpus (+ labels/metadata)
    drop_log.csv          every record dropped during canonicalization, with reason
    excluded_4f_review.csv  4f-containing entries excluded only by the DFT gate
    suspect_moments.csv   Magnet-NNk entries with moment > SUSPECT_MOMENT_UB (review)
    holdout_report.txt    presence/carving status of the 7 targeted holdout phases
    dataset_report.md     sizes + composition statistics (the deliverable numbers)

v1.1 (21 July 2026): MAGNDATA in default sources (top-ranked orderings, with
override accounting), compounds-only floor MIN_ELEMENTS=2 at set construction
(unaries stay in merged data as unit-sanity anchors), MP per-magnetic-site
moments honored first, suspect-moment review file.
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from math import gcd

import config as cfg
from sources import LOADERS, norm_ordering, _rec  # noqa: F401 (_rec used in selftest)


def log(msg):
    print(f"[build] {msg}", flush=True)


# ======================================================================
# 1. Canonicalization (spec sections 2.1-2.2, 3)
# ======================================================================
_EN_CACHE = {}


def electronegativity(sym):
    """Pauling EN with a deterministic, never-raising fallback."""
    if sym in _EN_CACHE:
        return _EN_CACHE[sym]
    x = 99.0  # unknown symbols sort last, deterministically (symbol tiebreak)
    try:
        from pymatgen.core import Element
        e = Element(sym)
        x = e.X
        if x is None or x != x:  # missing/NaN electronegativity
            x = 10.0 + e.Z / 1000.0
    except Exception:  # noqa: BLE001  (not a real element)
        x = 99.0
    _EN_CACHE[sym] = x
    return x


def integerize(amts):
    """Fractional element amounts -> smallest integer formula under the caps.

    First pass: rational approximation with denominators <= MAX_DEN (tight
    tolerance). Fallback passes: coarser denominators (looser tolerance) =
    'round site fractions to the nearest admissible ratio'. Returns
    (ints, err, den) or (None, None, None) if nothing fits the atom cap.
    """
    passes = [(cfg.MAX_DEN, cfg.TOL_FINE)] + [(d, cfg.TOL_COARSE) for d in cfg.COARSE_DENS]
    for den, tol in passes:
        fr = {el: Fraction(a).limit_denominator(den) for el, a in amts.items()}
        if any(f <= 0 for f in fr.values()):
            continue
        lcm = 1
        for f in fr.values():
            lcm = lcm * f.denominator // gcd(lcm, f.denominator)
        ints = {el: int(f * lcm) for el, f in fr.items()}
        g = 0
        for v in ints.values():
            g = gcd(g, v)
        if g == 0:
            continue
        ints = {el: v // g for el, v in ints.items()}
        err = max(abs(float(fr[el]) - amts[el]) / max(abs(amts[el]), 1e-9) for el in amts)
        if err <= tol and sum(ints.values()) <= cfg.ATOM_CAP:
            return ints, err, den
    return None, None, None


def _parse_composition(formula):
    """Parse a formula string, tolerating common experimental-source noise
    ('BaFe12O19 single crystal', 'La0.67Ca0.33MnO3 (LCMO)').

    Tries a short list of cleaned candidates; every candidate must actually
    parse to count. Token-derived candidates (from multi-word strings) must
    look like formulas (>=2 elements or >=2 atoms) so stray words that happen
    to be element symbols ('In', 'I') don't slip through as unaries.
    """
    import re as _re
    from pymatgen.core import Composition
    from pymatgen.core.periodic_table import Element as _El

    s = str(formula).replace("@", "").strip()
    cands = [(s, False)]
    if "," in s:
        cands.append((s.split(",")[0].strip(), False))
    if ";" in s:
        cands.append((s.split(";")[0].strip(), False))
    s2 = _re.sub(r"\s*[\(\[][^\)\]]*[\)\]]\s*$", "", s).strip()  # trailing (...) / [...]
    if s2 and s2 != s:
        cands.append((s2, False))
    toks = s.split()
    if len(toks) > 1:
        cands.append((toks[0], True))
        cands.append((toks[-1], True))
    seen = set()
    for cand, is_token in cands:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        try:
            amts = {str(el): float(a)
                    for el, a in Composition(cand).get_el_amt_dict().items()}
        except Exception:  # noqa: BLE001
            continue
        if not amts:
            continue
        # Composition is lenient — it will happily emit fake symbols like
        # 'L'/'M' from '(LCMO)'. A candidate only counts if every symbol is
        # a real element; otherwise fall through to the cleaned candidates.
        if any(el not in _El.__members__ for el in amts):
            continue
        if is_token and len(amts) < 2 and sum(amts.values()) < 2:
            continue  # lone element word from a sentence — too ambiguous
        return amts
    return None


def canonicalize(formula):
    """Formula string -> canonical record dict, or (None, reason)."""
    from pymatgen.core import Composition
    amts = _parse_composition(formula)
    if amts is None:
        return None, "parse_error"
    # Reject placeholder/dummy species (pymatgen parses e.g. 'X' as a
    # DummySpecies) and anything that is not a real element symbol.
    from pymatgen.core.periodic_table import Element as _El
    if any(el not in _El.__members__ for el in amts):
        return None, "invalid_element"
    if any(el in cfg.EXCLUDED_ELEMENTS for el in amts):
        return None, "excluded_element"
    if len(amts) > cfg.ELEMENT_CAP:
        return None, "element_cap"
    ints, err, den = integerize(amts)
    if ints is None:
        return None, "atom_cap_or_approx"
    natoms = sum(ints.values())
    key = Composition(ints).reduced_formula
    order = sorted(ints, key=lambda el: (electronegativity(el), el))
    en_seq = " ".join(el for el in order for _ in range(ints[el]))
    n_mag = sum(n for el, n in ints.items() if el in cfg.MAG_ELEMENTS)
    return {
        "key": key,
        "ints": ints,
        "natoms": natoms,
        "nelements": len(ints),
        "en_seq": en_seq,
        "n_mag": n_mag,
        "has_4f": any(el in cfg.MAG_4F for el in ints),
        "int_err": round(err, 4),
        "int_den": den,
    }, None


def moment_per_magatom(rec, canon):
    """Compute uB per magnetic atom for one canonicalized source record."""
    if canon["n_mag"] == 0:
        return None
    # v1.1: a directly-reported per-magnetic-site moment (MP
    # total_magnetization / num_magnetic_sites) wins over every derived path —
    # it needs no composition-fraction approximation.
    if rec.get("moment_magatom") is not None:
        return abs(rec["moment_magatom"])
    if rec.get("magmom_cell") is not None and rec.get("cell_elements"):
        n_mag_cell = sum(1 for el in rec["cell_elements"] if el in cfg.MAG_ELEMENTS)
        if n_mag_cell == 0:
            return None
        return abs(rec["magmom_cell"]) / n_mag_cell
    if rec.get("moment_fu") is not None:
        return abs(rec["moment_fu"]) / canon["n_mag"]
    if rec.get("moment_atom") is not None:
        frac_mag = canon["n_mag"] / canon["natoms"]
        return abs(rec["moment_atom"]) / frac_mag
    return None


# ======================================================================
# 2. Per-source ground-state collapse + cross-source merge (spec section 2)
# ======================================================================
_GS_METRIC = {  # lower is better; None -> +inf
    "MP": "e_hull", "JARVIS": "e_hull", "OQMD": "e_hull", "AFLOW": "e_form",
}


def collapse_and_merge(canon_records):
    """canon_records: list of (rec, canon).
    Returns (merged dict key -> entry, ordering-override Counter)."""
    ord_overrides = Counter()
    per_source_best = {}   # (key, source) -> (rec, canon)
    exp_pool = defaultdict(list)  # key -> experimental (rec, canon)

    for rec, canon in canon_records:
        src, key = rec["source"], canon["key"]
        if src in cfg.EXP_SOURCES:
            exp_pool[key].append((rec, canon))
            continue
        metric = _GS_METRIC.get(src, "e_hull")
        cur = per_source_best.get((key, src))
        val = rec.get(metric)
        val = float("inf") if val is None else val
        if cur is None:
            per_source_best[(key, src)] = (rec, canon, val)
        elif val < cur[2]:
            per_source_best[(key, src)] = (rec, canon, val)

    merged = {}

    def entry(key, canon):
        return merged.setdefault(key, {
            "key": key, "natoms": canon["natoms"], "nelements": canon["nelements"],
            "en_seq": canon["en_seq"], "n_mag": canon["n_mag"],
            "has_4f": canon["has_4f"], "sources": set(),
            "exp_ordering": None, "exp_ordering_src": None, "exp_ordering_rank": -1,
            "dft_ordering": None, "tc_list": [], "tn_list": [],
            "moments": {}, "e_form": {}, "e_hull": None, "notes": set(),
        })

    for (key, src), (rec, canon, _val) in per_source_best.items():
        e = entry(key, canon)
        e["sources"].add(src)
        m = moment_per_magatom(rec, canon)
        if m is not None:
            e["moments"][src] = m
        if rec.get("e_form") is not None:
            e["e_form"][src] = rec["e_form"]
        if src == "MP":
            if rec.get("e_hull") is not None:
                e["e_hull"] = rec["e_hull"]          # single-hull rule: MP only
            if rec.get("ordering"):
                e["dft_ordering"] = rec["ordering"]  # description-grade
        if rec.get("note"):
            e["notes"].add(rec["note"])

    for key, pool in exp_pool.items():
        canon = pool[0][1]
        e = entry(key, canon)
        for rec, _c in pool:
            src = rec["source"]
            e["sources"].add(src)
            if rec.get("tc") is not None:
                e["tc_list"].append(rec["tc"])
            if rec.get("tn") is not None:
                e["tn_list"].append(rec["tn"])
            if rec.get("note"):
                e["notes"].add(rec["note"])
            o = rec.get("ordering")
            if o:
                rank = cfg.ORDERING_RANK.get(src, 0)
                if rank > e["exp_ordering_rank"]:
                    # v1.1: account for higher-rank sources OVERRIDING a
                    # different, already-set experimental ordering (e.g.
                    # MAGNDATA AFM displacing a NEMAD Tc-inferred FM).
                    if e["exp_ordering"] and o != e["exp_ordering"]:
                        ord_overrides[f"{src} {o} over "
                                      f"{e['exp_ordering_src']} {e['exp_ordering']}"] += 1
                    e["exp_ordering"], e["exp_ordering_src"] = o, src
                    e["exp_ordering_rank"] = rank

    for e in merged.values():
        e["tc"] = _median(e["tc_list"])
        e["tn"] = _median(e["tn_list"])
        e["moment"], e["moment_src"] = None, None
        for src in cfg.MOMENT_SOURCE_RANK:
            if src in e["moments"]:
                e["moment"], e["moment_src"] = e["moments"][src], src
                break
        e["e_form_best"] = None
        for src in cfg.EFORM_SOURCE_RANK:
            if src in e["e_form"]:
                e["e_form_best"] = e["e_form"][src]
                break
    return merged, ord_overrides


def _median(vals):
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# ======================================================================
# 3. Set construction: Comp-Broad + Magnet-NNk gates (spec sections 2, 2.1)
# ======================================================================
def magnet_gate(e):
    """Spec gate. Returns (include: bool, gate_path or exclusion reason)."""
    if e["n_mag"] < 1:
        return False, "no_magnetic_atoms"
    exp = e["exp_ordering"]
    if exp in ("FM", "FiM"):
        return True, f"experimental:{e['exp_ordering_src']}"
    if exp in ("AFM", "NM"):
        return False, f"experimental_{exp}"
    if e["dft_ordering"] in ("AFM", "NM"):
        return False, f"dft_{e['dft_ordering']}"
    if e["moment"] is not None and e["moment"] >= cfg.MOMENT_GATE:
        return True, f"dft_moment:{e['moment_src']}"
    return False, ("moment_below_gate" if e["moment"] is not None else "no_moment_no_label")


def holdout_keys():
    from pymatgen.core import Composition
    return {Composition(f).reduced_formula for f in cfg.HOLDOUT_PHASES}


def build_sets(merged):
    holds = holdout_keys()
    comp_broad, magnet, review_4f, hold_hits = [], [], [], {}
    min_el = getattr(cfg, "MIN_ELEMENTS", 1)
    floor_stats = {"comp_broad": 0, "magnet": 0}

    for key, e in merged.items():
        in_dft = bool(e["sources"] & cfg.DFT_SOURCES)
        in_broad = in_dft or (cfg.INCLUDE_EXPERIMENTAL_IN_BROAD and bool(e["sources"]))
        is_hold = key in holds
        if is_hold:
            hold_hits[key] = sorted(e["sources"])

        include, gate = magnet_gate(e)
        # v1.1 compounds-only floor: unaries are excluded from BOTH corpora at
        # set construction but remain in `merged` (unit-sanity anchors).
        if e["nelements"] < min_el:
            if in_broad and not (is_hold and cfg.HOLDOUT_FROM_BROAD):
                floor_stats["comp_broad"] += 1
            if include and not is_hold:
                floor_stats["magnet"] += 1
            continue
        if is_hold:
            if include:
                gate += "|CARVED_OUT_HOLDOUT"
            include = False
        if in_broad and not (is_hold and cfg.HOLDOUT_FROM_BROAD):
            comp_broad.append(e)
        if include:
            e["gate"] = gate
            magnet.append(e)
        elif e["has_4f"] and not is_hold and gate in (
                "moment_below_gate", "no_moment_no_label"):
            # Spec: a rare-earth entry is never excluded *solely* on a DFT
            # moment without review — capture for experimental follow-up.
            review_4f.append((e, gate))
    return comp_broad, magnet, review_4f, hold_hits, floor_stats


# ======================================================================
# 4. Statistics + report (the "actual sizes and composition statistics")
# ======================================================================
def _dist(counter, total):
    return "; ".join(f"{k}: {v} ({100.0 * v / max(total, 1):.1f}%)"
                     for k, v in sorted(counter.items()))


def _pctl(sorted_vals, p):
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def atom_stats(entries):
    ns = sorted(e["natoms"] for e in entries)
    if not ns:
        return "n/a"
    return (f"min {ns[0]}, median {_pctl(ns, 0.5)}, p90 {_pctl(ns, 0.9)}, "
            f"max {ns[-1]}; <=20 atoms: {sum(1 for n in ns if n <= 20)} "
            f"({100.0 * sum(1 for n in ns if n <= 20) / len(ns):.1f}%)")


def top_elements(entries, k=20):
    c = Counter()
    for e in entries:
        for el in set(e["en_seq"].split()):
            c[el] += 1
    return ", ".join(f"{el} ({n})" for el, n in c.most_common(k))


def write_report(path, funnel, merged, broad, magnet, review_4f, hold_hits,
                 sources_used, warnings=None, ord_overrides=None,
                 floor_stats=None):
    L = []
    L.append("# Dataset build report — Comp-Broad and Magnet-NNk (V1.1 spec)\n")
    L.append(f"Sources used: {', '.join(sources_used)}. "
             f"Caps: {getattr(cfg, 'MIN_ELEMENTS', 1)}-{cfg.ELEMENT_CAP} elements, "
             f"<= {cfg.ATOM_CAP} atoms. "
             f"DFT moment gate: >= {cfg.MOMENT_GATE} uB/magnetic atom.\n")
    if warnings:
        L.append("## *** WARNINGS — DO NOT FINALIZE THIS BUILD ***\n")
        for w in warnings:
            L.append(f"- {w}")
        L.append("")

    L.append("## 1. Actual sizes\n")
    L.append(f"- Merged unique canonical compositions: **{len(merged)}**")
    L.append(f"- **Comp-Broad: {len(broad)}** compositions")
    L.append(f"- **Magnet-NNk: {len(magnet)}** compositions")
    L.append(f"- 4f entries flagged for review (excluded only by DFT gate): {len(review_4f)}")
    if floor_stats:
        L.append(f"- Compounds-only floor (MIN_ELEMENTS="
                 f"{getattr(cfg, 'MIN_ELEMENTS', 1)}): excluded "
                 f"{floor_stats.get('comp_broad', 0)} unary compositions from "
                 f"Comp-Broad, {floor_stats.get('magnet', 0)} from Magnet-NNk "
                 f"(kept in merged data as unit-sanity anchors)")
    L.append("")
    if ord_overrides:
        L.append("## Ordering overrides (higher-rank source displaced a "
                 "DIFFERENT lower-rank experimental ordering)\n")
        L.append(f"- Total overrides: {sum(ord_overrides.values())}")
        for k, n in ord_overrides.most_common(12):
            L.append(f"- {k}: {n}")
        L.append("")

    L.append("## 2. Canonicalization funnel (per source)\n")
    L.append("| Source | raw | kept | parse_error | invalid_element | excluded_element | element_cap | atom_cap/approx |")
    L.append("|---|---|---|---|---|---|---|---|")
    for src, f in sorted(funnel.items()):
        L.append(f"| {src} | {f['raw']} | {f['kept']} | {f.get('parse_error', 0)} | "
                 f"{f.get('invalid_element', 0)} | "
                 f"{f.get('excluded_element', 0)} | {f.get('element_cap', 0)} | "
                 f"{f.get('atom_cap_or_approx', 0)} |")
    L.append("")

    for name, entries in (("Comp-Broad", broad), ("Magnet-NNk", magnet)):
        L.append(f"## {name} composition statistics\n")
        ec = Counter(e["nelements"] for e in entries)
        L.append(f"- Element-count distribution: {_dist(ec, len(entries))}")
        L.append(f"- Atom-count: {atom_stats(entries)}")
        L.append(f"- Top elements: {top_elements(entries)}")
        ce = sum(1 for e in entries if " Ce" in " " + e["en_seq"])
        L.append(f"- Ce-containing: {ce}")
        subset = {"Ce", "Co", "Fe", "Cu"}
        focus = sum(1 for e in entries if set(e["en_seq"].split()) <= subset)
        L.append(f"- Within {{Ce,Co,Fe,Cu}} only: {focus}")
        retm = sum(1 for e in entries
                   if (set(e["en_seq"].split()) & cfg.MAG_4F)
                   and (set(e["en_seq"].split()) & {"Fe", "Co", "Ni"}))
        L.append(f"- RE-TM (4f + Fe/Co/Ni): {retm}\n")

    L.append("## Magnet-NNk labels\n")
    gates = Counter(e["gate"].split(":")[0] for e in magnet)
    L.append(f"- Gate path: {_dist(gates, len(magnet))}")
    orderings = Counter(e["exp_ordering"] or "(moment-gate only)" for e in magnet)
    L.append(f"- Experimental ordering: {_dist(orderings, len(magnet))}")
    tc_have = [e["tc"] for e in magnet if e["tc"] is not None]
    if tc_have:
        s = sorted(tc_have)
        buckets = Counter("<100K" if t < 100 else "100-300K" if t < 300
                          else "300-600K" if t < 600 else ">600K" for t in s)
        L.append(f"- Tc coverage: {len(s)} of {len(magnet)} "
                 f"({100.0 * len(s) / max(len(magnet), 1):.1f}%); median {_pctl(s, 0.5):.0f} K; "
                 f"buckets: {_dist(buckets, len(s))}")
    else:
        L.append("- Tc coverage: none loaded (add NEMAD/curated CSVs)")
    moms = sorted(e["moment"] for e in magnet if e["moment"] is not None)
    if moms:
        L.append(f"- Moment per magnetic atom (uB): median {_pctl(moms, 0.5):.2f}, "
                 f"p90 {_pctl(moms, 0.9):.2f}, max {moms[-1]:.2f} "
                 f"(n={len(moms)})")
        thr = getattr(cfg, "SUSPECT_MOMENT_UB", 12.0)
        n_sus = sum(1 for m in moms if m > thr)
        L.append(f"- Moments > {thr} uB/magnetic atom (physically suspect — "
                 f"max real 4f ~10.6): {n_sus} -> written to suspect_moments.csv "
                 f"for review (never silently dropped)")
    L.append(f"- 4f-flagged entries in Magnet-NNk: {sum(1 for e in magnet if e['has_4f'])}\n")

    L.append("## Holdout phases (targeted recovery test)\n")
    for f in cfg.HOLDOUT_PHASES:
        from pymatgen.core import Composition
        k = Composition(f).reduced_formula
        src = hold_hits.get(k)
        status = f"present in {src}; carved out" if src else "NOT FOUND in loaded sources"
        L.append(f"- {f}: {status}")
    L.append("")

    L.append("## Unit sanity (verify after first real pull)\n")
    any_ref = False
    for f, (exp, note) in cfg.SANITY_REFS.items():
        from pymatgen.core import Composition
        k = Composition(f).reduced_formula
        e = merged.get(k)
        if e and e["moments"]:
            any_ref = True
            per_src = ", ".join(f"{s}: {m:.2f}" for s, m in sorted(e["moments"].items()))
            L.append(f"- {f}: expected ~{exp} uB/mag-atom ({note}); loaded -> {per_src}")
    if not any_ref:
        L.append("- (reference compounds not in loaded data)")
    L.append("")

    with open(path, "w") as fh:
        fh.write("\n".join(L))
    log(f"report -> {path}")
    return "\n".join(L)


# ======================================================================
# 5. Output writers
# ======================================================================
def write_csvs(out_dir, broad, magnet, drop_log, review_4f):
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "comp_broad.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["formula", "nelements", "natoms", "en_sequence", "sources"])
        for e in sorted(broad, key=lambda x: x["key"]):
            w.writerow([e["key"], e["nelements"], e["natoms"], e["en_seq"],
                        "|".join(sorted(e["sources"]))])

    with open(os.path.join(out_dir, "magnet_nnk.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["formula", "nelements", "natoms", "en_sequence", "gate",
                    "exp_ordering", "exp_ordering_src", "dft_ordering",
                    "moment_uB_per_magatom", "moment_src", "tc_K", "tn_K",
                    "e_form_eV_atom", "e_hull_eV_atom", "has_4f", "sources", "notes"])
        for e in sorted(magnet, key=lambda x: x["key"]):
            w.writerow([e["key"], e["nelements"], e["natoms"], e["en_seq"], e["gate"],
                        e["exp_ordering"] or "", e["exp_ordering_src"] or "",
                        e["dft_ordering"] or "",
                        f"{e['moment']:.4f}" if e["moment"] is not None else "",
                        e["moment_src"] or "",
                        f"{e['tc']:.1f}" if e["tc"] is not None else "",
                        f"{e['tn']:.1f}" if e["tn"] is not None else "",
                        f"{e['e_form_best']:.4f}" if e["e_form_best"] is not None else "",
                        f"{e['e_hull']:.4f}" if e["e_hull"] is not None else "",
                        int(e["has_4f"]), "|".join(sorted(e["sources"])),
                        "|".join(sorted(e["notes"]))])

    with open(os.path.join(out_dir, "drop_log.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "sid", "formula", "reason"])
        w.writerows(drop_log)

    with open(os.path.join(out_dir, "excluded_4f_review.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["formula", "reason", "moment_uB_per_magatom", "moment_src", "sources"])
        for e, reason in sorted(review_4f, key=lambda x: x[0]["key"]):
            w.writerow([e["key"], reason,
                        f"{e['moment']:.4f}" if e["moment"] is not None else "",
                        e["moment_src"] or "", "|".join(sorted(e["sources"]))])

    # v1.1: suspect-moment review file (report-and-review, never silent drops)
    thr = getattr(cfg, "SUSPECT_MOMENT_UB", 12.0)
    suspects = sorted((e for e in magnet
                       if e["moment"] is not None and e["moment"] > thr),
                      key=lambda e: -e["moment"])
    with open(os.path.join(out_dir, "suspect_moments.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["formula", "moment_uB_per_magatom", "moment_src", "gate",
                    "exp_ordering", "sources"])
        for e in suspects:
            w.writerow([e["key"], f"{e['moment']:.4f}", e["moment_src"] or "",
                        e["gate"], e["exp_ordering"] or "",
                        "|".join(sorted(e["sources"]))])


# ======================================================================
# 6. Orchestration
# ======================================================================
def run(sources, out_dir):
    os.makedirs(cfg.RAW_DIR, exist_ok=True)
    raw = []
    for s in sources:
        loader = LOADERS.get(s)
        if not loader:
            log(f"unknown source '{s}' — skipped")
            continue
        try:
            raw.extend(loader(cfg, log))
        except Exception as exc:  # noqa: BLE001
            log(f"{s}: loader failed ({exc}) — continuing without it")

    funnel = defaultdict(lambda: Counter())
    canon_records, drop_log = [], []
    for rec in raw:
        funnel[rec["source"]]["raw"] += 1
        canon, reason = canonicalize(rec["formula"])
        if canon is None:
            funnel[rec["source"]][reason] += 1
            drop_log.append([rec["source"], rec["sid"], rec["formula"], reason])
            continue
        funnel[rec["source"]]["kept"] += 1
        canon_records.append((rec, canon))

    # Loud check: every requested source must actually contribute records.
    src_label = {"mp": "MP", "jarvis": "JARVIS", "oqmd": "OQMD",
                 "aflow": "AFLOW", "nemad": "NEMAD", "magndata": "MAGNDATA",
                 "curated": "CURATED"}
    src_counts = Counter(r["source"] for r in raw)
    warnings = []
    for s in sources:
        lbl = src_label.get(s)
        if lbl and src_counts.get(lbl, 0) == 0:
            w = (f"Requested source '{s}' produced ZERO records this run "
                 f"(loader failed or data files missing) — the build is "
                 f"incomplete without it. Check the console log above.")
            log("WARNING: " + w)
            warnings.append(w)

    merged, ord_overrides = collapse_and_merge(canon_records)
    broad, magnet, review_4f, hold_hits, floor_stats = build_sets(merged)
    write_csvs(out_dir, broad, magnet, drop_log, review_4f)
    report = write_report(os.path.join(out_dir, "dataset_report.md"),
                          funnel, merged, broad, magnet, review_4f, hold_hits,
                          sources, warnings=warnings,
                          ord_overrides=ord_overrides, floor_stats=floor_stats)
    with open(os.path.join(out_dir, "holdout_report.txt"), "w") as fh:
        for f in cfg.HOLDOUT_PHASES:
            from pymatgen.core import Composition
            k = Composition(f).reduced_formula
            fh.write(f"{f}\t{'present:' + ','.join(hold_hits[k]) if k in hold_hits else 'absent'}\n")
    print("\n" + "=" * 70)
    print(report)
    return broad, magnet


# ======================================================================
# 7. Self-test (no network, no keys): validates every rule in the spec
# ======================================================================
def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    print("Self-test 1: canonicalization / integerization")
    c, _ = canonicalize("CeCo5")
    check("CeCo5 -> 6 atoms, key CeCo5", c and c["natoms"] == 6 and c["key"] == "CeCo5")
    check("CeCo5 en_seq starts with Ce", c and c["en_seq"].split()[0] == "Ce")
    c, _ = canonicalize("SrTiO3")
    check("SrTiO3 en_seq == 'Sr Ti O O O'", c and c["en_seq"] == "Sr Ti O O O")
    c, _ = canonicalize("Ce(Co0.9Cu0.1)5")
    check("Ce(Co0.9Cu0.1)5 -> Ce2Co9Cu (12 atoms)",
          c and c["key"] == "Ce2Co9Cu" and c["natoms"] == 12)
    c, _ = canonicalize("La0.7Sr0.3MnO3")
    check("La0.7Sr0.3MnO3 rounds within cap (<=40 atoms)", c is not None and c["natoms"] <= 40)
    c, r = canonicalize("CeCo0.037Ni4.963")
    check("un-approximable fraction dropped", c is None and r == "atom_cap_or_approx")
    c, r = canonicalize("XeF2")
    check("excluded element dropped", c is None and r == "excluded_element")
    c, r = canonicalize("YbX2")
    check("dummy/placeholder species dropped",
          c is None and r in ("invalid_element", "parse_error"))
    check("electronegativity never raises on junk symbol",
          electronegativity("Xx") == 99.0)
    c, _ = canonicalize("BaFe12O19 single crystal")
    check("trailing words cleaned ('BaFe12O19 single crystal')",
          c is not None and c["key"] == "BaFe12O19")
    c, _ = canonicalize("La0.67Ca0.33MnO3 (LCMO)")
    check("trailing annotation cleaned ('La0.67Ca0.33MnO3 (LCMO)')",
          c is not None and c["natoms"] <= cfg.ATOM_CAP)
    c, r = canonicalize("unknown magnetic material")
    check("pure-word strings still rejected", c is None and r == "parse_error")
    c, r = canonicalize("CeCoFeCuB")
    check("5-element formula dropped", c is None and r == "element_cap")

    print("Self-test 2: gate logic on synthetic records")
    # MP synthetic records use moment_atom (uB per atom), mirroring the fixed
    # loader (per-atom field; cell-size independent).
    synth = [
        _rec(source="MP", sid="mp-1", formula="Fe2CoSi", ordering="FM",
             ordering_grade="dft", moment_atom=1.2, e_hull=0.0),         # 1.6/magatom -> in
        _rec(source="MP", sid="mp-2", formula="MnCu3", ordering=None,
             ordering_grade="dft", moment_atom=0.075, e_hull=0.1),       # 0.3 < 0.5 -> out
        _rec(source="MP", sid="mp-3", formula="NiO", ordering="AFM",
             ordering_grade="dft", moment_atom=1.0, e_hull=0.0),         # dft AFM -> out
        _rec(source="NEMAD", sid="n-1", formula="Y3Fe5O12", ordering="FiM",
             ordering_grade="exp", tc=560.0),                            # exp FiM -> in
        _rec(source="MP", sid="mp-4", formula="Y3Fe5O12", moment_atom=0.025,
             ordering_grade="dft", e_hull=0.0),  # near-compensation FiM, protected by exp label
        _rec(source="NEMAD", sid="n-2", formula="Cr2O3", ordering="AFM",
             ordering_grade="exp", tn=307.0),                            # exp AFM -> out
        _rec(source="CURATED", sid="c-1", formula="Co2FeSi", ordering="FM",
             ordering_grade="exp", tc=1100.0),                           # exp FM -> in
        _rec(source="JARVIS", sid="j-1", formula="GdN", magmom_cell=14.2,
             cell_elements=["Gd", "Gd", "N", "N"], ordering_grade="dft"),  # 7.1 -> in
        _rec(source="MP", sid="mp-5", formula="CeRu2", moment_atom=0.0667,
             ordering_grade="dft", e_hull=0.0),                          # 4f, gate-only excl -> review
        _rec(source="MP", sid="mp-6", formula="CeCo5", ordering="FM",
             ordering_grade="dft", moment_atom=1.1667, e_hull=0.0),      # holdout -> carved
        _rec(source="NEMAD", sid="n-3", formula="Ce2Co17", ordering="FM",
             ordering_grade="exp", tc=1083.0),                           # holdout -> carved
        _rec(source="MP", sid="mp-7", formula="SrTiO3", moment_atom=0.0,
             ordering="NM", ordering_grade="dft", e_hull=0.0),           # no mag atoms -> out
        # --- v1.1 cases ---
        _rec(source="MP", sid="mp-8", formula="Gd", ordering="FM",
             ordering_grade="dft", moment_atom=7.5, e_hull=0.0),         # unary -> floored, stays merged
        _rec(source="NEMAD", sid="n-4", formula="MnF2", ordering="FM",
             ordering_grade="exp", tc=100.0, note="deliberately wrong"), # to be overridden
        _rec(source="MAGNDATA", sid="0.999", formula="MnF2", ordering="AFM",
             ordering_grade="exp", tn=67.0),                             # overrides NEMAD -> out
        _rec(source="MP", sid="mp-9", formula="Mn3Ga", ordering="FiM",
             ordering_grade="dft", moment_magatom=0.85, moment_atom=9.9,
             e_hull=0.0),  # per-magnetic-site field must WIN over per-atom
    ]
    funnel = defaultdict(Counter)
    canon_records, drops = [], []
    for rec in synth:
        canon, reason = canonicalize(rec["formula"])
        if canon:
            canon_records.append((rec, canon))
        else:
            drops.append(reason)
    merged, ord_overrides = collapse_and_merge(canon_records)
    broad, magnet, review_4f, hold_hits, floor_stats = build_sets(merged)
    keys = {e["key"] for e in magnet}

    check("Fe2CoSi included via DFT moment gate", "CoSiFe2" in keys or any(
        e["key"] for e in magnet if set(e["en_seq"].split()) == {"Fe", "Co", "Si"}))
    check("MnCu3 excluded (moment below gate)",
          not any(set(e["en_seq"].split()) == {"Mn", "Cu"} for e in magnet))
    check("NiO excluded (DFT AFM)",
          not any(set(e["en_seq"].split()) == {"Ni", "O"} for e in magnet))
    yig = [e for e in magnet if set(e["en_seq"].split()) == {"Y", "Fe", "O"}]
    check("Y3Fe5O12 included via experimental FiM (ferrimagnet protection)",
          len(yig) == 1 and yig[0]["gate"].startswith("experimental"))
    check("Cr2O3 excluded (experimental AFM)",
          not any(set(e["en_seq"].split()) == {"Cr", "O"} for e in magnet))
    check("GdN included via JARVIS cell moment",
          any(set(e["en_seq"].split()) == {"Gd", "N"} for e in magnet))
    check("CeRu2 captured in 4f review list",
          any(e["key"] == "CeRu2" for e, _ in review_4f))
    check("holdouts carved from Magnet-NNk",
          not any(e["key"] in ("CeCo5", "Ce2Co17") for e in magnet))
    check("holdouts carved from Comp-Broad (HOLDOUT_FROM_BROAD)",
          not any(e["key"] in ("CeCo5", "Ce2Co17") for e in broad))
    check("holdout presence recorded", "CeCo5" in hold_hits and "Ce2Co17" in hold_hits)
    check("SrTiO3 excluded (no magnetic atoms)",
          not any(e["key"] == "SrTiO3" for e in magnet))
    check("Tc metadata carried (Y3Fe5O12 tc=560)",
          yig and abs((yig[0]["tc"] or 0) - 560.0) < 1e-6)

    print("Self-test 2b: v1.1 rules (floor / override / per-magnetic-site moment)")
    check("unary Gd kept in merged data (unit-sanity anchor)", "Gd" in merged)
    check("unary Gd excluded from Comp-Broad (MIN_ELEMENTS floor)",
          not any(e["key"] == "Gd" for e in broad))
    check("unary Gd excluded from Magnet-NNk (MIN_ELEMENTS floor)",
          "Gd" not in keys)
    check("floor counted in both corpora",
          floor_stats["comp_broad"] >= 1 and floor_stats["magnet"] >= 1)
    mnf2 = merged.get("MnF2")
    check("MAGNDATA AFM overrides NEMAD FM (rank)",
          mnf2 is not None and mnf2["exp_ordering"] == "AFM"
          and mnf2["exp_ordering_src"] == "MAGNDATA")
    check("override accounted", sum(ord_overrides.values()) == 1)
    check("MnF2 excluded from Magnet-NNk after override",
          not any(e["key"] == "MnF2" for e in magnet))
    mn3ga = [e for e in magnet if set(e["en_seq"].split()) == {"Mn", "Ga"}]
    check("per-magnetic-site moment wins over per-atom (Mn3Ga -> 0.85)",
          len(mn3ga) == 1 and abs(mn3ga[0]["moment"] - 0.85) < 1e-9)

    print("Self-test 2c: MAGNDATA loader (fetcher schema)")
    import tempfile
    import types
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "magndata.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["label", "formula", "ordering", "ordering_page",
                        "ordering_mcif", "net_uB_per_magatom",
                        "transition_temperature_K", "incommensurate", "msg", "url"])
            w.writerow(["0.1", "NiCr2O4", "FiM", "FiM", "FiM", "0.12", "74.0", "0", "F d' d' d", "u"])
            w.writerow(["0.2", "GdB4", "AFM", "", "AFM", "0.0", "42.0", "0", "P 4/m' b' m'", "u"])
            w.writerow(["1.9", "TbMn2O5", "FiM", "", "FiM", "0.3", "40.0", "1", "X", "u"])
            w.writerow(["0.3", "", "AFM", "", "AFM", "0.0", "10.0", "0", "X", "u"])
        shim = types.SimpleNamespace(RAW_DIR=td)
        mrecs = LOADERS["magndata"](shim, lambda m: None)
        check("3 rows loaded, 1 formula-less skipped", len(mrecs) == 3)
        by = {r["sid"]: r for r in mrecs}
        check("commensurate FiM -> exp ordering + tc",
              by["0.1"]["ordering"] == "FiM" and by["0.1"]["ordering_grade"] == "exp"
              and by["0.1"]["tc"] == 74.0 and by["0.1"]["tn"] is None)
        check("commensurate AFM -> tn not tc",
              by["0.2"]["ordering"] == "AFM" and by["0.2"]["tn"] == 42.0
              and by["0.2"]["tc"] is None)
        check("incommensurate -> ordering withheld, note tagged",
              by["1.9"]["ordering"] is None and by["1.9"]["ordering_grade"] is None
              and "incommensurate" in by["1.9"]["note"] and by["1.9"]["tc"] == 40.0)

    print("Self-test 3: mini end-to-end outputs")
    out = os.path.join(cfg.OUT_DIR, "selftest")
    write_csvs(out, broad, magnet, [["X", "x", "Xx", "demo"]], review_4f)
    write_report(os.path.join(out, "dataset_report.md"),
                 funnel, merged, broad, magnet, review_4f, hold_hits, ["selftest"],
                 ord_overrides=ord_overrides, floor_stats=floor_stats)
    check("report file written",
          os.path.exists(os.path.join(out, "dataset_report.md")))
    check("suspect_moments.csv written",
          os.path.exists(os.path.join(out, "suspect_moments.csv")))

    print("\nSELFTEST:", "ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


# ======================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", default=",".join(cfg.DEFAULT_SOURCES),
                    help="comma list of: mp,jarvis,oqmd,aflow,nemad,magndata,curated | all")
    ap.add_argument("--out", default=cfg.OUT_DIR)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())

    sources = list(LOADERS) if args.sources.strip() == "all" \
        else [s.strip() for s in args.sources.split(",") if s.strip()]
    run(sources, args.out)


if __name__ == "__main__":
    main()
