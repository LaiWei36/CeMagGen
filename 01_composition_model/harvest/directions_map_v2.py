#!/usr/bin/env python3
"""
directions_map_v2.py — grouped, novelty-first directions map for cap-40 pools.

Supersedes directions_map.py for the harvest-cap redo (2026-09-15);
directions_map.py stays untouched as the generator of the
2026-07 basis (directions_ce_focus_base_3.csv, 806/763). Changes here:

  1. DILUTE FILTER (new): a composition whose ratio matches NO family and
     whose largest element holds >= --dilute of the atoms (default 0.85) is
     dropped as length-tail junk (Ce2Fe33 and kin). In-family compositions
     are EXEMPT whatever their dilution, because high-TM families are real
     (a binary 1:12 is 92.3% TM, a 1:13 is 92.9%). --dilute 0 disables the
     filter, which reproduces directions_map.py's counts exactly.
     (Reducible formulas need no new handling: reduced_key always gcd-reduces,
     in v1 as here, so Ce4Fe34 has always counted as Ce2Fe17.)
  2. 3d FLAG (new): has_3d = yes iff the composition contains Co or Fe.
     Rows without either (the Ce-Cu binaries) cannot host 3d ferromagnetism:
     they are KEPT in the CSV, flagged, but excluded from the .md family
     listings and from every quoted family count.
  3. TM-SUBLATTICE COLUMNS (new): fe_frac_tm and cu_frac_tm = Fe and Cu as
     fractions of (Co+Fe+Cu).
  4. NEUTRAL ORDER: within a family, novel first, then alphabetical formula.
     The Cu-ascending sort of v1 (a legacy of the Cu-substitution framing)
     is gone; cu_at_pct and cu_band stay as annotation columns.

USAGE (local; stdlib only)
  python directions_map_v2.py \
      --generated gen_ce_focus40_500k.csv \
      --comp_broad ../v1_dataset_pipeline/data/out_v11/comp_broad.csv \
      --magnet_nnk ../v1_dataset_pipeline/data/out_v11/magnet_nnk.csv \
      --out_prefix directions_ce_focus40
"""
import argparse
import csv
import datetime
import sys
from collections import Counter
from functools import reduce
from math import gcd

# ============================== CONFIG ======================================

ALLOWED_ELEMENTS = {"Ce", "Co", "Fe", "Cu"}
REQUIRE_ELEMENT = "Ce"

RARE_EARTHS = set("Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb".split())
TM_SET = set("Cr Mn Fe Co Ni Cu".split())
D3_SET = {"Co", "Fe"}            # the magnetic 3d elements of this system

FAMILIES = [
    ("1:5",    "CaCu5",             5.0,    "high uniaxial anisotropy (SmCo5-type)",       "hard"),
    ("2:17",   "Th2Zn17/Th2Ni17",   8.5,    "high-remanence backbone (Sm2Co17-type)",      "hard"),
    ("1:12",   "ThMn12",           12.0,    "high-Fe next-gen target; usually needs a stabilizer", "hard"),
    ("6:13:1", "Nd6Fe13X-type",    14/6,    "ternary R6T13X family (X = Cu here)",          "ternary"),
    ("1:13",   "NaZn13",           13.0,    "Cu-rich cage structure",                      "secondary"),
    ("2:7",    "Gd2Co7/Ce2Ni7",     3.5,    "moderate moment, secondary phase",            "secondary"),
    ("1:3",    "PuNi3",             3.0,    "intermediate moment, secondary phase",        "secondary"),
    ("1:2",    "MgCu2 Laves (C15)", 2.0,    "cubic Laves, lower anisotropy",               "secondary"),
]
FAMILY_RATIO_TOL = 0.06

CU_BANDS = [(0.0, "no Cu"), (15.0, "low Cu"), (33.0, "moderate Cu"),
            (100.0, "Cu-rich (immiscibility risk)")]

_TIER_ORDER = {"hard": 0, "ternary": 1, "secondary": 2}
FAMILY_META = {f[0]: dict(structure=f[1], ratio=f[2], note=f[3], tier=f[4]) for f in FAMILIES}
FAMILY_ORDER = [f[0] for f in sorted(FAMILIES, key=lambda f: _TIER_ORDER.get(f[4], 9))] + ["other"]

_EN_ORDER = ("Cs K Rb Ba Na Sr Li Ca La Tb Yb Ce Pm Pr Nd Sm Eu Gd Dy Y Ho Er "
    "Tm Lu Hf Th Mg Zr Sc U Ta Ti Mn Be Nb Al Tl V Zn Cr Cd In Ga Fe Co Cu Re "
    "Si Tc Ni Ag Sn Hg Ge Bi B Sb Te Mo As P H Ir Os Pd Ru Pt Rh Pb W Au C Se "
    "S I Br N Cl O F Ac Am Ar At Bh Bk Cf Cm Cn Db Ds Es Fl Fm Fr He Hs Kr Lr "
    "Lv Mc Md Mt Ne Nh No Np Og Pa Po Pu Ra Rf Rg Rn Sg Ts Xe").split()
_EN_RANK = {e: i for i, e in enumerate(_EN_ORDER)}

# ============================== HELPERS =====================================

def reduced_key(seq):
    c = Counter(str(seq).split())
    if not c:
        return ()
    g = reduce(gcd, c.values())
    return tuple(sorted((e, n // g) for e, n in c.items()))

def elements_of(key):
    return {e for e, _ in key}

def canonical_formula(key):
    items = sorted(key, key=lambda kv: _EN_RANK.get(kv[0], 10 ** 9))
    return "".join(f"{e}{n if n > 1 else ''}" for e, n in items)

def chem_class(key):
    els = sorted((e for e, _ in key), key=lambda e: _EN_RANK.get(e, 10 ** 9))
    return "-".join(els)

def tm_re_ratio(key):
    re_n = sum(n for e, n in key if e in RARE_EARTHS)
    tm_n = sum(n for e, n in key if e in TM_SET)
    return (tm_n / re_n) if re_n else None

def assign_family(key, tol=FAMILY_RATIO_TOL):
    ratio = tm_re_ratio(key)
    if ratio is None:
        return "other", None
    best, best_rel = "other", tol
    for label, meta in FAMILY_META.items():
        rel = abs(ratio - meta["ratio"]) / meta["ratio"]
        if rel <= best_rel:
            best, best_rel = label, rel
    return best, round(ratio, 3)

def cu_at_pct(key):
    tot = sum(n for _, n in key)
    cu = sum(n for e, n in key if e == "Cu")
    return 100.0 * cu / tot if tot else 0.0

def cu_band(pct):
    for hi, label in CU_BANDS:
        if pct <= hi:
            return label
    return CU_BANDS[-1][1]

def max_frac(key):
    tot = sum(n for _, n in key)
    return max(n for _, n in key) / tot if tot else 0.0

def tm_fracs(key):
    tm = sum(n for e, n in key if e in TM_SET)
    if not tm:
        return "", ""
    fe = sum(n for e, n in key if e == "Fe")
    cu = sum(n for e, n in key if e == "Cu")
    return round(fe / tm, 3), round(cu / tm, 3)

def load_reference_keys(path):
    keys = set()
    with open(path, newline="") as fh:
        r = csv.DictReader(fh)
        col = "en_sequence" if "en_sequence" in (r.fieldnames or []) else None
        if not col:
            raise SystemExit(f"{path}: no 'en_sequence' column")
        for row in r:
            k = reduced_key(row[col])
            if k:
                keys.add(k)
    return keys

# ============================== CORE ========================================

def collect(pool_paths):
    agg = {}
    for p in pool_paths:
        with open(p, newline="") as fh:
            r = csv.DictReader(fh)
            if "en_sequence" not in (r.fieldnames or []):
                raise SystemExit(f"{p}: no 'en_sequence' column")
            for row in r:
                k = reduced_key(row["en_sequence"])
                if not k:
                    continue
                d = agg.setdefault(k, {"count": 0, "pools": set()})
                d["count"] += 1
                d["pools"].add(p.split("/")[-1])
    return agg

def build_rows(agg, known_keys, magnet_keys, tol=FAMILY_RATIO_TOL, dilute=0.85):
    rows, n_dilute_dropped = [], 0
    for key, d in agg.items():
        els = elements_of(key)
        if not (els <= ALLOWED_ELEMENTS):
            continue
        if REQUIRE_ELEMENT and REQUIRE_ELEMENT not in els:
            continue
        fam, ratio = assign_family(key, tol)
        # dilute filter: off-family AND one element >= threshold -> junk tail.
        # In-family rows are exempt (binary 1:12 is 92.3% TM, 1:13 92.9%).
        if dilute and fam == "other" and max_frac(key) >= dilute:
            n_dilute_dropped += 1
            continue
        pct = cu_at_pct(key)
        fe_tm, cu_tm = tm_fracs(key)
        novel = (key not in known_keys) if known_keys is not None else None
        rows.append({
            "formula": canonical_formula(key),
            "class": chem_class(key),
            "n_elements": len(key),
            "n_atoms": sum(n for _, n in key),
            "tm_re_ratio": ratio if ratio is not None else "",
            "family": fam,
            "structure_type": FAMILY_META.get(fam, {}).get("structure", ""),
            "has_3d": ("yes" if els & D3_SET else "no"),
            "fe_frac_tm": fe_tm,
            "cu_frac_tm": cu_tm,
            "cu_at_pct": round(pct, 1),
            "cu_band": cu_band(pct),
            "novel": ("" if novel is None else ("yes" if novel else "no")),
            "known_magnet": ("yes" if (magnet_keys and key in magnet_keys) else
                             ("no" if magnet_keys else "")),
            "model_count": d["count"],          # transparency only — NOT a rank
            "n_pools": len(d["pools"]),
        })
    return rows, n_dilute_dropped

# ============================== OUTPUT ======================================

CSV_COLS = ["formula", "class", "n_elements", "n_atoms", "tm_re_ratio", "family",
            "structure_type", "has_3d", "fe_frac_tm", "cu_frac_tm", "cu_at_pct",
            "cu_band", "novel", "known_magnet", "model_count", "n_pools"]

def write_csv(rows, path):
    order = {f: i for i, f in enumerate(FAMILY_ORDER)}
    rows_sorted = sorted(rows, key=lambda r: (order.get(r["family"], 99),
                                              0 if r["novel"] == "yes" else 1,
                                              r["formula"]))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows_sorted)

def write_md(rows, path, pool_paths, novelty_on, max_per_family, tol=FAMILY_RATIO_TOL):
    novel = [r for r in rows if r["novel"] == "yes"] if novelty_on else rows
    listed = [r for r in novel if r["has_3d"] == "yes"]
    no3d = [r for r in novel if r["has_3d"] == "no"]
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    L = []
    L.append("# Candidate directions map — grouped by structure family\n")
    L.append(f"Generated {ts} by directions_map_v2.py from: "
             f"{', '.join(p.split('/')[-1] for p in pool_paths)}")
    L.append(f"In-system unique compositions: {len(rows)}"
             + (f"  |  novel (not in the reference database set): {len(novel)}" if novelty_on else "")
             + (f"  |  of the novel, with Co or Fe: {len(listed)}" if novelty_on else "")
             + "\n")
    L.append("**How to read this.** Compositions are grouped by the RE–TM "
             "structure family their (TM+Cu):Ce ratio matches — a crystallographic "
             "plausibility heuristic, not a ranking. Within each family they are "
             "listed novel-first, then alphabetically. `model_count` is how often "
             "the generator proposed the composition: a model prior for transparency, "
             "**not** a physical estimate, and never a sort key. Stability and "
             "magnetic strength are confirmed later (structure generation + "
             "DFT/experiment); this map only points to where to look.\n")

    by_fam = {f: [] for f in FAMILY_ORDER}
    for r in listed:
        by_fam[r["family"]].append(r)
    L.append("## Summary by family\n")
    L.append("_Counts cover " + ("novel " if novelty_on else "") +
             "compositions containing Co or Fe. The " + str(len(no3d)) +
             " without either (Ce–Cu binaries) cannot host 3d ferromagnetism "
             "and appear only in the CSV (`has_3d = no`)._\n")
    L.append("| family | structure type | typical character | candidates |")
    L.append("|---|---|---|---|")
    for f in FAMILY_ORDER:
        meta = FAMILY_META.get(f, {"structure": "—", "note": "off-prototype ratio"})
        L.append(f"| {f} | {meta.get('structure','—')} | {meta.get('note','')} | {len(by_fam[f])} |")
    L.append("")

    for f in FAMILY_ORDER:
        if f == "other":
            continue
        group = by_fam[f]
        if not group:
            continue
        meta = FAMILY_META.get(f, {})
        L.append(f"## {f} — {meta['structure']} ({meta['note']})")
        group.sort(key=lambda r: r["formula"])
        shown = group if not max_per_family else group[:max_per_family]
        L.append("| composition | class | atoms | Fe/TM | Cu/TM | Cu band | model_count | pools |")
        L.append("|---|---|--:|--:|--:|---|--:|--:|")
        for r in shown:
            L.append(f"| {r['formula']} | {r['class']} | {r['n_atoms']} | "
                     f"{r['fe_frac_tm']} | {r['cu_frac_tm']} | {r['cu_band']} | "
                     f"{r['model_count']} | {r['n_pools']} |")
        if max_per_family and len(group) > max_per_family:
            L.append(f"\n_(+{len(group)-max_per_family} more in the CSV)_")
        L.append("")

    n_other = len(by_fam.get("other", []))
    if n_other:
        L.append("## other — off-prototype ratio\n")
        L.append(f"{n_other} compositions do not sit on a listed structure-family ratio "
                 f"(within {int(tol*100)}% tolerance). They are retained in the CSV "
                 f"(`family = other`) but not listed here, since they carry no "
                 f"structure-family direction.\n")

    if novelty_on:
        known = [r for r in rows if r["novel"] == "no"]
        if known:
            ex = ", ".join(sorted({r["formula"] for r in known if r["family"] != "other"})[:12])
            L.append("## Known-phase anchors (reproduced from the databases, not novel)\n")
            L.append(f"The generator also reproduced {len(known)} in-system compositions "
                     f"already in the reference set — a sanity check that it is on-target"
                     + (f". On-prototype examples: {ex}." if ex else ".") + "\n")

    L.append("---")
    L.append("_Candidate compositions, not magnets: family membership is a prior "
             "for where a stable magnetic phase is plausible, to be confirmed at the "
             "structure + DFT/experiment stage. Cu-rich rows carry an immiscibility "
             "(solubility) caveat._")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")

# ============================== MAIN ========================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generated", nargs="+", required=True)
    ap.add_argument("--comp_broad", default="")
    ap.add_argument("--magnet_nnk", default="")
    ap.add_argument("--known", nargs="+", default=[])
    ap.add_argument("--out_prefix", default="directions_map_v2")
    ap.add_argument("--include_known", action="store_true")
    ap.add_argument("--max_per_family", type=int, default=0)
    ap.add_argument("--tol", type=float, default=FAMILY_RATIO_TOL)
    ap.add_argument("--dilute", type=float, default=0.85,
                    help="drop off-family compositions whose largest element holds >= "
                         "this fraction of the atoms (0 disables; default 0.85). "
                         "In-family compositions are never dropped by this rule.")
    args = ap.parse_args()

    comp_broad_keys = load_reference_keys(args.comp_broad) if args.comp_broad else set()
    magnet_keys = load_reference_keys(args.magnet_nnk) if args.magnet_nnk else set()
    extra_keys = set()
    for p in args.known:
        extra_keys |= load_reference_keys(p)
    any_ref = bool(args.comp_broad or args.magnet_nnk or args.known)
    known_keys = (comp_broad_keys | magnet_keys | extra_keys) if any_ref else None
    if known_keys is not None:
        print(f"[info] novelty reference = {len(known_keys)} unique known compositions "
              f"(comp_broad {len(comp_broad_keys)} u magnet_nnk {len(magnet_keys)} u "
              f"extra {len(extra_keys)})", file=sys.stderr)
    else:
        print("[warn] no reference given: novelty not computed; .md shows all.",
              file=sys.stderr)

    agg = collect(args.generated)
    rows, n_dropped = build_rows(agg, known_keys, magnet_keys, args.tol, args.dilute)
    if not rows:
        raise SystemExit("no in-system compositions found.")
    print(f"[info] dilute filter (off-family, >= {args.dilute:.2f} one element): "
          f"dropped {n_dropped} unique compositions", file=sys.stderr)

    write_csv(rows, args.out_prefix + ".csv")
    novelty_on = known_keys is not None and not args.include_known
    write_md(rows, args.out_prefix + ".md", args.generated, novelty_on,
             args.max_per_family, args.tol)

    n_novel = sum(1 for r in rows if r["novel"] == "yes")
    n_novel_3d = sum(1 for r in rows if r["novel"] == "yes" and r["has_3d"] == "yes")
    print(f"in-system unique: {len(rows)}"
          + (f"  | novel: {n_novel}  | novel with Co/Fe: {n_novel_3d}"
             if known_keys is not None else ""))
    by_fam = Counter(r["family"] for r in rows
                     if r["has_3d"] == "yes" and (r["novel"] == "yes" or known_keys is None))
    print("by family (novel, with Co/Fe):" if known_keys is not None else "by family (all, with Co/Fe):")
    for f in FAMILY_ORDER:
        if by_fam.get(f):
            print(f"  {f:8s} {by_fam[f]}")
    ec = Counter(r["n_elements"] for r in rows if r["novel"] == "yes") if known_keys is not None else Counter()
    if ec:
        print("novel by element count: " + ", ".join(f"{k}: {ec[k]}" for k in sorted(ec)))
    print(f"wrote {args.out_prefix}.csv and {args.out_prefix}.md")


if __name__ == "__main__":
    main()
