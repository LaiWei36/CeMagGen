"""
Evaluate a generated pool against the V1 spec §7 metrics:
uniqueness, novelty vs a reference set, targeted holdout recovery,
distributional sanity, and Ce/RE-TM focus counts.

    python evaluate.py --generated gen.csv \
        --reference ../v1_dataset_pipeline/data/v1_frozen_2026-07-21/magnet_nnk.csv \
        --report eval_report.md

Formulas are compared on order-independent, gcd-reduced canonical keys, so
"Ce2Co10", "CeCo5", and "Co5Ce" all match.
"""
import argparse
import csv
import re
from collections import Counter
from math import gcd

HOLDOUTS = ["CeCo5", "Ce2Co17", "CeCo3", "Ce2Co7", "CeCo2", "CeFe2", "Ce2Fe17"]
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
_PAREN = re.compile(r"\(([^()]*)\)(\d*)")


def _expand_parens(s):
    """'Al(FeO2)2' -> 'AlFe2O4'. pymatgen reduced_formula (the pipeline's
    'formula' column) groups polyanions with parentheses; expand them so the
    integer tokenizer below can read every reference row. Innermost-first,
    integer multipliers only; anything unreadable is returned unchanged and
    rejected by parse_formula's position check."""
    while "(" in s:
        m = _PAREN.search(s)
        if not m:
            return s
        inner, mult = m.group(1), int(m.group(2) or 1)
        out, pos = [], 0
        for t in _TOKEN.finditer(inner):
            if t.start() != pos:
                return s
            pos = t.end()
            el, n = t.group(1), t.group(2)
            out.append(f"{el}{(int(n) if n else 1) * mult}")
        if pos != len(inner):
            return s
        s = s[:m.start()] + "".join(out) + s[m.end():]
    return s


def parse_formula(s):
    """'Ce2Co17' -> {'Ce': 2, 'Co': 17}. Integer-count formulas; parenthesized
    groups (pymatgen reduced_formula style, e.g. 'Al(FeO2)2') are expanded."""
    s = _expand_parens(s.strip())
    counts = {}
    pos = 0
    for m in _TOKEN.finditer(s):
        if m.start() != pos:
            return {}
        pos = m.end()
        el, n = m.group(1), m.group(2)
        counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts if pos == len(s) else {}


def canonical_key(counts):
    if not counts:
        return ()
    g = 0
    for v in counts.values():
        g = gcd(g, v)
    g = max(g, 1)
    return tuple(sorted((el, n // g) for el, n in counts.items()))


def load_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_reference_keys(path, formula_col="formula"):
    keys, skipped = set(), 0
    for row in load_rows(path):
        c = parse_formula(row.get(formula_col, "") or "")
        if c:
            keys.add(canonical_key(c))
        else:
            skipped += 1
    if skipped:
        print(f"[evaluate] WARNING: {skipped} reference rows did not parse and "
              f"are EXCLUDED from the novelty baseline (novelty would read high)")
    return keys


def compute_metrics(gen_rows, ref_keys, holdouts=None):
    holdouts = holdouts if holdouts is not None else HOLDOUTS
    keys, formulas = [], []
    for r in gen_rows:
        c = parse_formula(r["formula"])
        if c:
            keys.append(canonical_key(c))
            formulas.append(r)
    uniq = set(keys)
    novel = uniq - ref_keys
    hold_keys = {h: canonical_key(parse_formula(h)) for h in holdouts}
    found = sorted(h for h, k in hold_keys.items() if k in uniq)

    ecount = Counter(len(dict(k)) for k in keys)
    atoms = sorted(int(r["n_atoms"]) for r in formulas)
    subset = {"Ce", "Co", "Fe", "Cu"}
    mag4f = {"Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho",
             "Er", "Tm", "Yb"}
    ce = sum(1 for k in uniq if any(el == "Ce" for el, _ in k))
    focus = sum(1 for k in uniq if {el for el, _ in k} <= subset)
    retm = sum(1 for k in uniq if ({el for el, _ in k} & mag4f)
               and ({el for el, _ in k} & {"Fe", "Co", "Ni"}))
    return {
        "n": len(keys),
        "n_unique": len(uniq),
        "uniqueness": len(uniq) / max(len(keys), 1),
        "n_novel": len(novel),
        "novelty": len(novel) / max(len(uniq), 1),
        "holdout_found": found,
        "holdout_total": len(holdouts),
        "element_count_dist": dict(sorted(ecount.items())),
        "atoms_median": atoms[len(atoms) // 2] if atoms else 0,
        "atoms_p90": atoms[int(0.9 * (len(atoms) - 1))] if atoms else 0,
        "ce_containing": ce,
        "cecofecu_only": focus,
        "re_tm": retm,
    }


def write_report(path, m, gen_path, ref_path):
    L = [f"# Generation evaluation — V1 spec §7\n",
         f"Generated: {gen_path}  |  Reference: {ref_path}\n",
         f"- Samples parsed: {m['n']}",
         f"- Uniqueness: {m['n_unique']}/{m['n']} ({100*m['uniqueness']:.1f}%)",
         f"- Novelty vs reference: {m['n_novel']}/{m['n_unique']} "
         f"({100*m['novelty']:.1f}%)",
         f"- Holdout recovery: {len(m['holdout_found'])}/{m['holdout_total']} "
         f"-> {', '.join(m['holdout_found']) or 'none'}",
         f"- Element-count distribution: {m['element_count_dist']}",
         f"- Atom count: median {m['atoms_median']}, p90 {m['atoms_p90']}",
         f"- Ce-containing (unique): {m['ce_containing']}",
         f"- Within {{Ce,Co,Fe,Cu}} (unique): {m['cecofecu_only']}",
         f"- RE-TM (4f + Fe/Co/Ni, unique): {m['re_tm']}", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generated", required=True)
    ap.add_argument("--reference", required=True,
                    help="training CSV (novelty baseline), e.g. magnet_nnk.csv")
    ap.add_argument("--formula_col", default="formula")
    ap.add_argument("--report", default="eval_report.md")
    args = ap.parse_args()

    gen_rows = load_rows(args.generated)
    ref_keys = load_reference_keys(args.reference, args.formula_col)
    print(f"[evaluate] {len(gen_rows)} generated rows; "
          f"{len(ref_keys)} reference keys")
    m = compute_metrics(gen_rows, ref_keys)
    write_report(args.report, m, args.generated, args.reference)


if __name__ == "__main__":
    main()
