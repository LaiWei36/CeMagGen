#!/usr/bin/env python3
"""
Phase 3 pre-flight check — validate the v1.1 corpora against the frozen
tokenizer + canonical EN-order BEFORE training. Torch-free (csv + tokenizer),
so it runs in seconds on a login node.

    python phase3_precheck.py --data ../v1_dataset_pipeline/data/v1.1_frozen_2026-07-22

Checks (must ALL PASS before training):
  1. tokenizer vocab is the fixed 122 (118 elements + 4 specials)
  2. every en_sequence token is an in-vocab element (no <unk>)
  3. generate.py's _EN_ORDER reproduces en_sequence verbatim (canonical order)
  4. max sequence length + BOS/EOS <= model max_seq (48)
  5. all 7 holdouts absent from BOTH corpora (leakage guard)
  6. no unary rows (compounds-only floor holds)

Mirrors the pipeline selftest: prints "ALL PASS" / "FAILURES PRESENT" and
exits non-zero on failure so it can gate an sbatch chain.
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter
from math import gcd

from tokenizer import CompositionTokenizer

# Literal mirror of generate.py._EN_ORDER (V1 frozen order; independently
# verified to reproduce v1.1 en_sequence with 0 mismatches). Kept here as a
# literal so this pre-flight is torch-free; check #3 fails loudly if the
# pipeline's canonical order ever diverges from this table.
_EN_ORDER = (
    "Cs K Rb Ba Na Sr Li Ca La Tb Yb Ce Pm Pr Nd Sm Eu Gd Dy Y Ho Er Tm Lu "
    "Hf Th Mg Zr Sc U Ta Ti Mn Be Nb Al Tl V Zn Cr Cd In Ga Fe Co Cu Re Si "
    "Tc Ni Ag Sn Hg Ge Bi B Sb Te Mo As P H Ir Os Pd Ru Pt Rh Pb W Au C Se "
    "S I Br N Cl O F "
    "Ac Am Ar At Bh Bk Cf Cm Cn Db Ds Es Fl Fm Fr He Hs Kr Lr Lv Mc Md Mt "
    "Ne Nh No Np Og Pa Po Pu Ra Rf Rg Rn Sg Ts Xe"
).split()
_EN_RANK = {el: i for i, el in enumerate(_EN_ORDER)}
HOLDOUTS = ["CeCo5", "Ce2Co17", "CeCo3", "Ce2Co7", "CeCo2", "CeFe2", "Ce2Fe17"]
MAX_SEQ = 48  # model.ModelConfig.max_seq


def reduced_key(counts):
    g = 0
    for v in counts.values():
        g = gcd(g, v)
    g = max(g, 1)
    return tuple(sorted((el, n // g) for el, n in counts.items()))


def parse_simple(formula):
    counts = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if el:
            counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts


def reserialize(seq):
    """Rebuild the canonical en_sequence from its multiset via _EN_RANK."""
    c = Counter(seq.split())
    return " ".join(el for el in sorted(c, key=lambda e: _EN_RANK.get(e, 10**9))
                    for _ in range(c[el]))


def scan(path, tok):
    rows = 0
    unk = set()
    mism = 0
    maxlen = 0
    unary = 0
    keys = set()
    with open(path, newline="") as fh:
        r = csv.DictReader(fh)
        if "en_sequence" not in (r.fieldnames or []):
            raise SystemExit(f"no en_sequence column in {path}")
        for row in r:
            rows += 1
            seq = (row["en_sequence"] or "").strip()
            toks = seq.split()
            maxlen = max(maxlen, len(toks))
            for t in toks:
                if t not in tok.stoi or tok.stoi[t] < tok.first_element_id:
                    unk.add(t)
            if reserialize(seq) != seq:
                mism += 1
            c = Counter(toks)
            if len(c) < 2:
                unary += 1
            keys.add(reduced_key(c))
    return dict(rows=rows, unk=unk, mism=mism, maxlen=maxlen,
                unary=unary, keys=keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True,
                    help="dir containing comp_broad.csv and magnet_nnk.csv")
    args = ap.parse_args()

    tok = CompositionTokenizer()
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
              + (f" — {detail}" if detail else ""))
        ok = ok and bool(cond)

    print(f"tokenizer vocab_size = {tok.vocab_size}")
    check("vocab size 122 (fixed periodic table + specials)",
          tok.vocab_size == 122)

    hold_keys = {h: reduced_key(parse_simple(h)) for h in HOLDOUTS}
    for fn in ["comp_broad.csv", "magnet_nnk.csv"]:
        p = os.path.join(args.data, fn)
        if not os.path.isfile(p):
            check(f"{fn} exists", False, p)
            continue
        r = scan(p, tok)
        print(f"\n{fn}: rows={r['rows']}  max_atoms={r['maxlen']}")
        check(f"{fn}: no unknown tokens", not r["unk"],
              f"unknown={sorted(r['unk'])}")
        check(f"{fn}: EN-order reproduction (0 mismatch)", r["mism"] == 0,
              f"mismatches={r['mism']}")
        check(f"{fn}: max_atoms+2 <= {MAX_SEQ}", r["maxlen"] + 2 <= MAX_SEQ,
              f"max_atoms={r['maxlen']}")
        found = [h for h, k in hold_keys.items() if k in r["keys"]]
        check(f"{fn}: 7 holdouts absent", not found, f"present={found}")
        check(f"{fn}: compounds-only (0 unary)", r["unary"] == 0,
              f"unary_rows={r['unary']}")

    print("\nPRECHECK:", "ALL PASS" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
