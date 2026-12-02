"""check_selected_vs_trainsplit_2026-11-05.py -- are the 2,772 selected compositions absent from CIF-LLaMA's training split?
The check bears on the implication of Results 3.2's last paragraph (the structure match of the
format check: 80.9% of the valid CIFs whose reduced composition has no CIF in the training split have their own test
structure). Results 3.3 says the selected compositions are prompted as "an unseen composition", so this check counts how
many of the 2,772 reduced compositions occur in the training split (and in the validation and test splits), and lists them.

The split is rebuilt exactly as heldout_prompts_check_2026-10-05/heldout35k/heldout_prompts.py rebuilds it (convert_new.py:
random.seed(42), shuffle, 0.8/0.1/0.1 of cifs_v1_prep.pkl.gz), and the reduced key is built by the same functions, copied
verbatim (parse_counts, keys_from_counts, raw_data_comp, raw_sg). The seven held-out phases are checked the same way as a
control (Sect. 4 says CIF-LLaMA had eight of their ten structures among its training CIFs). Read-only on project files;
writes selected_vs_trainsplit_2026-11-05.csv beside this script (pandas only; never open it in Excel).

Run: python -I -B check_selected_vs_trainsplit_2026-11-05.py > check_selected_vs_trainsplit_2026-11-05.log
"""
import gzip
import json
import math
import os
import pickle
import random
import re
import sys
import time
from collections import defaultdict

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "<path to the project tree>"
PKL = ROOT + "/CIF_LLaMA/scripts/cifs_v1_prep.pkl.gz"
MANIFEST = ROOT + "/CIF_LLaMA/structure_generation/batch2_manifest.csv"
HERE = os.path.dirname(os.path.abspath(__file__))
SG_KEY = "_symmetry_space_group_name_H-M"
HELDOUT = ["CeCo5", "Ce2Co17", "CeCo3", "Ce2Co7", "CeCo2", "CeFe2", "Ce2Fe17"]
TOK = re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d+)?)?")


def parse_counts(s: str):
    pos = 0
    out = {}
    for m in TOK.finditer(s):
        if m.start() != pos:
            return None
        el, n = m.group(1), m.group(2)
        v = float(n) if n else 1.0
        out[el] = out.get(el, 0.0) + v
        pos = m.end()
    if pos != len(s) or not out:
        return None
    return out


def keys_from_counts(c):
    if all(abs(v - round(v)) < 1e-8 for v in c.values()):
        ci = {k: int(round(v)) for k, v in c.items()}
        g = 0
        for v in ci.values():
            g = math.gcd(g, v)
        cell = tuple(sorted(ci.items()))
        red = tuple(sorted((k, v // g) for k, v in ci.items()))
        return cell, red, True
    cell = tuple(sorted((k, round(v, 6)) for k, v in c.items()))
    return cell, cell, False


def raw_data_comp(cif: str):
    i = cif.find("data_")
    if i == -1:
        return None
    j = cif.find("\n", i)
    return cif[i + 5:j].strip() if j != -1 else cif[i + 5:].strip()


def raw_sg(cif: str):
    pos = cif.find(SG_KEY)
    if pos == -1:
        return None
    after = cif[pos + len(SG_KEY):].lstrip()
    end = after.find("\n")
    return (after[:end] if end != -1 else after).strip().strip("'").strip('"') or None


def red_of(formula):
    c = parse_counts(formula)
    if c is None:
        from pymatgen.core import Composition
        c = {str(el): float(v) for el, v in Composition(formula).get_el_amt_dict().items()}
    return keys_from_counts(c)[1]


def build(split):
    """reduced key -> list of (id, cell composition string, space group) of the split's CIFs"""
    out = defaultdict(list)
    bad = 0
    for id_, cif in split:
        comp = raw_data_comp(cif)
        c = parse_counts(comp) if comp else None
        if c is None:
            try:
                from pymatgen.core import Composition
                c = {str(el): float(v) for el, v in Composition(comp).get_el_amt_dict().items()}
            except Exception:
                bad += 1
                continue
        cell, red, _ = keys_from_counts(c)
        out[red].append((str(id_), comp, raw_sg(cif)))
    return out, bad


t0 = time.time()
with gzip.open(PKL, "rb") as f:
    data = pickle.load(f)
N = len(data)
random.seed(42)
random.shuffle(data)
n_train, n_valid = int(N * 0.8), int(N * 0.1)
train, valid, test = data[:n_train], data[n_train:n_train + n_valid], data[n_train + n_valid:]
print(f"loaded {N} entries in {time.time() - t0:.0f}s; split sizes {len(train)} {len(valid)} {len(test)} "
      f"(heldout_prompts.py: 1828575 228571 228573)")
tr, tr_bad = build(train)
va, va_bad = build(valid)
te, te_bad = build(test)
print(f"keys built in {time.time() - t0:.0f}s: train {len(tr)} reduced (heldout_prompts.py: 682988), bad {tr_bad}; "
      f"valid {len(va)}, bad {va_bad}; test {len(te)}, bad {te_bad}")

man = pd.read_csv(MANIFEST)
assert len(man) == 2772 and man["formula"].is_unique, len(man)
rows = []
for r in man.itertuples():
    k = red_of(r.formula)
    hits = tr.get(k, [])
    rows.append(dict(formula=r.formula, family=r.family, red_key=json.dumps(k), in_train=bool(hits), n_train_cifs=len(hits),
                     train_cell_comps="; ".join(sorted({h[1] for h in hits})), train_sgs="; ".join(sorted({str(h[2]) for h in hits})),
                     train_ids="; ".join(h[0] for h in hits), in_valid=k in va, in_test=k in te))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "selected_vs_trainsplit_2026-11-05.csv"), index=False)
n_tr, n_va, n_te = int(df.in_train.sum()), int(df.in_valid.sum()), int(df.in_test.sum())
n_any = int((df.in_train | df.in_valid | df.in_test).sum())
print(f"\nselected compositions: {len(df)}; reduced composition in the training split: {n_tr}; in the validation split: {n_va}; "
      f"in the test split: {n_te}; in any split: {n_any}; in none: {len(df) - n_any}")
print("by family, in the training split:")
print(df.groupby("family").in_train.agg(["sum", "count"]).to_string())
print("\nthe selected compositions whose reduced composition has a CIF in the training split:")
for r in df[df.in_train].itertuples():
    print(f"  {r.formula:16s} {r.family:8s} train CIFs {r.n_train_cifs:3d}  cells {r.train_cell_comps}  space groups {r.train_sgs}  ids {r.train_ids}")
print("\nthe held-out phases (control; Sect. 4: eight of their ten structures among the training CIFs):")
for f in HELDOUT:
    k = red_of(f)
    hits = tr.get(k, [])
    print(f"  {f:8s} train CIFs {len(hits):3d}  cells {sorted({h[1] for h in hits})}  space groups {sorted({str(h[2]) for h in hits})}"
          f"  valid {k in va}  test {k in te}")
print(f"\ndone in {time.time() - t0:.0f}s")
