"""check_seen_ternaries_2026-11-16.py -- what the two generative models had seen of the ternaries and quaternaries of
Ce with Co, Fe and Cu, and of the 2:17 ratio in particular. It bears on whether Ce2Co15Cu2 lies
inside a solid solution that experiment has made (two open papers name Ce2Co16Cu as the made composition).

Part 1, the composition model: every composition of the broad corpus and of the magnetic corpus (column en_sequence)
whose elements are Ce with two or three of Co, Fe and Cu, with its ratio of Ce to the other atoms.
Part 2, CIF-LLaMA: every CIF of the training, validation and test splits with the same element sets, with its cell
composition, space group and id. The split is rebuilt exactly as
selected_vs_trainsplit_2026-11-05/check_selected_vs_trainsplit_2026-11-05.py rebuilds it (random.seed(42), shuffle,
0.8/0.1/0.1 of cifs_v1_prep.pkl.gz), with the same functions. The binaries at the 2:17 ratio are listed as a control
(that check found two training CIFs each for Ce2Co17 and Ce2Fe17).

Read-only on the project; prints to stdout.
Usage: python -I -B check_seen_ternaries_2026-11-16.py <project root> > check_seen_ternaries_2026-11-16.log
"""
import csv
import gzip
import io
import math
import os.path as osp
import pickle
import random
import re
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction

sys.stdout.reconfigure(encoding="utf-8")
ROOT = sys.argv[1]
BROAD = osp.join(ROOT, "<top-level folder>", "v1_dataset_pipeline", "data", "out_v11", "comp_broad.csv")
MAGNET = osp.join(ROOT, "<top-level folder>", "v1_dataset_pipeline", "data", "out_v11", "magnet_nnk.csv")
PKL = osp.join(ROOT, "CIF_LLaMA", "scripts", "cifs_v1_prep.pkl.gz")
SG_KEY = "_symmetry_space_group_name_H-M"
TOK = re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d+)?)?")
SYSTEM = {"Ce", "Co", "Fe", "Cu"}
R217 = Fraction(2, 17)


def parse_counts(s):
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


def reduce_counts(c):
    if not all(abs(v - round(v)) < 1e-8 for v in c.values()):
        return None
    ci = {k: int(round(v)) for k, v in c.items()}
    g = 0
    for v in ci.values():
        g = math.gcd(g, v)
    return tuple(sorted((k, v // g) for k, v in ci.items()))


def raw_data_comp(cif):
    i = cif.find("data_")
    if i == -1:
        return None
    j = cif.find("\n", i)
    return cif[i + 5:j].strip() if j != -1 else cif[i + 5:].strip()


def raw_sg(cif):
    pos = cif.find(SG_KEY)
    if pos == -1:
        return None
    after = cif[pos + len(SG_KEY):].lstrip()
    end = after.find("\n")
    return (after[:end] if end != -1 else after).strip().strip("'").strip('"') or None


def pretty(red):
    order = {"Ce": 0, "Fe": 1, "Co": 2, "Cu": 3}
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(red, key=lambda t: order.get(t[0], 9)))


def in_system(red, min_el):
    els = {el for el, _ in red}
    return "Ce" in els and els <= SYSTEM and len(els) >= min_el


def ratio(red):
    d = dict(red)
    return Fraction(d["Ce"], sum(v for k, v in d.items() if k != "Ce"))


def tag(red):
    return "  <-- 2:17" if ratio(red) == R217 else ""


print("Part 1. The composition model's two corpora: Ce with two or three of Co, Fe and Cu")
for name, path in (("broad corpus", BROAD), ("magnetic corpus", MAGNET)):
    seen = {}
    n = 0
    with io.open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            n += 1
            red = reduce_counts({k: float(v) for k, v in Counter(row["en_sequence"].split()).items()})
            if red and in_system(red, 3):
                seen.setdefault(red, row["formula"])
    print(f"  {name}: {n} rows, {len(seen)} compositions of the system with three or four elements")
    for red in sorted(seen, key=lambda r: (ratio(r), pretty(r))):
        print(f"    {pretty(red):14s} Ce : others = {ratio(red).numerator}:{ratio(red).denominator}{tag(red)}")

print("\nPart 2. CIF-LLaMA's splits")
t0 = time.time()
with gzip.open(PKL, "rb") as f:
    data = pickle.load(f)
N = len(data)
random.seed(42)
random.shuffle(data)
n_train, n_valid = int(N * 0.8), int(N * 0.1)
splits = (("train", data[:n_train]), ("valid", data[n_train:n_train + n_valid]), ("test", data[n_train + n_valid:]))
print(f"  loaded {N} entries in {time.time() - t0:.0f}s; split sizes {' '.join(str(len(s)) for _, s in splits)} "
      f"(the check of 2026-11-05: 1828575 228571 228573)")
tern = defaultdict(list)
bin217 = defaultdict(list)
bad = 0
for sname, split in splits:
    for id_, cif in split:
        comp = raw_data_comp(cif)
        c = parse_counts(comp) if comp else None
        red = reduce_counts(c) if c else None
        if red is None:
            bad += 1
            continue
        if in_system(red, 3):
            tern[red].append((sname, str(id_), comp, raw_sg(cif)))
        elif in_system(red, 2) and ratio(red) == R217:
            bin217[red].append((sname, str(id_), comp, raw_sg(cif)))
print(f"  keys built in {time.time() - t0:.0f}s; cell compositions not read as integer formulas: {bad}")
print("  control, the binaries at the 2:17 ratio:")
for red in sorted(bin217, key=pretty):
    for s, i, comp, sg in sorted(bin217[red]):
        print(f"    {pretty(red):10s} {s:5s} cell {comp:10s} {str(sg):10s} {i}")
n_cif = sum(len(v) for v in tern.values())
print(f"  ternaries and quaternaries of the system: {len(tern)} compositions, {n_cif} CIFs "
      f"(train {sum(1 for v in tern.values() for h in v if h[0] == 'train')}, "
      f"valid {sum(1 for v in tern.values() for h in v if h[0] == 'valid')}, "
      f"test {sum(1 for v in tern.values() for h in v if h[0] == 'test')})")
for red in sorted(tern, key=lambda r: (ratio(r), pretty(r))):
    for s, i, comp, sg in sorted(tern[red]):
        print(f"    {pretty(red):14s} Ce : others = {ratio(red).numerator}:{ratio(red).denominator:<3d} {s:5s} cell {comp:14s} "
              f"{str(sg):10s} {i}{tag(red)}")
at217 = [r for r in tern if ratio(r) == R217]
print(f"\n  at the 2:17 ratio with three or four elements: {len(at217)} compositions: "
      f"{', '.join(pretty(r) + ' (' + '/'.join(sorted({h[0] for h in tern[r]})) + ')' for r in sorted(at217, key=pretty)) or 'none'}")
print(f"done in {time.time() - t0:.0f}s")
