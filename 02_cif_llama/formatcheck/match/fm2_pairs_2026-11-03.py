"""fm2_pairs_2026-11-03.py -- pair each of the 35,000 format-check outputs with its own test CIF.

1. The generated CIFs: the eight record files extracted by fm1 (archive_extracted/), converted
   exactly as `formatcheck_june.py convert` converted them on the cluster before scoring
   (the '//n' and '\\n' newline codes to real newlines, the end-of-CIF token removed). Checked:
   ids of the form test-<line>-<cellcomp>-sample-00, lines 1..35,000 each once, every file starts
   with its prompt, and the ids are exactly those of formatcheck_june_results.csv.
2. The test CIFs: the seed-42 shuffle of CIF_LLaMA/scripts/convert_new.py replayed on the CrystaLLM
   pickle cifs_v1_prep.pkl.gz with the 0.8 / 0.1 / 0.1 slicing of the deployed split (only the 35,000 needed entries
   are kept). test.txt line k is entry idx[n_train + n_valid + k - 1]; its text from 'data_' on is
   what test.txt holds. Checked: the data_ header of test line k equals the cell composition in the
   id of generated file k, for all 35,000; the entry id equals the id column of
   heldout_prompts_check_2026-10-05/heldout35k/test_lines_1_35000.csv.
   The pickle is read with an unpickler that refuses every class, so only plain lists, tuples and
   strings can load.
3. The format of the test CIFs is recorded (operator loop, decimals of the coordinates), since it
   decides how the reference structures must be parsed.

Writes work/pairs_2026-11-03.jsonl.gz (one record per line k). Read-only otherwise.
Run: python -I -B fm2_pairs_2026-11-03.py > fm2_pairs_2026-11-03.log
"""
import csv
import glob
import gzip
import hashlib
import json
import os
import pickle
import random
import re
import sys
import time
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "<path to the project tree>"
PKL = ROOT + "/CIF_LLaMA/scripts/cifs_v1_prep.pkl.gz"
RES = ROOT + "/CIF_LLaMA/structure_generation/formatcheck_june_results.csv"
LINES = (ROOT + "/<top-level folder>/second manuscript draft/verification_records/heldout_prompts_check_2026-10-05"
         "/heldout35k/test_lines_1_35000.csv")
HERE = os.path.dirname(os.path.abspath(__file__))
GEN_GLOB = os.path.join(HERE, "archive_extracted", "formatcheck_june", "generated.rank0*.jsonl")
OUT = os.path.join(HERE, "work", "pairs_2026-11-03.jsonl.gz")
N = 35000
ID_RE = re.compile(r"^test-(\d+)-(.+)-sample-(\d+)$")
END = "<|end_of_cif|>"


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused to load class {module}.{name}")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def header(cif):
    i = cif.find("data_")
    j = cif.find("\n", i)
    return cif[i + 5:j].strip()


# ---------------------------------------------------------------- 1. generated CIFs
t0 = time.time()
files = sorted(glob.glob(GEN_GLOB))
print(f"generated record files {len(files)}")
gen = {}
n_in = n_badid = n_dup = n_noprompt = 0
for f in files:
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_in += 1
            rec = json.loads(line)
            gid = rec.get("id", "")
            m = ID_RE.match(gid)
            if not m:
                n_badid += 1
                continue
            k = int(m.group(1))
            if k in gen:
                n_dup += 1
                continue
            cif = rec.get("cif", "").replace("\r\n", "\n").replace("//n", "\n").replace("\\n", "\n")
            cif = cif.replace(END, "").strip() + "\n"
            if not cif.startswith("data_" + m.group(2)):
                n_noprompt += 1
            gen[k] = (gid, m.group(2), cif)
print(f"records read {n_in:,}; kept {len(gen):,}; unreadable ids {n_badid}; duplicate lines {n_dup}; "
      f"files not starting with their prompt {n_noprompt}")
assert sorted(gen) == list(range(1, N + 1)), "generated lines are not exactly 1..35000"
assert n_badid == 0 and n_dup == 0

with open(RES, newline="", encoding="utf-8") as fh:
    res_ids = {r["material_id"]: int(r["truth_line"]) for r in csv.DictReader(fh)}
assert len(res_ids) == N
assert {g[0] for g in gen.values()} == set(res_ids), "ids differ from formatcheck_june_results.csv"
assert all(res_ids[g[0]] == k for k, g in gen.items())
print("ids and lines agree with formatcheck_june_results.csv for all 35,000")

# ---------------------------------------------------------------- 2. test CIFs
print(f"\npickle {PKL}  bytes {os.path.getsize(PKL):,}  md5 {md5(PKL)}")
t1 = time.time()
with gzip.open(PKL, "rb") as fh:
    data = DataOnlyUnpickler(fh).load()
n = len(data)
print(f"entries {n:,} loaded in {time.time() - t1:.0f} s; item type {type(data[0]).__name__} of "
      f"{len(data[0])} ({type(data[0][0]).__name__}, {type(data[0][1]).__name__})")
idx = list(range(n))
random.seed(42)
random.shuffle(idx)
n_train = int(n * 0.8)
n_valid = int(n * 0.1)
test_start = n_train + n_valid
print(f"split sizes {n_train:,} {n_valid:,} {n - test_start:,}; test line k = entry idx[{test_start:,} + k - 1]")
test = {}
for k in range(1, N + 1):
    eid, cif = data[idx[test_start + k - 1]]
    test[k] = (eid, cif)
del data, idx

ok = sum(1 for k in range(1, N + 1) if header(test[k][1]) == gen[k][1])
print(f"data_ header of test line k equals the cell composition of generated file k: {ok:,} of {N:,}")
assert ok == N
with open(LINES, newline="", encoding="utf-8") as fh:
    line_ids = {int(r["line"]): r["id"] for r in csv.DictReader(fh)}
ok = sum(1 for k in range(1, N + 1) if line_ids.get(k) == test[k][0])
print(f"entry id of test line k equals the id column of test_lines_1_35000.csv: {ok:,} of {N:,}")

# ---------------------------------------------------------------- 3. format of the test CIFs
SYMLOOP = re.compile(r"_symmetry_equiv_pos_as_xyz\s*\n(.*?)(?=\n\s*(?:loop_|_)|\Z)", re.S)
COORD = re.compile(r"^\s*([A-Z][a-z]?\S*)\s+(\S+)\s+(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(\S+)\s*$", re.M)
ops_count = Counter()
dec_count = Counter()
for k in range(1, N + 1):
    cif = test[k][1]
    m = SYMLOOP.search(cif)
    if not m:
        ops_count["no operator loop"] += 1
    else:
        rows = [r for r in m.group(1).splitlines() if r.strip()]
        ops_count["identity only" if len(rows) == 1 and re.sub(r"[\s']", "", rows[0]).endswith("x,y,z")
                  else f"{len(rows)} operators"] += 1
    decs = {len(x.split(".")[1]) for row in COORD.findall(cif) for x in row[3:6]}
    dec_count["max decimals " + (str(max(decs)) if decs else "none")] += 1
print("\ntest CIFs by operator loop:", dict(ops_count))
print("test CIFs by the most decimals of a site coordinate:", dict(dec_count))
print("\nexample, test line 1 (as test.txt holds it, from data_ on):")
print(test[1][1][test[1][1].find("data_"):])

# ---------------------------------------------------------------- write the pairs
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with gzip.open(OUT, "wt", encoding="utf-8") as fo:
    for k in range(1, N + 1):
        gid, cellcomp, gcif = gen[k]
        eid, tcif = test[k]
        fo.write(json.dumps({"line": k, "material_id": gid, "cellcomp": cellcomp, "gen_cif": gcif,
                             "test_id": eid, "test_cif": tcif[tcif.find("data_"):]}) + "\n")
print(f"wrote {OUT}  bytes {os.path.getsize(OUT):,}  md5 {md5(OUT)}  in {time.time() - t0:.0f} s")
