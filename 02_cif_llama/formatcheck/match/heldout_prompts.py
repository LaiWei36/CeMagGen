"""
Reproduce the CIF-LLaMA train/valid/test split (convert_new.py, seed 42, 0.8/0.1/0.1),
rebuild the test.txt lines and the prompts of inference_merged_model_batch.py for lines 1-35,000,
and characterize them. Read-only on project files; outputs only in this scratch folder.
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
from collections import Counter

import pandas as pd

SCRIPTS = "<path to the project tree>/CIF_LLaMA/scripts"
PKL = os.path.join(SCRIPTS, "cifs_v1_prep.pkl.gz")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

from pymatgen.core import Composition  # noqa: E402
from make_prompt_file import get_prompt  # noqa: E402  (the project's own prompt builder)

# extract_composition / extract_space_group copied verbatim from inference_merged_model_batch.py
# (importing that module would import torch/transformers via inference_merged_model).
SG_KEY = "_symmetry_space_group_name_H-M"


def extract_composition(line: str) -> str:
    s = line.lstrip()
    if s.startswith("data_"):
        start = len("data_")
        end = s.find("\\n", start)
        if end != -1:
            return s[start:end].strip()
    pos = s.find("data_")
    if pos != -1:
        start = pos + len("data_")
        end = s.find("\\n", start)
        if end != -1:
            return s[start:end].strip()
    raise ValueError("Cannot parse composition from line (no data_<comp>\\\\n).")


def extract_space_group(line: str):
    pos = line.find(SG_KEY)
    if pos == -1:
        return None
    after = line[pos + len(SG_KEY):].lstrip()
    end = after.find("\\n")
    sg = (after[:end] if end != -1 else after).strip().strip("'").strip('"')
    return sg or None


def convert_line(cif: str) -> str:
    """Exactly what convert_new.save_txt writes for one item (without the trailing newline)."""
    item = cif.encode("unicode_escape").decode()
    line = item
    idx = line.find("data_")
    if idx != -1:
        line = line[idx:]
    return line + "<|end_of_cif|>"


TOK = re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d+)?)?")


def parse_counts(s: str):
    """'Sn4Ge4Ru16' -> {'Sn':4,'Ge':4,'Ru':16}; returns None on anything unexpected."""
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


SGNUM_KEY = "_symmetry_Int_Tables_number"


def raw_sgnum(text: str, nl: str):
    pos = text.find(SGNUM_KEY)
    if pos == -1:
        return None
    after = text[pos + len(SGNUM_KEY):].lstrip()
    end = after.find(nl)
    tok = (after[:end] if end != -1 else after).strip()
    try:
        return int(tok)
    except ValueError:
        return None


def crystal_system(n):
    if n is None:
        return "unknown"
    if 1 <= n <= 2:
        return "triclinic"
    if n <= 15:
        return "monoclinic"
    if n <= 74:
        return "orthorhombic"
    if n <= 142:
        return "tetragonal"
    if n <= 167:
        return "trigonal"
    if n <= 194:
        return "hexagonal"
    if n <= 230:
        return "cubic"
    return "unknown"


# Nonmetals, metalloids and noble gases (definition used for "intermetallic").
NONMETALLIC = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar",
               "Ge", "As", "Se", "Br", "Kr", "Sb", "Te", "I", "Xe", "Po", "At", "Rn"}
SYS4 = {"Ce", "Co", "Fe", "Cu"}

BINS = [(1, 3), (4, 20), (21, 40), (41, 60), (61, 80), (81, 100), (101, 112), (113, 10**9)]
BIN_LABELS = ["1-3", "4-20", "21-40", "41-60", "61-80", "81-100", "101-112", ">112"]


def atom_bin(n):
    for (lo, hi), lab in zip(BINS, BIN_LABELS):
        if lo <= n <= hi:
            return lab
    return "non-integer/<1"


def source_of(id_):
    s = str(id_)
    return s.split("_", 1)[0] if "_" in s else s[:6]


def main():
    t0 = time.time()
    with gzip.open(PKL, "rb") as f:
        data = pickle.load(f)
    N = len(data)
    print(f"loaded {N} entries in {time.time()-t0:.0f}s; type of item: {type(data[0])}, len {len(data[0])}")
    print("first raw id (before shuffle):", repr(data[0][0]))

    random.seed(42)
    random.shuffle(data)
    n_train = int(N * 0.8)
    n_valid = int(N * 0.1)
    train = data[:n_train]
    valid = data[n_train:n_train + n_valid]
    test = data[n_train + n_valid:]
    print("split sizes:", len(train), len(valid), len(test))

    # ---------------- test lines, prompts, features ----------------
    rows = []
    test_bytes = 0
    first35_bytes = 0
    n_rewritten = 0
    rewritten_examples = []
    for i, (id_, cif) in enumerate(test):
        line_no = i + 1
        line = convert_line(cif)
        nbytes = len((line + "\n").encode("utf-8"))
        test_bytes += nbytes
        if line_no <= 35000:
            first35_bytes += nbytes
        s = line.strip()
        comp = extract_composition(s)
        sg = extract_space_group(s)
        sgnum = raw_sgnum(s, "\\n")
        comp_obj = Composition(comp)
        prompt = get_prompt(comp=comp_obj, sg=None)
        prompt_comp = prompt[len("data_"):-2] if prompt.endswith("\\n") else None
        if prompt_comp != comp:
            n_rewritten += 1
            if len(rewritten_examples) < 20:
                rewritten_examples.append((line_no, comp, prompt_comp))
        c = parse_counts(comp)
        if c is None:
            c = {str(el): float(v) for el, v in comp_obj.get_el_amt_dict().items()}
        cell, red, integral = keys_from_counts(c)
        els = set(c)
        natoms = sum(c.values())
        n_el = len(els)
        rows.append(dict(
            line=line_no,
            id=id_,
            source=source_of(id_),
            data_comp=comp,
            prompt=prompt,
            prompt_rewritten=(prompt_comp != comp),
            n_elements=n_el,
            atoms=natoms,
            atoms_int=integral,
            atom_bin=atom_bin(natoms),
            sg=sg,
            sg_number=sgnum,
            crystal_system=crystal_system(sgnum),
            all_metal=els.isdisjoint(NONMETALLIC),
            intermetallic=(els.isdisjoint(NONMETALLIC) and n_el >= 2),
            has_Ce=("Ce" in els),
            in_CeCoFeCu=(els <= SYS4),
            CeCoFeCu_withCe_and_TM=(els <= SYS4 and "Ce" in els and len(els) >= 2),
            cell_key=json.dumps(cell),
            red_key=json.dumps(red),
            first_comment=cif[:cif.find("data_")].strip().replace("\n", " | ")[:200],
        ))
    df = pd.DataFrame(rows)
    print(f"test built in {time.time()-t0:.0f}s; test.txt bytes = {test_bytes}; lines 1-35000 bytes = {first35_bytes}")
    print("prompts whose composition differs from the data_ string:", n_rewritten, rewritten_examples[:5])

    # ---------------- training keys ----------------
    def build_keys(split):
        cellset, redset, cellsg, redsg = set(), set(), set(), set()
        bad = 0
        for id_, cif in split:
            comp = raw_data_comp(cif)
            c = parse_counts(comp) if comp else None
            if c is None:
                try:
                    c = {str(el): float(v) for el, v in Composition(comp).get_el_amt_dict().items()}
                except Exception:
                    bad += 1
                    continue
            cell, red, _ = keys_from_counts(c)
            sg = raw_sg(cif)
            cellset.add(cell)
            redset.add(red)
            cellsg.add((cell, sg))
            redsg.add((red, sg))
        return cellset, redset, cellsg, redsg, bad

    tr_cell, tr_red, tr_cellsg, tr_redsg, tr_bad = build_keys(train)
    print(f"train keys built in {time.time()-t0:.0f}s: {len(tr_cell)} cell comps, {len(tr_red)} reduced, bad {tr_bad}")
    va_cell, va_red, va_cellsg, va_redsg, va_bad = build_keys(valid)

    cellk = df["cell_key"].map(lambda s: tuple(tuple(x) for x in json.loads(s)))
    redk = df["red_key"].map(lambda s: tuple(tuple(x) for x in json.loads(s)))
    df["cell_in_train"] = cellk.map(lambda k: k in tr_cell)
    df["red_in_train"] = redk.map(lambda k: k in tr_red)
    df["cellsg_in_train"] = [((k, s) in tr_cellsg) for k, s in zip(cellk, df["sg"])]
    df["redsg_in_train"] = [((k, s) in tr_redsg) for k, s in zip(redk, df["sg"])]
    df["cell_in_train_or_valid"] = cellk.map(lambda k: (k in tr_cell) or (k in va_cell))
    df["red_in_train_or_valid"] = redk.map(lambda k: (k in tr_red) or (k in va_red))

    # train SG distribution for a three-way check
    tr_cs = Counter()
    for id_, cif in train:
        tr_cs[crystal_system(raw_sgnum(cif, "\n"))] += 1

    df.to_csv(os.path.join(OUT, "test_all_228573.csv"), index=False)
    df[df["line"] <= 35000].to_csv(os.path.join(OUT, "test_lines_1_35000.csv"), index=False)

    summary = dict(
        N=N, n_train=len(train), n_valid=len(valid), n_test=len(test),
        test_bytes=test_bytes, first35_bytes=first35_bytes,
        n_prompt_rewritten=n_rewritten, rewritten_examples=rewritten_examples,
        train_cell=len(tr_cell), train_red=len(tr_red), train_bad=tr_bad,
        train_crystal_systems=dict(tr_cs),
        first_three=[dict(line=r.line, id=r.id, data_comp=r.data_comp, prompt=r.prompt, prompt_repr=repr(r.prompt),
                          sg=r.sg, sg_number=r.sg_number, first_comment=r.first_comment,
                          line_head=convert_line(test[r.line - 1][1])[:300])
                     for r in df.head(3).itertuples()],
    )
    with open(os.path.join(OUT, "summary_raw.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
