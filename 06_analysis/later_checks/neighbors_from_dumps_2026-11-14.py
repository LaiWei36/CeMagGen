"""neighbors_from_dumps_2026-11-14.py -- why the screen gives CeCo2 a moment (2026-11-14).

Reads, and changes nothing:
  - the deployed SD-ChemGNN run's own dumps of its train, validation and test splits (no-R2 family, chain 90211;
    <top-level folder>/B_S/running results/noR2_ensemble/Results/phase0_feat_noR2_seed90211/phase0d_{train,val,test}_meta.csv):
    for every Materials Project structure the label the model was trained on (truth_capped, muB per formula unit)
    and the model's undecorated prediction on that structure (pred_undec), with the ordering classifier's
    probabilities;
  - Train_ChemGNN_magnetic/ordering_sidetable.csv for the formula and the MP's ordering of every entry;
  - CIF_LLaMA/scripts/dataset_mp/mp_dataset.jsonl for the space group, the cell and the energy above hull of the
    selected entries.

Prints: (1) the MP's CeCo2 entry in the dumps, (2) the fit of the training split and where CeCo2's error stands
in it, (3) every binary XCo2 of the corpus with its label and its prediction, (4) the Ce-Co and Ce-Fe binaries,
(5) every binary CeM2.

Run with the local ChemGNN env (pandas, pymatgen):
  python -I -B neighbors_from_dumps_2026-11-14.py <project root> > neighbors_from_dumps_2026-11-14.log
"""
import json
import os.path as osp
import re
import sys

import numpy as np
import pandas as pd
from pymatgen.core import Composition

sys.stdout.reconfigure(encoding="utf-8")
ROOT = sys.argv[1]
HERE = osp.dirname(osp.abspath(__file__))
DUMP = osp.join(ROOT, "<top-level folder>", "B_S", "running results", "noR2_ensemble", "Results", "phase0_feat_noR2_seed90211")
SIDE = osp.join(ROOT, "Train_ChemGNN_magnetic", "ordering_sidetable.csv")
CORPUS = osp.join(ROOT, "CIF_LLaMA", "scripts", "dataset_mp", "mp_dataset.jsonl")
LANTH = ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]

parts = []
for split in ("train", "val", "test"):
    d = pd.read_csv(osp.join(DUMP, f"phase0d_{split}_meta.csv"))
    d["split"] = split
    parts.append(d)
dump = pd.concat(parts, ignore_index=True)
side = pd.read_csv(SIDE, usecols=["material_id", "formula", "ordering", "is_magnetic", "mp_total_fu"])
df = dump.merge(side, on="material_id", how="left", validate="one_to_one")
print(f"dumps: {len(dump):,} structures (train {sum(dump.split == 'train'):,}, val {sum(dump.split == 'val'):,}, "
      f"test {sum(dump.split == 'test'):,}); formula found for {int(df.formula.notna().sum()):,}")
df["err"] = df.pred_undec - df.truth_capped
df["abs_err"] = df.err.abs()

print("\n=== 1. the MP's CeCo2 entry (mp-1112) in the deployed run's dumps ===")
r = df[df.material_id == "mp-1112"].iloc[0]
print(r.to_string())

print("\n=== 2. the fit of each split, muB per formula unit ===")
for split in ("train", "val", "test"):
    s = df[df.split == split]
    print(f"  {split:5s}: n {len(s):7,}  MAE {s.abs_err.mean():.4f}  median |err| {s.abs_err.median():.4f}  "
          f"90th {s.abs_err.quantile(0.9):.3f}  99th {s.abs_err.quantile(0.99):.3f}  |err| >= 2: {int((s.abs_err >= 2).sum()):,} "
          f"({100 * (s.abs_err >= 2).mean():.2f}%)")
tr = df[df.split == "train"]
rank = int((tr.abs_err > r.abs_err).sum()) + 1
print(f"  CeCo2's error on its own training structure: {r.err:+.3f} muB/f.u.; rank {rank:,} of {len(tr):,} by |error| "
      f"in the training split (worst {100 * rank / len(tr):.2f}%)")
zero = tr[tr.truth_capped.abs() < 0.05]
print(f"  training structures with a label below 0.05 muB/f.u.: {len(zero):,} ({100 * len(zero) / len(tr):.1f}% of the split); "
      f"their median prediction {zero.pred_undec.median():.4f}, 99th percentile {zero.pred_undec.quantile(0.99):.3f}; "
      f"predicted above 1.0: {int((zero.pred_undec > 1.0).sum()):,}, above 2.0: {int((zero.pred_undec > 2.0).sum()):,}")
zrank = int((zero.pred_undec > r.pred_undec).sum()) + 1
print(f"  among them CeCo2's prediction ({r.pred_undec:.3f}) ranks {zrank:,} of {len(zero):,} from the top")


def parse(f):
    try:
        c = Composition(f)
        red = c.reduced_composition
        return {e.symbol: float(v) for e, v in red.items()}
    except Exception:
        return None


def select(pred):
    rows = []
    for i, f in zip(df.index, df.formula):
        if not isinstance(f, str) or "Co" not in f and "Ce" not in f:
            continue
        el = parse(f)
        if el and pred(el):
            rows.append(i)
    return df.loc[rows].copy()


def is_xco2(el):
    return len(el) == 2 and "Co" in el and abs(el["Co"] / sum(v for k, v in el.items() if k != "Co") - 2.0) < 1e-9


def is_ce_tm(el):
    return len(el) == 2 and "Ce" in el and (set(el) - {"Ce"}) <= {"Co", "Fe"}


def is_cem2(el):
    if len(el) != 2 or "Ce" not in el:
        return False
    other = [k for k in el if k != "Ce"][0]
    return abs(el[other] / el["Ce"] - 2.0) < 1e-9


sets = {"XCo2": select(is_xco2), "Ce-Co and Ce-Fe binaries": select(is_ce_tm), "CeM2": select(is_cem2)}
want = set()
for s in sets.values():
    want |= set(s.material_id)
info = {}
rx = re.compile(r'"material_id":\s*"([^"]+)"')
with open(CORPUS, encoding="utf-8") as fh:
    for line in fh:
        m = rx.search(line)
        if m and m.group(1) in want:
            rec = json.loads(line)
            info[m.group(1)] = (rec.get("space_group"), rec.get("n_sites"), rec.get("energy_above_hull"))
            if len(info) == len(want):
                break
print(f"\ncorpus: {len(info)} of {len(want)} selected entries found")


def show(name, s):
    s = s.copy()
    s["sg"] = s.material_id.map(lambda i: info.get(i, (None,) * 3)[0])
    s["n_sites"] = s.material_id.map(lambda i: info.get(i, (None,) * 3)[1])
    s["ehull"] = s.material_id.map(lambda i: info.get(i, (None,) * 3)[2])
    s["n_fu"] = s.formula.map(lambda f: sum(parse(f).values()))
    s["label_atom"] = s.truth_capped / s.n_fu
    s["pred_atom"] = s.pred_undec / s.n_fu
    s["A"] = s.formula.map(lambda f: [k for k in parse(f) if k not in ("Co",)][0] if name == "XCo2" else "")
    s = s.sort_values(["formula", "ehull"])
    print(f"\n=== {name}: {len(s)} entries ===")
    cols = ["material_id", "formula", "sg", "n_sites", "ehull", "split", "ordering", "truth_capped", "pred_undec",
            "label_atom", "pred_atom", "p_net0", "p_partial", "p_aligned"]
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(s[cols].to_string(index=False))
    s[cols + ["A"]].to_csv(osp.join(HERE, f"table_{name.split()[0].replace('-', '')}_2026-11-14.csv"), index=False)
    return s


x = show("XCo2", sets["XCo2"])
show("Ce-Co and Ce-Fe binaries", sets["Ce-Co and Ce-Fe binaries"])
show("CeM2", sets["CeM2"])

print("\n=== 3. summary of the XCo2 compounds in the cubic Laves type (Fd-3m) ===")
lav = x[x.sg == "Fd-3m"].copy()
lav["kind"] = lav.A.map(lambda a: "lanthanide" if a in LANTH else "other")
with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
    print(lav[["material_id", "formula", "kind", "ehull", "split", "ordering", "label_atom", "pred_atom"]].to_string(index=False))
ln = lav[(lav.kind == "lanthanide") & (lav.A != "Ce")]
print(f"\n  lanthanide RCo2 other than Ce, Fd-3m: n {len(ln)}; label per atom: min {ln.label_atom.min():.3f}, median "
      f"{ln.label_atom.median():.3f}, max {ln.label_atom.max():.3f}; with a label above 0.3 muB/atom: {int((ln.label_atom > 0.3).sum())}; "
      f"prediction per atom: min {ln.pred_atom.min():.3f}, median {ln.pred_atom.median():.3f}, max {ln.pred_atom.max():.3f}")
ot = lav[lav.kind == "other"]
print(f"  other XCo2, Fd-3m: n {len(ot)}; with a label below 0.05 muB/atom: {int((ot.label_atom < 0.05).sum())}; "
      f"their predictions per atom: {np.round(ot[ot.label_atom < 0.05].pred_atom.values, 3).tolist()}")
ce = lav[lav.A == "Ce"]
print(f"  CeCo2: label per atom {ce.label_atom.values.round(5).tolist()}, prediction per atom {ce.pred_atom.values.round(3).tolist()}")
