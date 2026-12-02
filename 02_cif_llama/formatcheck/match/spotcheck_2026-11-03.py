"""Spot check of the matcher verdicts of the structure match: 15 random valid lines that it scored as matching and 15 it
scored as not matching (seed 7), re-read here with the multiplicity-checked reader (the generated CIF repaired, then both
read strictly at 0.02 A) and compared with StructureMatcher at the settings of Sect. 2.2.5 (ltol 0.2, stol 0.3,
angle_tol 5, primitive cells, scale on, species compared). Prints each verdict beside the recorded one, which the output labels "helper".
Usage: python -I -B spotcheck_2026-11-03.py <project root> <pairs jsonl.gz> <match_per_line csv>
"""
import csv
import gzip
import importlib.util
import json
import random
import sys
import warnings

warnings.filterwarnings("ignore")
root, pairs_gz, per_line = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("crr", root + "/CIF_LLaMA/structure_generation/cif_read_repair.py")
crr = importlib.util.module_from_spec(spec)
sys.modules["crr"] = crr
spec.loader.exec_module(crr)
from pymatgen.analysis.structure_matcher import StructureMatcher

with open(per_line, encoding="utf-8-sig", newline="") as fh:
    rows = [r for r in csv.DictReader(fh) if r["valid"] == "True" and r["fit"] in ("True", "False")]
rng = random.Random(7)
pick = rng.sample([r for r in rows if r["fit"] == "True"], 15) + rng.sample([r for r in rows if r["fit"] == "False"], 15)
want = {int(r["truth_line"]): r["fit"] == "True" for r in pick}
pairs = {}
with gzip.open(pairs_gz, "rt", encoding="utf-8") as fh:
    for line in fh:
        p = json.loads(line)
        if p["line"] in want:
            pairs[p["line"]] = p
sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=True, scale=True, attempt_supercell=False)
agree = 0
for k in sorted(want):
    p = pairs[k]
    repaired, rep = crr.repair_cif_text(p["gen_cif"], tol_ang=0.02, decimals=5, material_id=p["material_id"])
    gen, _ = crr.read_generated_cif(repaired, tol_ang=0.02, strict=True)
    ref, _ = crr.read_generated_cif(p["test_cif"], tol_ang=0.02, strict=True)
    fit = bool(sm.fit(ref, gen))
    agree += fit == want[k]
    print(f"line {k:6d} {p['cellcomp']:18s} helper {want[k]!s:5s} here {fit!s:5s} {'ok' if fit == want[k] else 'DIFFERS'}")
print(f"agree on {agree} of {len(want)}")
