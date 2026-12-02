"""Independent recount of the headline numbers of the structure match of the format check, from its per-line
table and the training-split flags of 2026-10-05, with the csv module only (no pandas, none of the matching code).
Usage: python -I -B recount_2026-11-03.py <match_per_line csv> <test_lines_1_35000.csv>
"""
import csv
import sys
from collections import Counter

per_line, flags = sys.argv[1:3]


def yes(v):
    return str(v).strip().lower() in ("true", "1", "1.0", "yes")


with open(flags, encoding="utf-8-sig", newline="") as fh:
    fl = {int(r["line"]): r for r in csv.DictReader(fh)}
c = Counter()
with open(per_line, encoding="utf-8-sig", newline="") as fh:
    rows = list(csv.DictReader(fh))
print("rows", len(rows), "distinct lines", len({r["truth_line"] for r in rows}))
for r in rows:
    f = fl[int(r["truth_line"])]
    v, res, fit = yes(r["valid"]), yes(r["resolved"]), yes(r["fit"])
    cit, csg = yes(f["cell_in_train"]), yes(f["cellsg_in_train"])
    c["all"] += 1
    c["resolved"] += res
    c["resolved_fit"] += res and fit
    c["valid"] += v
    c["valid_fit"] += v and fit
    if v:
        k = "notrain" if not cit else ("train_samesg" if csg else "train_othersg")
        c[k] += 1
        c[k + "_fit"] += fit
        c["bin_" + r["size_bin"]] += 1
        c["bin_" + r["size_bin"] + "_fit"] += fit
    c["prompt_notrain"] += not cit
    c["prompt_train_samesg"] += cit and csg


def pct(a, b):
    return f"{c[a]:,} of {c[b]:,} = {100 * c[a] / c[b]:.1f}%" if c[b] else f"{c[a]} of 0"


print("valid outputs that match their test structure:", pct("valid_fit", "valid"))
print("resolved outputs that match:", pct("resolved_fit", "resolved"))
print("valid, prompt not in the training split:", pct("notrain_fit", "notrain"))
print("valid, prompt in the training split with other space groups only:", pct("train_othersg_fit", "train_othersg"))
print("valid, prompt in the training split with the test space group:", c["train_samesg"])
print("all prompts not in the training split:", c["prompt_notrain"], "with the same space group:", c["prompt_train_samesg"])
for b in ("1-3", "4-20", "21-40", "41-60", "61-80", "81-100", "101-112", ">112"):
    if c["bin_" + b]:
        print(f"  valid, cells of {b} atoms:", pct("bin_" + b + "_fit", "bin_" + b))
