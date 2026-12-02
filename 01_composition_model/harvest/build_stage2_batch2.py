"""build_stage2_batch2.py.
Build the second Stage-2 composition batch from the cap-40 basis
(decided 2026-09-16):
  group A: every novel in-family composition containing Co or Fe, grouped by
           family;
  group B: every novel off-family composition containing Co or Fe whose Ce
           content is at most 20 at.%. Ce presence is guaranteed upstream
           (harvest prefix and the map's REQUIRE_ELEMENT).
Output: stage2_batch2.csv beside the basis (one file, batch_group column),
plus a per-group summary on stdout. Stdlib only."""
import csv, io, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")
V = "<folder of directions_ce_focus40.csv>"

def parse_formula(f):
    return {el: int(n) if n else 1 for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f) if el}

rows = list(csv.DictReader(io.open(os.path.join(V, "directions_ce_focus40.csv"), encoding="utf-8")))
batch, at20 = [], []
for r in rows:
    if r["novel"] != "yes" or r["has_3d"] != "yes":
        continue
    c = parse_formula(r["formula"])
    tot = sum(c.values())
    ce_pct = 100.0 * c.get("Ce", 0) / tot
    r = dict(r)
    r["ce_at_pct"] = round(ce_pct, 1)
    if r["family"] != "other":
        r["batch_group"] = "A_family_" + r["family"]
        batch.append(r)
    else:
        if ce_pct <= 20.0 + 1e-9:
            r["batch_group"] = "B_other_CeAtMost20"
            batch.append(r)
        else:
            at20.append(r)   # now: the excluded remainder above 20 %

cols = ["batch_group", "formula", "class", "n_elements", "n_atoms", "tm_re_ratio",
        "family", "structure_type", "ce_at_pct", "fe_frac_tm", "cu_frac_tm",
        "cu_at_pct", "cu_band", "model_count"]
fam_order = ["1:5", "2:17", "1:12", "6:13:1", "1:13", "2:7", "1:3", "1:2"]
order = {("A_family_" + f): i for i, f in enumerate(fam_order)}
order["B_other_CeAtMost20"] = 99
batch.sort(key=lambda r: (order.get(r["batch_group"], 98), r["formula"]))
out = os.path.join(V, "stage2_batch2.csv")
with io.open(out, "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    w.writeheader(); w.writerows(batch)

from collections import Counter
g = Counter(r["batch_group"] for r in batch)
print(f"stage2_batch2.csv written: {len(batch)} compositions")
for k in sorted(g, key=lambda k: order.get(k, 98)):
    sub = [r for r in batch if r["batch_group"] == k]
    ec = Counter(r["n_elements"] for r in sub)
    print(f"  {k:22s} {g[k]:5d}  (2el {ec.get('2',0)}, 3el {ec.get('3',0)}, 4el {ec.get('4',0)})")
qa = sum(1 for r in batch if r["n_elements"] == "4")
print(f"quaternaries in the batch: {qa}")
print(f"off-family rows excluded (Ce > 20 at.%): {len(at20)}")
# atom-count spread (drives the cell-size discussion)
na = Counter((int(r["n_atoms"]) - 1) // 10 for r in batch)
print("atoms per formula (bins of 10):", {f"{10*k+1}-{10*k+10}": na[k] for k in sorted(na)})
