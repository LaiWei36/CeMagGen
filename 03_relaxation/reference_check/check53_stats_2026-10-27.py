"""check53_stats_2026-10-27.py -- the statistics of the first check of the potential (Sect. 2.3.4: the 53 MP entries of the
Ce-Co-Fe-Cu system within 0.10 eV/atom of the MP hull, relaxed with MACE-MPA-0 from their MP geometries in the pilot of
2026-10-16) recomputed from the pilot's table, as the basis of the summary table of the first check
(Table 3 of the paper). Reads
umlip_pilot_2026-10-14/analysis_2026-10-16/pilot_mace_reference.csv (one row per MP entry: max_disp_A, dvol_pct,
released_per_atom, Ef = the potential's formation energy after its relaxation, mp_Ef, mp_Ehull, mp_vol, rep_space_group),
prints the summary by set (all, elemental, compounds, Ce compounds, compounds without Ce), the largest volume changes, and the
per-phase lists. The volume change and the energy released are reported in magnitude. Nothing is written but stdout.

Usage: python check53_stats_2026-10-27.py <pilot_mace_reference.csv>
"""
import csv
import io
import math
import re
import statistics as st
import sys

sys.stdout.reconfigure(encoding="utf-8")
rows = list(csv.DictReader(io.open(sys.argv[1], encoding="utf-8")))


def f(r, k):
    return float(r[k])


def pct(v, p):
    v = sorted(v)
    k = (len(v) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


for r in rows:
    r["elems"] = sorted(set(re.findall(r"[A-Z][a-z]?", r["formula_man"])))
    r["diff"] = f(r, "Ef") - f(r, "mp_Ef")
    r["absdv"] = abs(f(r, "dvol_pct"))
    r["absrel"] = abs(f(r, "released_per_atom"))
sets = [("all", rows),
        ("elemental", [r for r in rows if len(r["elems"]) == 1]),
        ("compounds", [r for r in rows if len(r["elems"]) > 1]),
        ("Ce compounds", [r for r in rows if len(r["elems"]) > 1 and "Ce" in r["elems"]]),
        ("compounds without Ce", [r for r in rows if len(r["elems"]) > 1 and "Ce" not in r["elems"]])]
print(f"rows {len(rows)}; sets: " + ", ".join(f"{n} {len(s)}" for n, s in sets))
print("\n== summary (displacement in A; volume change in % in magnitude; energy released and E_f difference, potential minus MP, in eV/atom) ==")
print("| set | n | largest displacement, median | p90 | volume change, median | p90 | max | energy released, median | p90 | E_f difference, mean absolute | mean |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, s in sets:
    md = [f(r, "max_disp_A") for r in s]
    dv = [r["absdv"] for r in s]
    rel = [r["absrel"] for r in s]
    d = [r["diff"] for r in s]
    print(f"| {name} | {len(s)} | {st.median(md):.3f} | {pct(md, .9):.3f} | {st.median(dv):.1f} | {pct(dv, .9):.1f} | {max(dv):.1f} | "
          f"{st.median(rel):.3f} | {pct(rel, .9):.3f} | {st.mean(abs(x) for x in d):.3f} | {st.mean(d):+.3f} |")
print("\n== the largest volume changes ==")
for r in sorted(rows, key=lambda r: -r["absdv"])[:6]:
    print(f"  {r['formula_man']:10s} {r['mp_id']:12s} {r['rep_space_group']:10s} dV {f(r, 'dvol_pct'):+.1f} %  "
          f"largest displacement {f(r, 'max_disp_A'):.3f} A  E_f - MP {r['diff']:+.3f}")
print("\n== per phase (formula, MP id, space group of the relaxed structure, atoms, MP volume A^3/atom, dV %, largest displacement A, "
      "released eV/atom, E_f MP, E_f potential, difference, MP energy above hull) ==")
for name, s in sets[1:3]:
    print(f"-- {name} ({len(s)})")
    for r in sorted(s, key=lambda r: (r["elems"], r["formula_man"])):
        print(f"  {r['formula_man']:12s} {r['mp_id']:12s} {r['rep_space_group']:10s} {int(f(r, 'n_atoms')):3d} {f(r, 'mp_vol'):7.2f} "
              f"{f(r, 'dvol_pct'):+5.1f} {f(r, 'max_disp_A'):.3f} {f(r, 'released_per_atom'):+.3f} {f(r, 'mp_Ef'):+.3f} "
              f"{f(r, 'Ef'):+.3f} {r['diff']:+.3f} {f(r, 'mp_Ehull'):.3f}")
