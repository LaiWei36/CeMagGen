"""fetch_templates_2026-10-26.py -- the family templates not on disk, from the Materials Project:
the hexagonal Ce2Co17 (mp-2216, the Th2Ni17-type template of the 2:17 family named in Methods 2.2.6),
and the donor compounds of the three families without a Ce member: ThMn12 (mp-31221) and SmFe12 (mp-1104899) for 1:12, and
for 1:13 (NaZn13 type, Fm-3c) and 6:13:1 (Nd6Fe13Si type, I4/mcm) the MP entry of the right space group with the lowest
energy above the hull among the candidate formulas. The API key is read from the MP_API_KEY environment variable and is never
written anywhere. The run is local (the machine has network; nothing of this touches the cluster).

Output: <out dir>/templates_2026-10-26.csv (family, type, mp_id, formula, space group, sites, energy above hull, volume per
atom, file) and one POSCAR per entry. Usage: python fetch_templates_2026-10-26.py <out dir>
"""
import io
import os
import sys

from mp_api.client import MPRester
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.stdout.reconfigure(encoding="utf-8")
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
key = os.environ.get("MP_API_KEY")
if not key:
    sys.exit("STOP: MP_API_KEY is not set in the environment")
BY_ID = {"mp-2216": ("2:17", "Th2Ni17", "P6_3/mmc"),
         "mp-31221": ("1:12", "ThMn12", "I4/mmm"),
         "mp-1104899": ("1:12", "ThMn12", "I4/mmm")}
SEARCH = {"1:13": (["NaZn13", "LaCo13", "LaNi13", "CaZn13", "KZn13", "BaZn13", "SrZn13"], "NaZn13", "Fm-3c"),
          "6:13:1": (["Nd6Fe13Si", "Nd6Fe13Cu", "Nd6Fe13Ga", "Nd6Fe13Au", "Nd6Fe13Ag", "Nd6Fe13Ge", "Nd6Fe13Sn",
                      "Pr6Fe13Si", "Pr6Fe13Cu", "La6Co11Ga3", "Nd6Fe13Al"], "Nd6Fe13Si", "I4/mcm")}
FIELDS = ["material_id", "formula_pretty", "symmetry", "nsites", "energy_above_hull", "volume", "structure"]
rows = []


def keep(doc, fam, typ, sg_expected):
    st = doc.structure
    sg = SpacegroupAnalyzer(st, symprec=0.1).get_space_group_symbol()
    mpid = str(doc.material_id)
    fn = f"{doc.formula_pretty}_{mpid}.vasp".replace("/", "_")
    st.to(filename=os.path.join(out, fn), fmt="poscar")
    rows.append((fam, typ, mpid, doc.formula_pretty, str(doc.symmetry.symbol), sg, len(st), doc.energy_above_hull,
                 st.volume / len(st), fn))
    print(f"kept {fam:7} {typ:10} {mpid:12} {doc.formula_pretty:12} MP symbol {doc.symmetry.symbol:10} (symprec 0.1: {sg:10}) "
          f"sites {len(st):4} E_hull {doc.energy_above_hull:.3f} V/atom {st.volume / len(st):.3f} -> {fn}")


with MPRester(key) as mpr:
    docs = mpr.materials.summary.search(material_ids=list(BY_ID), fields=FIELDS)
    got = {str(d.material_id): d for d in docs}
    for mpid, (fam, typ, sg) in BY_ID.items():
        if mpid not in got:
            print(f"MISSING {mpid} ({fam}, {typ})")
            continue
        d = got[mpid]
        if str(d.symmetry.symbol) != sg:
            print(f"WARNING {mpid}: MP symbol {d.symmetry.symbol}, expected {sg}")
        keep(d, fam, typ, sg)
    for fam, (formulas, typ, sg) in SEARCH.items():
        docs = mpr.materials.summary.search(formula=formulas, fields=FIELDS)
        cands = [d for d in docs if str(d.symmetry.symbol) == sg]
        print(f"{fam}: {len(docs)} entries for {formulas}, {len(cands)} with {sg}: "
              + ", ".join(f"{d.formula_pretty} {d.material_id} ({d.energy_above_hull:.3f})" for d in cands))
        if not cands:
            print(f"MISSING a {typ}-type entry for {fam}")
            continue
        best = min(cands, key=lambda d: (d.energy_above_hull, str(d.material_id)))
        keep(best, fam, typ, sg)

with io.open(os.path.join(out, "templates_2026-10-26.csv"), "w", encoding="utf-8", newline="\n") as f:
    f.write("family,type,mp_id,formula,mp_symbol,sg_symprec0p1,n_sites,e_above_hull,vol_per_atom,file\n")
    for r in rows:
        f.write(",".join(str(x) for x in r) + "\n")
print(f"wrote {len(rows)} templates to {out}")
