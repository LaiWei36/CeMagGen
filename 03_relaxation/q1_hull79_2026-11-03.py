"""Q1: extract the Ce-Co-Fe-Cu records of mp_dataset.jsonl with the selection rule of hull_from_labels.py
(species from POSCAR line 6 are a subset of {Ce, Co, Fe, Cu}), list them, and rebuild the label hull."""
import io, json, sys, hashlib, collections
from pymatgen.core import Composition
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram

sys.stdout.reconfigure(encoding="utf-8")
P = sys.argv[1]
OUT = sys.argv[2]
allowed = {"Ce", "Co", "Fe", "Cu"}
keys0 = None
rows = []
n = 0
with io.open(P, encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        n += 1
        if keys0 is None:
            keys0 = sorted(r.keys())
        species = {t for t in r["poscar"].split("\n")[5].split() if t.isalpha()}
        if not species or not species <= allowed:
            continue
        sym = r.get("symmetry")
        sg = None
        if isinstance(sym, dict):
            sg = sym.get("symbol")
        elif isinstance(sym, str):
            sg = sym
        rows.append(dict(material_id=r["material_id"], formula=r["formula_pretty"], nel=len(species),
                         nsites=r.get("n_sites"), sg=r.get("space_group"), ef=float(r["formation_energy_per_atom"]),
                         ehull=float(r["energy_above_hull"]), extra={k: r[k] for k in r if k not in ("poscar", "structure")}))
print("records in file:", n)
print("record keys of the first record:", keys0)
print("Ce-Co-Fe-Cu records:", len(rows), "by number of elements:", dict(collections.Counter(x["nel"] for x in rows)))
# extra non-structure fields of one record (to look for a database version field)
print("non-structure fields of the first system record:", {k: v for k, v in rows[0]["extra"].items() if k != "symmetry"})
print("symmetry field of the first system record:", rows[0]["extra"].get("symmetry"))
rows.sort(key=lambda x: (x["nel"], x["formula"], x["ef"]))
with io.open(OUT, "w", encoding="utf-8", newline="\n") as fo:
    fo.write("material_id,formula,n_elements,nsites,spacegroup,formation_energy_per_atom,energy_above_hull\n")
    for x in rows:
        fo.write(f"{x['material_id']},{x['formula']},{x['nel']},{x['nsites']},{x['sg']},{x['ef']:.6f},{x['ehull']:.6f}\n")
print("\nelemental entries:")
for x in rows:
    if x["nel"] == 1:
        print(f"  {x['formula']:3s} {x['material_id']:12s} nsites {x['nsites']!s:4s} sg {x['sg']!s:10s} Ef {x['ef']:+.4f} Ehull {x['ehull']:+.4f}")
# label hull exactly as hull_from_labels.py builds it (with the four _ref entries at zero)
ent = [PDEntry(Composition(x["formula"]), x["ef"] * Composition(x["formula"]).num_atoms, name=x["material_id"]) for x in rows]
pdA = PhaseDiagram(ent + [PDEntry(Composition(e), 0.0, name=f"{e}_ref") for e in sorted(allowed)])
pdB = PhaseDiagram(ent)
for lab, pdx in (("with _ref entries (hull_from_labels.py)", pdA), ("from the 79 records alone", pdB)):
    st = sorted(pdx.stable_entries, key=lambda e: (len(e.composition.elements), e.composition.reduced_formula))
    print(f"\nstable entries, {lab}: {len(st)}")
    for e in st:
        print(f"  {e.name:14s} {e.composition.reduced_formula:8s} Ef/atom {e.energy_per_atom:+.4f}")
# self-validation as hull_from_labels.py does
worst = sorted(((abs((x["ef"] - pdA.get_hull_energy_per_atom(Composition(x["formula"]))) - x["ehull"]), x["material_id"], x["formula"]) for x in rows), reverse=True)
print("\nself-validation: records off by more than 0.002:", sum(1 for w in worst if w[0] > 0.002), "; worst 3:", [(round(w[0], 4), w[1], w[2]) for w in worst[:3]])
with open(OUT, "rb") as f:
    print("md5 of the extracted CSV:", hashlib.md5(f.read()).hexdigest())
