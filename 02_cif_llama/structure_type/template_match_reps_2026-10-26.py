"""template_match_reps_2026-10-26.py -- the structure-type comparison of Methods 2.2.6 applied to the 1,314 representatives of the
regrouped near-hull batch. For every representative in a family, the
species are mapped by sublattice (Ce stays Ce, every transition metal, copper included, becomes the template's host species),
the reduced formula after the mapping must equal the template's (else a logged non-match), and the pymatgen StructureMatcher
(ltol 0.2, stol 0.3, angle 5, primitive_cell True, scale True) is run against each template of the family (both polymorphs
where the family has two). Templates: the Ce members of the scope-1 reference set (CeCo5 mp-764; Ce2Co17 mp-1105572; CeCo3
mp-570872; Ce2Co7 mp-1196386 and mp-1188550; CeCo2 mp-1112) and the fetched ones of templates_2026-10-26.csv (Ce2Co17 mp-2216;
ThMn12 mp-31221 and SmFe12 mp-1104899; the NaZn13-type and Nd6Fe13Si-type donors), each written in the conventional setting with
its rare earth replaced by Ce and every other species by the host. Off-family representatives have no template and are listed
as such. Waits up to 15 minutes for the templates CSV. Output: template_match_reps_2026-10-26.csv and the summary on stdout.

Usage: python template_match_reps_2026-10-26.py <project root> <output dir>
"""
import os
import sys
import time

import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.stdout.reconfigure(encoding="utf-8")
ROOT, OUT = sys.argv[1:3]
SG = os.path.join(ROOT, "CIF_LLaMA", "structure_generation")
UR = os.path.join(SG, "batch2_score", "umlip_relax")
REF = os.path.join(SG, "batch2_score", "dft_scope1_2026-09-28", "reference_phases")
TPL = os.path.join(OUT, "templates")
RE = {"Ce", "La", "Nd", "Pr", "Sm", "Th", "Na", "K", "Ca", "Sr", "Ba", "Y", "Gd"}
CONV_CELLS = {"1:5": [6], "2:17": [38, 57], "1:12": [26], "6:13:1": [80], "1:13": [112], "2:7": [36, 54], "1:3": [36], "1:2": [24]}
FAMILY_SG = {"1:5": ["P6/mmm"], "2:17": ["R-3m", "P6_3/mmc"], "1:12": ["I4/mmm"], "6:13:1": ["I4/mcm"], "1:13": ["Fm-3c"],
             "2:7": ["P6_3/mmc", "R-3m"], "1:3": ["R-3m"], "1:2": ["Fd-3m"]}

csv = os.path.join(TPL, "templates_2026-10-26.csv")
for _ in range(90):
    if os.path.exists(csv):
        break
    time.sleep(10)
else:
    sys.exit("STOP: templates_2026-10-26.csv did not appear")
tpl = pd.read_csv(csv)


def prep_template(path):
    st = Structure.from_file(path)
    st = SpacegroupAnalyzer(st, symprec=0.1).get_conventional_standard_structure()
    species = [str(s) for s in st.composition.elements]
    non_re = [s for s in species if s not in RE]
    host = max(non_re, key=lambda s: st.composition[s])
    mapping = {s: ("Ce" if s in RE else host) for s in species}
    st.replace_species(mapping)
    sg = SpacegroupAnalyzer(st, symprec=0.1).get_space_group_symbol()
    return st, host, sg


templates = {"1:5": [("CaCu5", os.path.join(REF, "Ce1Co5_mp-764.vasp"))],
             "2:17": [("Th2Zn17", os.path.join(REF, "Ce2Co17_mp-1105572.vasp"))],
             "1:3": [("PuNi3", os.path.join(REF, "Ce3Co9_mp-570872.vasp"))],
             "2:7": [("Ce2Ni7", os.path.join(REF, "Ce8Co28_mp-1196386.vasp")), ("Gd2Co7", os.path.join(REF, "Ce4Co14_mp-1188550.vasp"))],
             "1:2": [("MgCu2", os.path.join(REF, "Ce2Co4_mp-1112.vasp"))],
             "1:12": [], "1:13": [], "6:13:1": []}
for _, t in tpl.iterrows():
    templates.setdefault(t.family, []).append((f"{t.type} {t.mp_id}", os.path.join(TPL, t.file)))
prepped = {}
for fam, lst in templates.items():
    prepped[fam] = []
    for name, path in lst:
        if not os.path.exists(path):
            print(f"template file missing: {fam} {name} {path}")
            continue
        st, host, sg = prep_template(path)
        prepped[fam].append((name, st, host))
        print(f"template {fam:7} {name:22} host {host:2} conventional {len(st):4} sites {sg:10} reduced {st.composition.reduced_formula}")

sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True)
g = pd.read_csv(os.path.join(UR, "regroup", "groups.csv"))
comp = pd.read_csv(os.path.join(UR, "regroup", "compositions.csv"))
largest = set(comp.support_rep)
top = set(comp[comp.support >= 100].support_rep)


def main_cell(s):
    cc = {}
    for tok in str(s).split():
        a, b = tok.split("x")
        cc[int(a)] = int(b)
    return max(cc, key=lambda k: (cc[k], -k))


rows = []
t0 = time.time()
for i, row in g.iterrows():
    fam = row.family
    rec = dict(material_id=row.rep_material_id, formula=row.formula, family=fam, group_id=row.group_id, n_members=row.n_members, cells=row.cells,
               main_cell=main_cell(row.cells), rep_space_group=row.rep_space_group, dE_median=row.dE_median, is_largest=row.rep_material_id in largest,
               is_top=row.rep_material_id in top, is_holdout=row.is_holdout, n_templates=len(prepped.get(fam, [])), formula_ok=None, matched=None,
               template="", rms=float("nan"), note="")
    rec["recovery_cell"] = any(rec["main_cell"] % cv == 0 for cv in CONV_CELLS.get(fam, []))
    rec["sg_family"] = row.rep_space_group in FAMILY_SG.get(fam, [])
    if not prepped.get(fam):
        rec["note"] = "no template (off-family)" if fam == "other" else "no template"
        rows.append(rec)
        continue
    path = os.path.join(UR, "regroup", "poscars", row.rep_file + ".vasp")
    try:
        gen0 = Structure.from_file(path)
    except Exception as e:
        rec["note"] = f"unreadable: {type(e).__name__}"
        rows.append(rec)
        continue
    best = None
    ok_any = False
    for name, tst, host in prepped[fam]:
        gen = gen0.copy()
        gen.replace_species({str(s): ("Ce" if str(s) == "Ce" else host) for s in gen.composition.elements})
        if gen.composition.reduced_formula != tst.composition.reduced_formula:
            continue
        ok_any = True
        try:
            fit = sm.fit(gen, tst)
        except Exception as e:
            rec["note"] = f"matcher error {type(e).__name__}"
            fit = False
        if fit:
            rms = sm.get_rms_dist(gen, tst)
            val = rms[0] if rms else float("nan")
            if best is None or val < best[1]:
                best = (name, val)
    rec["formula_ok"] = ok_any
    if not ok_any:
        rec["matched"] = False
        rec["note"] = "reduced formula differs from the template after the mapping"
    else:
        rec["matched"] = best is not None
        if best:
            rec["template"], rec["rms"] = best
    rows.append(rec)
    if (i + 1) % 100 == 0:
        print(f"  {i + 1} representatives, {time.time() - t0:.0f} s", flush=True)
m = pd.DataFrame(rows)
m.to_csv(os.path.join(OUT, "template_match_reps_2026-10-26.csv"), index=False)
print(f"done in {time.time() - t0:.0f} s; written template_match_reps_2026-10-26.csv")

inf = m[m.family != "other"]
print("=" * 100)
print(f"representatives {len(m)}; in a family {len(inf)}; off-family {(m.family == 'other').sum()}; with a template {(m.n_templates > 0).sum()}")
print(f"in a family: reduced formula equals the template's after the mapping {int(inf.formula_ok.fillna(False).sum())}; matched {int(inf.matched.fillna(False).sum())}")
print("by family (representatives, formula ok, matched, matched share of formula-ok; largest groups matched / n; top-tier matched / n):")
for fam, s in inf.groupby("family"):
    fo = s.formula_ok.fillna(False)
    mt = s.matched.fillna(False)
    lg = s[s.is_largest]
    tp = s[s.is_top]
    print(f"  {fam:7} n {len(s):4}  formula ok {int(fo.sum()):4}  matched {int(mt.sum()):4} ({100 * mt.sum() / max(fo.sum(), 1):5.1f} % of formula-ok)  "
          f"largest {int(lg.matched.fillna(False).sum()):3}/{len(lg):3}  top tier {int(tp.matched.fillna(False).sum()):3}/{len(tp):3}  "
          f"rms median {s[mt].rms.median() if mt.any() else float('nan'):.3f}")
print("by cell kind (family representatives): recovery cell vs discovery cell:")
for kind, s in inf.groupby("recovery_cell"):
    print(f"  recovery_cell={kind}: n {len(s)}, formula ok {int(s.formula_ok.fillna(False).sum())}, matched {int(s.matched.fillna(False).sum())}")
print("space-group reading against the template match (family representatives with the formula ok):")
ok = inf[inf.formula_ok.fillna(False)]
print(pd.crosstab(ok.sg_family, ok.matched.fillna(False), rownames=["family SG"], colnames=["matched"]).to_string())
print("top-tier largest groups: " + str(pd.crosstab(m[m.is_top].family, m[m.is_top].matched.fillna(False)).to_dict()))
print("groups >= 100: matched " + str(int(m[(m.n_members >= 100)].matched.fillna(False).sum())) + " of " + str(int((m.n_members >= 100) & (m.family != 'other')).sum() if False else (m.n_members >= 100).sum()))
print("held-out largest groups: " + "; ".join(f"{a} {cl} {sg} {'match' if mt else 'no'} {rms:.3f}" for a, cl, sg, mt, rms in
                                               zip(m[m.is_holdout & m.is_largest].formula, m[m.is_holdout & m.is_largest].main_cell, m[m.is_holdout & m.is_largest].rep_space_group,
                                                   m[m.is_holdout & m.is_largest].matched.fillna(False), m[m.is_holdout & m.is_largest].rms)))
print("matched representatives by template: " + str(m[m.matched.fillna(False)].template.value_counts().to_dict()))
print("non-matches at a recovery cell with the family space group (formula, cell, SG, members): " + "; ".join(
    f"{a} {cl} {sg} {nm}" for a, cl, sg, nm in zip(ok[ok.recovery_cell & ok.sg_family & ~ok.matched.fillna(False)].formula,
                                                  ok[ok.recovery_cell & ok.sg_family & ~ok.matched.fillna(False)].main_cell,
                                                  ok[ok.recovery_cell & ok.sg_family & ~ok.matched.fillna(False)].rep_space_group,
                                                  ok[ok.recovery_cell & ok.sg_family & ~ok.matched.fillna(False)].n_members)))
print("matches at a discovery cell (formula, cell, SG, members, template): " + "; ".join(
    f"{a} {cl} {sg} {nm} {t}" for a, cl, sg, nm, t in zip(ok[~ok.recovery_cell & ok.matched.fillna(False)].formula, ok[~ok.recovery_cell & ok.matched.fillna(False)].main_cell,
                                                         ok[~ok.recovery_cell & ok.matched.fillna(False)].rep_space_group, ok[~ok.recovery_cell & ok.matched.fillna(False)].n_members,
                                                         ok[~ok.recovery_cell & ok.matched.fillna(False)].template)))
