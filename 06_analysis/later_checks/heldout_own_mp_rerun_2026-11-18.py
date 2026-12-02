"""Check of Methods 2.2.5 / Results 3.5: the held-out groups' representatives against each phase's OWN MP structure,
element for element, with the matcher settings of the record (ltol 0.2, stol 0.3, angle 5, primitive cells, scaled).
The record (results_rebase_2026-10-26/template_match_reps) compared Ce2Fe17 and CeFe2 with the cobalt templates."""
import os, glob
import pandas as pd
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
ROOT = "<path to the project tree>"
SG = ROOT + "/CIF_LLaMA/structure_generation/batch2_score"
REF = SG + "/dft_scope1_2026-09-28/reference_phases"
POS = SG + "/umlip_relax/regroup/poscars"
TPL = ROOT + "/<top-level folder>/second manuscript draft/verification_records/results_rebase_2026-10-26/templates"
g = pd.read_csv(SG + "/umlip_relax/regroup/groups.csv")
print("template folder:", sorted(os.listdir(TPL))[:20])
own = {  # (formula, cell) -> own MP structure file
    ("CeCo5", 6): REF + "/Ce1Co5_mp-764.vasp",
    ("Ce2Co17", 57): REF + "/Ce2Co17_mp-1105572.vasp",
    ("Ce2Fe17", 57): REF + "/Ce2Fe17_mp-654.vasp",
    ("Ce2Fe17", 38): REF + "/Ce4Fe34_mp-1195962.vasp",
    ("Ce2Co7", 54): REF + "/Ce4Co14_mp-1188550.vasp",
    ("Ce2Co7", 36): REF + "/Ce8Co28_mp-1196386.vasp",
    ("CeCo3", 36): REF + "/Ce3Co9_mp-570872.vasp",
    ("CeCo2", 24): REF + "/Ce2Co4_mp-1112.vasp",
    ("CeFe2", 24): REF + "/Ce2Fe4_mp-204.vasp",
}
cand = glob.glob(TPL + "/*2216*")
if cand:
    own[("Ce2Co17", 38)] = cand[0]
sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True)

def main_cell(s):
    cc = {}
    for tok in str(s).split():
        a, b = tok.split("x")
        cc[int(a)] = int(b)
    return max(cc, key=lambda k: (cc[k], -k))

h = g[g.formula.isin(["CeCo5", "Ce2Co17", "CeCo3", "Ce2Co7", "CeCo2", "CeFe2", "Ce2Fe17"]) & (g.n_members >= 170)].copy()
h["cell"] = h.cells.map(main_cell)
vals = []
for _, r in h.iterrows():
    key = (r.formula, r.cell)
    if key not in own:
        print("%-8s %3d members %3d: no own-MP file mapped (not a group of Table 4)" % (r.formula, r.cell, r.n_members))
        continue
    rep = Structure.from_file(POS + "/" + r.rep_file + ".vasp")
    mp = Structure.from_file(own[key])
    fit = sm.fit(rep, mp)
    rms = sm.get_rms_dist(rep, mp)
    sg_mp = SpacegroupAnalyzer(mp, symprec=0.1).get_space_group_symbol()
    print("%-8s cell %3d members %3d rep %-9s | own MP %-28s %-9s | fit %s rms %s" % (r.formula, r.cell, r.n_members, r.rep_space_group, os.path.basename(own[key]), sg_mp, fit, ("%.4f" % rms[0]) if rms else None))
    if rms:
        vals.append(rms[0])
print("groups compared %d; all fit: %s; rms min %.4f max %.4f" % (len(vals), len(vals) == len(h[h.apply(lambda r: (r.formula, r.cell) in own, axis=1)]), min(vals), max(vals)))
