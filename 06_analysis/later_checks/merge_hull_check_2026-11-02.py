"""Independent checks of the hull (and of Sect. 4's "where the MP
places them").

(a) The 53 MP entries of Table 3 (pilot_mace_reference.csv): the MP hull rebuilt, the energy above it of every
    known Ce-Co and Ce-Fe phase by the MP, by the potential, and the elemental Co entries.
(b) The DFT set on the MP hull: the two 2:17 candidates against Ce2Co17 computed in the same run.
(c) The same DFT set on a hull in which the MP entries of the seven held-out compositions are replaced by the nine
    controls as computed in this run (a variant hull, built here).
Read-only. Run with the python of the ChemGNN environment (pymatgen). Log: merge_hull_check_2026-11-02.log
"""
import numpy as np, pandas as pd
from pymatgen.core import Composition
from pymatgen.analysis.phase_diagram import PhaseDiagram, PDEntry

VR = "<path to the project tree>/<top-level folder>/second manuscript draft/verification_records"
ref = pd.read_csv(VR + "/umlip_pilot_2026-10-14/analysis_2026-10-16/pilot_mace_reference.csv")
d = pd.read_csv(VR + "/dft_shortlist_round2_2026-10-29/compare_shortlist_dft_2026-10-29.csv")

print("== (a) the MP entries ==")
mp = [PDEntry(Composition(r.formula), r.mp_Ef * Composition(r.formula).num_atoms, name=r.mp_id) for r in ref.itertuples()]
pd_mp = PhaseDiagram(mp)
print("MP hull vertices:", sorted({e.composition.reduced_formula for e in pd_mp.stable_entries}))
d["hullE_mine"] = [pd_mp.get_hull_energy_per_atom(Composition(f)) for f in d.formula]
print(f"rebuilt hull against hull_Ef_labelhull of the 374: max |diff| {np.abs(d.hullE_mine - d.hull_Ef_labelhull).max():.5f}")
print("known Ce-Co / Ce-Fe phases: MP E above the MP hull, the potential's E above the same hull (potential's E_f = column Ef), potential minus MP E_f")
for r in ref.itertuples():
    c = Composition(r.formula)
    els = {e.symbol for e in c.elements}
    if "Ce" in els and len(els) == 2 and els & {"Co", "Fe"}:
        h = pd_mp.get_hull_energy_per_atom(c)
        print(f"  {c.reduced_formula:8s} {r.mp_id:11s} {r.rep_space_group if isinstance(r.rep_space_group, str) else '':10s} MP Ef {r.mp_Ef:+.4f} MP above hull {r.mp_Ef - h:+.4f} (stored {r.mp_Ehull:+.4f}) | potential above hull {r.Ef - h:+.4f} | potential - MP {r.Ef - r.mp_Ef:+.4f}")
print("elemental Co entries (MP E_f per atom against the MP's Co reference; the potential's total energy per atom):")
for r in ref.itertuples():
    if Composition(r.formula).reduced_formula == "Co":
        print(f"  {r.mp_id:10s} n {r.n_atoms} MP Ef {r.mp_Ef:+.4f}  potential e1/atom {r.e1_per_atom:.4f}  potential Ef col {r.Ef:+.4f}")

print("\n== (b) the DFT set on the MP hull: Ce2Co17 and the 2:17 candidates below it ==")
for _, r in d[d.dft_dE_labelhull < 0].sort_values("dft_dE_labelhull").iterrows():
    print(f"  N {int(r.N):3d} {r.formula:11s} support {int(r.support):3d} {r.sg_relaxed:8s} DFT dE {r.dft_dE_labelhull:+.4f}  potential dE {r.mace_dE_eV_per_atom:+.4f}  control {bool(r.control)}")

print("\n== (c) the hull with the seven held-out compositions at this run's DFT (the nine controls) ==")
HELD = {"CeCo5", "Ce2Co17", "CeCo3", "Ce2Co7", "CeCo2", "CeFe2", "Ce2Fe17"}
ctrl = d[d.control & d.N.isin([92, 96, 253, 260, 332, 371, 372, 373, 374])]
ent = [e for e in mp if e.composition.reduced_formula not in HELD]
ent += [PDEntry(Composition(r.formula), r.dft_Ef * Composition(r.formula).num_atoms, name=f"N{int(r.N)}") for r in ctrl.itertuples()]
pd_alt = PhaseDiagram(ent)
print("vertices:", sorted({e.composition.reduced_formula for e in pd_alt.stable_entries}))
d["dE_alt"] = d.dft_Ef - np.array([pd_alt.get_hull_energy_per_atom(Composition(f)) for f in d.formula])
print(f"structures of the DFT set below this hull: {int((d.dE_alt < -1e-9).sum())}; min dE_alt {d.dE_alt.min():+.4f}")
for N in [212, 227, 182, 190, 253, 260, 332]:
    r = d[d.N == N].iloc[0]
    print(f"  N {N:3d} {r.formula:11s} MP hull {r.dft_dE_labelhull:+.4f} -> controls-at-DFT hull {r.dE_alt:+.4f}")
T6 = {"Ce2FeCo16": 212, "Ce2Fe2Co15": 182, "Ce2Fe3Co14": 199, "CeCo12": 175, "CeCo13": 143, "Ce3Fe8Co": 235, "Ce2Fe7": 156,
      "Ce2Co15Cu2": 345, "Ce2Fe5Co12": 148, "CeFe2Co10": 82, "Ce3Fe7Co2": 258, "Ce2Fe14Co3": 109, "CeFe10Co2": 13}
k = 0
for f, N in T6.items():
    r = d[d.N == N].iloc[0]
    inside = r.dE_alt <= 0.04
    k += inside
    print(f"  Table 6 {f:11s} N {N:3d} MP hull {r.dft_dE_labelhull:+.4f} alt {r.dE_alt:+.4f} {'within two bars' if inside else 'OUT of two bars'}")
print(f"Table 6 rows within two bars on the alternative hull: {k} of 13")
s = d[d.in_shortlist]
Y = float(d.loc[d.N == 371, "mag_abs_per_atom"].iloc[0])
for col in ["dft_dE_labelhull", "dE_alt"]:
    win = s[s[col] <= 0.10]
    conf = win[win.novel & (win.mag_abs_per_atom >= Y)]
    print(f"  {col:17s}: shortlist within the window {len(win)}; confirmed (novel, window, >= yardstick) {len(conf)} structures in {conf.formula.nunique()} compositions")
