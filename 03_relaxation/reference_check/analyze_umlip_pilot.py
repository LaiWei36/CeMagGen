"""analyze_umlip_pilot.py -- read the universal-potential pilot (the plan of 2026-10-14) against its pass criteria.

Inputs: the cluster results folder (results/<potential>/relax_<potential>_<task>[_<set>].csv and relaxed/<task>/<id>.vasp),
the pilot inputs folder (inputs_manifest.csv, scope1/, reference/, dft120/), the label hull, and optionally the
ChemGNN re-scoring of the relaxed 897 (rescore_chemgnn.py output, one CSV per potential).

Sections: 0 integrity; 1 elemental references and formation energies; V1 the 53 MP structures; V2 the 120 at the fixed
cell against DFT round 2; V3 the nine controls against MP; P the 897 free relaxations; R the re-scored screen against
the original screen and against DFT; X agreement between the two potentials.

Usage (hull_env): python -I -B analyze_umlip_pilot.py --results <dir> --inputs <dir> --hull <file> --out <dir>
                  [--potentials orb mace] [--rescore orb=<csv> mace=<csv>]
"""
import argparse
import io
import os.path as osp
import sys
import warnings

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Composition
from pymatgen.io.vasp import Poscar
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--inputs", required=True)
ap.add_argument("--hull", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--potentials", nargs="+", default=["orb", "mace"])
ap.add_argument("--rescore", nargs="*", default=[], help="potential=csv pairs from rescore_chemgnn.py on relaxed/free")
ap.add_argument("--rescore-fixed", nargs="*", default=[], help="potential=csv pairs from rescore_chemgnn.py on relaxed/fixed (the 120)")
ap.add_argument("--no-match", action="store_true")
a = ap.parse_args()
fh = io.open(osp.join(a.out, "analyze_umlip_pilot.log"), "w", encoding="utf-8", newline="\n")


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s)
    fh.write(s + "\n")


def q(x, p):
    return float(np.nanpercentile(x, p)) if len(x) else float("nan")


man = pd.read_csv(osp.join(a.inputs, "inputs_manifest.csv"))
# the round-2 DFT values are stored on the dft120 rows (id <rep_file>__dft); the scope-1 rows carry only N, so the
# values are mapped onto them by rep_file in add_ef (found on the first run, 2026-10-16)
dft_by_rep = man[man.set == "dft120"].set_index("rep_file")[["dft_round2_Ef", "dft_round2_dE_labelhull"]]
hull = {}
with io.open(a.hull, encoding="utf-8") as f:
    for line in f:
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3 and p[0].endswith("_hull"):
            hull[p[0][:-5]] = -float(p[2])
sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True, comparator=ElementComparator())
# MP comparators of the nine calibration controls (polymorph-matched; the two hexagonal MP entries are low-moment runs,
# so the rhombohedral values are used for them, as in the round-2 comparison)
CTRL_MP = {"CeCo5__Ce1Co5__g1": ("Ce1Co5_mp-764", -0.088128), "CeFe2__Ce8Fe16__g1": ("Ce2Fe4_mp-204", -0.080345),
           "Ce2Co17__Ce6Co51__g1": ("Ce2Co17_mp-1105572", -0.062083), "Ce2Co17__Ce4Co34__g1": ("Ce2Co17_mp-1105572", -0.062083),
           "Ce2Fe17__Ce6Fe51__g1": ("Ce2Fe17_mp-654", 0.015782), "Ce2Fe17__Ce4Fe34__g1": ("Ce4Fe34_mp-1195962", 0.015954),
           "CeCo3__Ce9Co27__g1": ("Ce3Co9_mp-570872", -0.147834), "Ce2Co7__Ce12Co42__g1": ("Ce4Co14_mp-1188550", -0.121472),
           "Ce2Co7__Ce8Co28__g1": ("Ce4Co14_mp-1188550", -0.121472)}

tables = {}
for pot in a.potentials:
    log("\n" + "#" * 100 + f"\nPOTENTIAL {pot}")
    rdir = osp.join(a.results, "results", pot)
    csvs = {}
    for name in ("elements", "free_reference", "fixed_scope1", "single_dft120", "free_scope1"):
        p = osp.join(rdir, f"relax_{pot}_{name}.csv")
        csvs[name] = pd.read_csv(p) if osp.exists(p) else None
        if csvs[name] is None:
            desc = "missing"
        else:
            df = csvs[name]
            conv = int((df.converged == True).sum()) if "converged" in df else "-"
            desc = f"{len(df)} rows, errors {int(df.error.notna().sum())}, converged {conv}"
        log(f"  {name:16s} {desc}")
    if any(csvs[k] is None for k in ("elements", "free_reference", "fixed_scope1", "single_dft120")):
        log("  incomplete (elements, reference, fixed or single missing), skipped")
        continue
    # 1. elemental references
    el = csvs["elements"].set_index("id")
    eref = {"Fe": el.loc["Fe_bcc", "e1_per_atom"], "Co": el.loc["Co_hcp", "e1_per_atom"], "Cu": el.loc["Cu_fcc", "e1_per_atom"],
            "Ce": el.loc["Ce_fcc", "e1_per_atom"]}
    log("1. elemental references (eV/atom, relaxed): " + ", ".join(f"{k} {v:+.4f}" for k, v in eref.items())
        + "; volumes (A^3/atom): " + ", ".join(f"{i} {el.loc[i, 'vol1_per_atom']:.2f}" for i in el.index))

    def add_ef(df):
        df = df.merge(man, on="id", how="left", suffixes=("", "_man"))
        for col in ("dft_round2_Ef", "dft_round2_dE_labelhull"):
            df[col] = df[col].fillna(df.id.map(dft_by_rep[col]))
        comp = df.cellcomp.apply(Composition)
        df["Ef"] = [(e - sum(c[eln] * eref[str(eln)] for eln in c)) / c.num_atoms for e, c in zip(df.e1_eV, comp)]
        df["Ef0"] = [(e - sum(c[eln] * eref[str(eln)] for eln in c)) / c.num_atoms for e, c in zip(df.e0_eV, comp)]
        df["dE"] = df.Ef - df.cellcomp.map(hull)
        return df

    # V1
    ref = add_ef(csvs["free_reference"].dropna(subset=["e1_eV"]))
    d = ref.Ef - ref.mp_Ef
    log(f"\nV1. the 53 MP reference structures, full relaxation: n {len(ref)}; largest displacement median {ref.max_disp_A.median():.3f} A, "
        f"p90 {q(ref.max_disp_A, 90):.3f}, max {ref.max_disp_A.max():.3f}; volume change median {ref.dvol_pct.median():+.2f} %, "
        f"p90 |{q(ref.dvol_pct.abs(), 90):.2f}| %, max |{ref.dvol_pct.abs().max():.2f}| %")
    log(f"    E_f(potential) - E_f(MP): mean {d.mean():+.4f}, MAE {d.abs().mean():.4f}, max |{d.abs().max():.4f}| eV/atom; "
        f"Spearman {spearmanr(ref.Ef, ref.mp_Ef).statistic:+.3f}")
    ce = ref[ref.cellcomp.str.contains("Ce")]
    log(f"    Ce-containing ({len(ce)}): MAE {(ce.Ef - ce.mp_Ef).abs().mean():.4f}, mean {(ce.Ef - ce.mp_Ef).mean():+.4f}; "
        f"without Ce ({len(ref) - len(ce)}): MAE {(ref[~ref.cellcomp.str.contains('Ce')].Ef - ref[~ref.cellcomp.str.contains('Ce')].mp_Ef).abs().mean():.4f}")
    log(f"    PASS criteria: displacement median < 0.05 A: {ref.max_disp_A.median() < 0.05}; volumes within 2 % (p90): {q(ref.dvol_pct.abs(), 90) < 2.0}; "
        f"E_f MAE <= 0.03: {d.abs().mean() <= 0.03}")
    worst = ref.reindex(d.abs().sort_values(ascending=False).index).head(5)
    for t in worst.itertuples():
        log(f"      worst: {t.id:28s} E_f {t.Ef:+.4f} vs MP {t.mp_Ef:+.4f}; disp {t.max_disp_A:.3f} A; dvol {t.dvol_pct:+.2f} %")

    # V2
    fx = add_ef(csvs["fixed_scope1"].dropna(subset=["e1_eV"]))
    sg = add_ef(csvs["single_dft120"].dropna(subset=["e1_eV"]))
    sg["rep_file"] = sg.id.str.replace("__dft", "", regex=False)
    fx2 = fx.merge(sg[["rep_file", "Ef"]].rename(columns={"Ef": "Ef_single_at_dft"}), left_on="id", right_on="rep_file", how="left", suffixes=("", "_sg"))
    dd = fx2.Ef - fx2.dft_round2_Ef
    ds = fx2.Ef_single_at_dft - fx2.dft_round2_Ef
    log(f"\nV2. the 120 at the fixed cell against DFT round 2: n {len(fx2)}")
    log(f"    E_f(potential, positions relaxed) - E_f(DFT): mean {dd.mean():+.4f}, MAE {dd.abs().mean():.4f}, Spearman {spearmanr(fx2.Ef, fx2.dft_round2_Ef).statistic:+.3f}")
    log(f"    E_f(potential, single point AT the DFT geometry) - E_f(DFT): mean {ds.mean():+.4f}, MAE {ds.abs().mean():.4f}, "
        f"Spearman {spearmanr(fx2.Ef_single_at_dft, fx2.dft_round2_Ef).statistic:+.3f}")
    fx2["grp"] = pd.cut(fx2.n_members, [0, 1, 9, 99, 1000], labels=["singleton", "2-9", "10-99", ">=100"])
    for k, g in fx2.groupby("grp", observed=True):
        log(f"    {str(k):9s} n {len(g):3d}: potential - screen median {(g.Ef - g.screen_Ef).median():+.3f}; DFT - screen median {(g.dft_round2_Ef - g.screen_Ef).median():+.3f}; "
            f"potential - DFT median {(g.Ef - g.dft_round2_Ef).median():+.3f}")
    # positions against the collaborator's
    if not a.no_match:
        rms = []
        for t in fx2.itertuples():
            try:
                s1 = Poscar.from_file(osp.join(rdir, t.relaxed_file), check_for_potcar=False, read_velocities=False).structure
                s2 = Poscar.from_file(osp.join(a.inputs, "dft120", t.id + "__dft.vasp"), check_for_potcar=False, read_velocities=False).structure
                dv = [s1.lattice.get_distance_and_image(x.frac_coords, y.frac_coords)[0] for x, y in zip(s1, s2)]
                rms.append(float(np.sqrt(np.mean(np.square(dv)))))
            except Exception:  # noqa: BLE001
                rms.append(np.nan)
        fx2["rms_vs_dft_positions_A"] = rms
        r = pd.Series(rms)
        log(f"    positions against the collaborator's relaxed positions, RMS per structure (A): median {r.median():.3f}, p90 {q(r.dropna(), 90):.3f}, max {r.max():.3f}")
    log(f"    PASS criteria: Spearman(fixed-cell E_f, DFT) > 0.9: {spearmanr(fx2.Ef, fx2.dft_round2_Ef).statistic > 0.9}; "
        f"gap pattern reproduced (>=100 near zero, singletons large): see the lines above")

    ref.to_csv(osp.join(a.out, f"pilot_{pot}_reference.csv"), index=False, lineterminator="\n")
    fx2.to_csv(osp.join(a.out, f"pilot_{pot}_scope1_fixed_vs_dft.csv"), index=False, lineterminator="\n")
    if csvs["free_scope1"] is None:
        log("\n  free_scope1 missing (2026-10-16: the MACE file sat on the unresponsive OST 106), sections V3 and P skipped")
        tables[pot] = dict(ref=ref, fx=fx2)
        continue

    # V3
    fr = add_ef(csvs["free_scope1"].dropna(subset=["e1_eV"]))
    ctrl = fr[fr.id.isin(CTRL_MP)].copy()
    ctrl["mp_Ef_ctrl"] = ctrl.id.map(lambda i: CTRL_MP[i][1])
    mpvol = man[man.set == "reference"].set_index("id").mp_vol
    ctrl["mp_vol_ctrl"] = ctrl.id.map(lambda i: mpvol.get(CTRL_MP[i][0]))
    log(f"\nV3. the nine controls, full relaxation from the generated cell: n {len(ctrl)}")
    for t in ctrl.sort_values("id").itertuples():
        log(f"    {t.id:24s} vol {t.vol0_per_atom:.3f} -> {t.vol1_per_atom:.3f} A^3/atom (MP {t.mp_vol_ctrl:.3f}, {100*(t.vol1_per_atom/t.mp_vol_ctrl-1):+.1f} %); "
            f"E_f gen {t.Ef0:+.4f} -> relaxed {t.Ef:+.4f} (MP {t.mp_Ef_ctrl:+.4f}, diff {t.Ef - t.mp_Ef_ctrl:+.4f}); released {t.released_per_atom:+.4f}; type kept {'' if a.no_match else ''}")
    dv = 100 * (ctrl.vol1_per_atom / ctrl.mp_vol_ctrl - 1)
    de = ctrl.Ef - ctrl.mp_Ef_ctrl
    log(f"    PASS criteria: volumes within 2 % of MP (all): {(dv.abs() < 2).all()} (max |{dv.abs().max():.1f}| %); "
        f"E_f within 0.03 of MP on average: {de.abs().mean() <= 0.03} (MAE {de.abs().mean():.4f}, mean {de.mean():+.4f})")
    log(f"    strain energy of the generated cells (E_f generated minus E_f relaxed): median {(ctrl.Ef0 - ctrl.Ef).median():+.4f}, max {(ctrl.Ef0 - ctrl.Ef).max():+.4f} eV/atom")

    # P
    fr["grp"] = pd.cut(fr.n_members, [0, 1, 9, 99, 1000], labels=["singleton", "2-9", "10-99", ">=100"])
    if not a.no_match:
        kept = []
        for t in fr.itertuples():
            try:
                s1 = Poscar.from_file(osp.join(rdir, t.relaxed_file), check_for_potcar=False, read_velocities=False).structure
                s0 = Poscar.from_file(osp.join(a.inputs, "scope1", t.id + ".vasp"), check_for_potcar=False, read_velocities=False).structure
                kept.append(bool(sm.fit(s0, s1)))
            except Exception:  # noqa: BLE001
                kept.append(None)
        fr["type_kept"] = kept
    log(f"\nP. the 897 representatives, full relaxation: n {len(fr)}; converged {int((fr.converged == True).sum())}; "
        f"released median {fr.released_per_atom.median():+.4f}, p10 {q(fr.released_per_atom, 10):+.4f} eV/atom; "
        f"displacement median {fr.max_disp_A.median():.2f}, p90 {q(fr.max_disp_A, 90):.2f} A; volume change median {fr.dvol_pct.median():+.1f} %, p10 {q(fr.dvol_pct, 10):+.1f}, p90 {q(fr.dvol_pct, 90):+.1f} %")
    log(f"    shortest contact < 2.2 A: before {int((fr.min_dist0_A < 2.2).sum())}, after {int((fr.min_dist1_A < 2.2).sum())}; "
        f"type kept: {int(fr.type_kept.sum()) if 'type_kept' in fr else '-'} of {int(fr.type_kept.notna().sum()) if 'type_kept' in fr else len(fr)} checked"
        f"{f' ({int(fr.type_kept.isna().sum())} relaxed files not available)' if 'type_kept' in fr else ''}")
    for k, g in fr.groupby("grp", observed=True):
        log(f"    {str(k):9s} n {len(g):3d}: released median {g.released_per_atom.median():+.3f}, p10 {q(g.released_per_atom, 10):+.3f}; disp median {g.max_disp_A.median():.2f} A; "
            f"dvol median {g.dvol_pct.median():+.1f} %; type kept {int(g.type_kept.sum()) if 'type_kept' in g else '-'}; "
            f"potential dE median {g.dE.median():+.3f}, within 0.10: {int((g.dE <= 0.10).sum())}, within 0.042: {int((g.dE <= 0.042).sum())}")
    log(f"    potential dE on the label hull, all 897: within 0.10 {int((fr.dE <= 0.10).sum())}, within 0.042 {int((fr.dE <= 0.042).sum())} "
        f"(the screen had all 897 within 0.10 and {int((fr.screen_dE <= 0.042).sum())} within 0.042)")
    f120 = fr[fr.N.notna()]
    if len(f120):
        log(f"    on the 120 with DFT: Spearman(potential dE after free relaxation, DFT fixed-cell dE) {spearmanr(f120.dE, f120.dft_round2_dE_labelhull).statistic:+.3f}; "
            f"Spearman(original screen dE, DFT dE) {spearmanr(f120.screen_dE, f120.dft_round2_dE_labelhull).statistic:+.3f}")
    tables[pot] = dict(ref=ref, fx=fx2, fr=fr)
    fr.to_csv(osp.join(a.out, f"pilot_{pot}_scope1_free.csv"), index=False, lineterminator="\n")

# R and F. the re-scored screen (ChemGNN on the relaxed geometry) against the original screen and against DFT round 2
GRP_BINS, GRP_LABELS = [0, 1, 9, 99, 1000], ["singleton", "2-9", "10-99", ">=100"]


def sp(x, y):
    """Spearman over the pairs where both values exist, and that count."""
    m = x.notna() & y.notna()
    return (spearmanr(x[m], y[m]).statistic if m.sum() > 2 else float("nan")), int(m.sum())


def rescore_section(pot, base, path, title):
    rs = pd.read_csv(path).rename(columns={"material_id": "id", "chemgnn_Ef": "screen_Ef_relaxed", "chemgnn_dE": "screen_dE_relaxed"})
    fr = base.merge(rs[["id", "screen_Ef_relaxed", "screen_dE_relaxed"]], on="id", how="left")
    have = fr.screen_dE_relaxed.notna()
    log("\n" + "=" * 100 + f"\n{title}: {int(have.sum())} of {len(fr)} structures re-scored"
        + ("" if have.all() else f" ({int((~have).sum())} relaxed files not available on 2026-10-16)"))
    ch = (fr.screen_dE_relaxed - fr.screen_dE).dropna()
    log(f"    change of the screen's dE on relaxation: median {ch.median():+.3f}, p10 {q(ch, 10):+.3f}, p90 {q(ch, 90):+.3f}")
    for k, g in fr[have].groupby("grp", observed=True):
        log(f"    {str(k):9s} n {len(g):3d}: re-scored dE median {g.screen_dE_relaxed.median():+.3f}; within 0.10: {int((g.screen_dE_relaxed <= 0.10).sum())} (was {len(g)}); "
            f"within 0.042: {int((g.screen_dE_relaxed <= 0.042).sum())} (was {int((g.screen_dE <= 0.042).sum())})")
    f120 = fr[fr.N.notna() & have & fr.dft_round2_dE_labelhull.notna()]
    far = f120[f120.dft_round2_dE_labelhull > 0.10]
    near = f120[f120.dft_round2_dE_labelhull <= 0.10]
    r_new, n_new = sp(f120.screen_dE_relaxed, f120.dft_round2_dE_labelhull)
    r_old, _ = sp(f120.screen_dE, f120.dft_round2_dE_labelhull)
    d_new = f120.screen_dE_relaxed - f120.dft_round2_dE_labelhull
    d_old = f120.screen_dE - f120.dft_round2_dE_labelhull
    log(f"    the {n_new} of the 120 with DFT and a re-scored value: Spearman(re-scored screen dE, DFT dE) {r_new:+.3f} (original screen {r_old:+.3f}); "
        f"re-scored minus DFT median {d_new.median():+.3f}, MAE {d_new.abs().mean():.3f} (original screen minus DFT median {d_old.median():+.3f}, MAE {d_old.abs().mean():.3f})")
    for k, g in f120.groupby("grp", observed=True):
        log(f"      {str(k):9s} n {len(g):3d}: re-scored minus DFT median {(g.screen_dE_relaxed - g.dft_round2_dE_labelhull).median():+.3f} "
            f"(original screen {(g.screen_dE - g.dft_round2_dE_labelhull).median():+.3f})")
    log(f"    structures DFT puts above 0.10: {len(far)}, of which the re-scored screen also puts above 0.10: {int((far.screen_dE_relaxed > 0.10).sum())} "
        f"(original screen: 0 by construction); DFT within 0.10: {len(near)}, of which the re-scored screen keeps within 0.10: {int((near.screen_dE_relaxed <= 0.10).sum())}")
    conv = f120[f120.n_members >= 100]
    cd = conv.screen_dE_relaxed - conv.screen_dE
    log(f"    converged groups among them ({len(conv)}): re-scored minus original screen dE median {cd.median():+.3f}, max |{cd.abs().max():.3f}|")
    log(f"    SUCCESS criteria: Spearman > 0.5: {r_new > 0.5}; at least half of the far-above structures now above 0.10: {(far.screen_dE_relaxed > 0.10).sum() >= 0.5 * len(far)}; "
        f"converged groups within the error bar: {cd.abs().median() <= 0.021}")
    return fr


for pair in a.rescore:
    pot, path = pair.split("=", 1)
    if pot not in tables:
        continue
    if "fr" in tables[pot]:
        base = tables[pot]["fr"]
    else:
        base = man[man.set == "scope1"][["id", "n_members", "screen_dE", "N"]].copy()
        base["dft_round2_dE_labelhull"] = base.id.map(dft_by_rep.dft_round2_dE_labelhull)
        base["grp"] = pd.cut(base.n_members, GRP_BINS, labels=GRP_LABELS)
        log(f"\n  ({pot}: the free-relaxation CSV is missing, so the re-scoring is read against the manifest alone)")
    fr = rescore_section(pot, base, path, f"R. the screen re-scored on the free relaxation of the 897 with {pot}")
    fr.to_csv(osp.join(a.out, f"pilot_{pot}_scope1_free_rescored.csv"), index=False, lineterminator="\n")

for pair in a.rescore_fixed:
    pot, path = pair.split("=", 1)
    if pot not in tables:
        continue
    fr = rescore_section(pot, tables[pot]["fx"], path, f"F. the screen re-scored on the fixed-cell relaxation of the 120 with {pot} (the cell of the DFT run)")
    fr.to_csv(osp.join(a.out, f"pilot_{pot}_scope1_fixed_rescored.csv"), index=False, lineterminator="\n")

# X. agreement between potentials
if len(tables) == 2:
    p1, p2 = a.potentials[:2]
    log("\n" + "=" * 100 + f"\nX. agreement between {p1} and {p2}")
    for name in ("ref", "fx", "fr"):
        if name not in tables[p1] or name not in tables[p2]:
            log(f"    {name:3s} not available for both potentials, skipped")
            continue
        m = tables[p1][name][["id", "Ef", "dvol_pct", "max_disp_A"]].merge(tables[p2][name][["id", "Ef", "dvol_pct", "max_disp_A"]], on="id", suffixes=(f"_{p1}", f"_{p2}"))
        d = m[f"Ef_{p1}"] - m[f"Ef_{p2}"]
        log(f"    {name:3s} n {len(m):3d}: E_f difference mean {d.mean():+.4f}, MAE {d.abs().mean():.4f}, Spearman {spearmanr(m[f'Ef_{p1}'], m[f'Ef_{p2}']).statistic:+.3f}; "
            f"volume change difference MAE {(m[f'dvol_pct_{p1}'] - m[f'dvol_pct_{p2}']).abs().mean():.2f} %")
log("\ndone")
fh.close()
