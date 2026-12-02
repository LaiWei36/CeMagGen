"""aggregate_umlip_relax.py -- one table for the batch pre-relaxation (relax_batch_umlip.py): the 200 shard CSVs joined
with the valid-id list (formula, cell, the original screen's dE on the label hull), the batch manifest (family,
group), MACE's formation energy from the potential's own elemental references, and dE on the LABEL HULL (decided
2026-10-17: MP's scale is the reference for MACE's energies too).

Outputs in --out:
  umlip_relax_structures.csv.gz   one row per relaxed structure: material_id, shard, formula, cellcomp, cell_atoms,
                                  family, batch_group, is_holdout, screen_dE (ChemGNN, generated), the relaxation
                                  statistics, mace_Ef, labelhull_Ef, mace_dE, relaxed_file
  umlip_nearhull_ids.csv          material_id, shard, formula, cellcomp, cell_atoms, mace_dE, relaxed_file for the
                                  structures with mace_dE <= --window (the input of the regrouping and the magnetism screen)
  aggregate_umlip_relax_<date>.log  the summary (completeness, convergence, released energy, displacement, contacts,
                                  dE distributions by family and group, the holdout controls, ChemGNN vs MACE)
Usage (umlip env, from umlip_batch/):
  python aggregate_umlip_relax.py --relax-root ../batch2_score/umlip_relax --ids magscreen_valid_ids_2026-10-10.csv
      --manifest ../batch2_manifest.csv --elements ../umlip_pilot/results/mace/relax_mace_elements.csv
      --hull compositions_labelhull.data --out ../batch2_score/umlip_relax --date <date> [--window 0.10] [--pot mace]
"""
import argparse
import io
import os
import os.path as osp
import re
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
EL = re.compile(r"([A-Z][a-z]?)(\d*)")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--relax-root", required=True)
ap.add_argument("--ids", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--elements", required=True, help="relax_<pot>_elements.csv of the pilot (the potential's elemental references)")
ap.add_argument("--hull", required=True, help="compositions_labelhull.data")
ap.add_argument("--out", required=True)
ap.add_argument("--date", required=True)
ap.add_argument("--window", type=float, default=0.10)
ap.add_argument("--pot", default="mace")
ap.add_argument("--shards", type=int, default=200)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
fh = io.open(osp.join(a.out, f"aggregate_umlip_relax_{a.date}.log"), "w", encoding="utf-8", newline="\n")


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s)
    fh.write(s + "\n")


def counts_of(cellcomp):
    return {el: (int(n) if n else 1) for el, n in EL.findall(cellcomp)}


# inputs
ids = pd.read_csv(a.ids)
man = pd.read_csv(a.manifest, dtype=str)[["formula", "batch_group", "family"]].drop_duplicates("formula")
el = pd.read_csv(a.elements).set_index("id")
eref = {"Fe": el.loc["Fe_bcc", "e1_per_atom"], "Co": el.loc["Co_hcp", "e1_per_atom"], "Cu": el.loc["Cu_fcc", "e1_per_atom"],
        "Ce": el.loc["Ce_fcc", "e1_per_atom"]}
hull = {}
with io.open(a.hull, encoding="utf-8") as f:
    for line in f:
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3 and p[0].endswith("_hull"):
            hull[p[0][:-5]] = -float(p[2])
log(f"aggregate_umlip_relax.py {a.date}: potential {a.pot}; valid ids {len(ids):,}; manifest formulas {len(man):,}; hull compositions {len(hull):,}; "
    "elemental references " + ", ".join(f"{k} {v:+.4f}" for k, v in eref.items()))

# the shard tables
parts, missing = [], []
for k in range(a.shards):
    p = osp.join(a.relax_root, f"shard_{k:03d}", f"relax_{a.pot}_shard_{k:03d}.csv")
    if osp.exists(p):
        parts.append(pd.read_csv(p))
    else:
        missing.append(k)
rel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
log(f"shard tables found {len(parts)} of {a.shards}" + (f"; MISSING shards {missing}" if missing else "") + f"; rows {len(rel):,}; duplicate ids {int(rel.material_id.duplicated().sum())}")
rel = rel.drop_duplicates("material_id", keep="last")
d = ids.merge(rel.drop(columns=["shard", "formula", "cellcomp"], errors="ignore"), on="material_id", how="left", indicator=True)
if "n_atoms" in d and int((d.n_atoms.notna() & (d.n_atoms != d.cell_atoms)).sum()):
    log(f"WARNING: atom counts differ between the relaxation table and the id list for {int((d.n_atoms.notna() & (d.n_atoms != d.cell_atoms)).sum())} rows")
log(f"valid ids with a relaxation row: {int((d._merge == 'both').sum()):,} of {len(d):,}; rows with an error: {int(d.error.notna().sum()):,}")
d = d.drop(columns=["_merge"]).rename(columns={"dE": "screen_dE"})
d = d.merge(man, on="formula", how="left")

# formation energy and dE on the label hull
def ef(e1, cc, n):
    if pd.isna(e1):
        return np.nan
    c = counts_of(cc)
    return (e1 - sum(c[x] * eref[x] for x in c)) / n
d[f"{a.pot}_Ef"] = [ef(e1, cc, n) for e1, cc, n in zip(d.e1_eV, d.cellcomp, d.cell_atoms)]
d["labelhull_Ef"] = d.cellcomp.map(hull)
d[f"{a.pot}_dE"] = d[f"{a.pot}_Ef"] - d.labelhull_Ef
log(f"structures without a hull value: {int(d.labelhull_Ef.isna().sum())}")
ok = d[d[f"{a.pot}_dE"].notna()].copy()
dE = ok[f"{a.pot}_dE"]
out_cols = ["material_id", "shard", "formula", "cellcomp", "cell_atoms", "family", "batch_group", "is_holdout", "screen_dE", "n_atoms",
            "e0_eV", "e1_eV", "released_per_atom", "steps", "converged", "fmax_final", "vol0_per_atom", "vol1_per_atom", "dvol_pct",
            "max_disp_A", "min_dist0_A", "min_dist1_A", "time_s", f"{a.pot}_Ef", "labelhull_Ef", f"{a.pot}_dE", "relaxed_file", "error"]
d[[c for c in out_cols if c in d.columns]].to_csv(osp.join(a.out, "umlip_relax_structures.csv.gz"), index=False, lineterminator="\n")

# summary
log(f"\nrelaxation: converged {int((ok.converged == True).sum()):,} of {len(ok):,} ({100 * (ok.converged == True).mean():.1f} %); steps median {ok.steps.median():.0f}; "
    f"GPU time {ok.time_s.sum() / 3600:.1f} h; released median {ok.released_per_atom.median():+.3f}, p10 {ok.released_per_atom.quantile(.1):+.3f} eV/atom; "
    f"displacement median {ok.max_disp_A.median():.2f}, p90 {ok.max_disp_A.quantile(.9):.2f} A; volume change median {ok.dvol_pct.median():+.1f} %, p10 {ok.dvol_pct.quantile(.1):+.1f}, p90 {ok.dvol_pct.quantile(.9):+.1f} %; "
    f"contacts < 2.2 A before {int((ok.min_dist0_A < 2.2).sum()):,}, after {int((ok.min_dist1_A < 2.2).sum()):,}")
log(f"{a.pot} dE on the label hull: median {dE.median():+.3f}, p10 {dE.quantile(.1):+.3f}, p90 {dE.quantile(.9):+.3f}; <= 0 {int((dE <= 0).sum()):,}; "
    f"<= 0.042 {int((dE <= 0.042).sum()):,}; <= {a.window:.2f} {int((dE <= a.window).sum()):,} (the screen had {int((ok.screen_dE <= a.window).sum()):,} within {a.window:.2f})")
ch = ok[f"{a.pot}_dE"] - ok.screen_dE
log(f"{a.pot} relaxed dE minus the screen's generated dE: median {ch.median():+.3f}, p10 {ch.quantile(.1):+.3f}, p90 {ch.quantile(.9):+.3f}; Spearman "
    f"{ok[[f'{a.pot}_dE', 'screen_dE']].corr(method='spearman').iloc[0, 1]:+.3f}")
near_s, near_m = ok.screen_dE <= a.window, ok[f"{a.pot}_dE"] <= a.window
log(f"within {a.window:.2f}: screen only {int((near_s & ~near_m).sum()):,}, {a.pot} only {int((~near_s & near_m).sum()):,}, both {int((near_s & near_m).sum()):,}")
log("\nby family (valid structures; share within the window by the screen and by the potential):")
for fam, g in ok.groupby("family"):
    log(f"  {fam:8s} n {len(g):7,d}: {a.pot} dE median {g[f'{a.pot}_dE'].median():+.3f}; within {a.window:.2f}: screen {100 * (g.screen_dE <= a.window).mean():5.1f} %, {a.pot} {100 * (g[f'{a.pot}_dE'] <= a.window).mean():5.1f} %; "
        f"converged {100 * (g.converged == True).mean():5.1f} %; contacts < 2.2 A after {int((g.min_dist1_A < 2.2).sum()):,}")
log("by cell size:")
for lo, hi in ((4, 20), (21, 40), (41, 60), (61, 80), (81, 100), (101, 112)):
    g = ok[ok.cell_atoms.between(lo, hi)]
    if len(g):
        log(f"  {lo:3d}-{hi:3d} atoms n {len(g):7,d}: within {a.window:.2f} screen {100 * (g.screen_dE <= a.window).mean():5.1f} %, {a.pot} {100 * (g[f'{a.pot}_dE'] <= a.window).mean():5.1f} %; "
            f"released median {g.released_per_atom.median():+.3f}; converged {100 * (g.converged == True).mean():5.1f} %")
hold = ok[ok.is_holdout == True]
if len(hold):
    log("\nthe held-out phases (generated at every cell): median dE per cell, screen -> potential, members within the window:")
    for (f, cc), g in hold.groupby(["formula", "cellcomp"]):
        log(f"  {f:8s} {cc:12s} n {len(g):3d}: screen {g.screen_dE.median():+.3f} -> {a.pot} {g[f'{a.pot}_dE'].median():+.3f}; within {a.window:.2f}: {int((g.screen_dE <= a.window).sum()):3d} -> {int((g[f'{a.pot}_dE'] <= a.window).sum()):3d}; "
            f"released {g.released_per_atom.median():+.3f}; dvol {g.dvol_pct.median():+.1f} %")
near = ok[ok[f"{a.pot}_dE"] <= a.window][["material_id", "shard", "formula", "cellcomp", "cell_atoms", "family", "batch_group", "is_holdout", "screen_dE", f"{a.pot}_dE", "relaxed_file"]]
near.to_csv(osp.join(a.out, "umlip_nearhull_ids.csv"), index=False, lineterminator="\n")
log(f"\nnear-hull set ({a.pot} dE <= {a.window:.2f}): {len(near):,} structures of {near.formula.nunique():,} compositions -> umlip_nearhull_ids.csv")
log(f"wrote umlip_relax_structures.csv.gz ({len(d):,} rows)")
fh.close()
