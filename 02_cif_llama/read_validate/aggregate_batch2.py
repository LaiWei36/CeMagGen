"""aggregate_batch2.py -- join the batch-2 scoring outputs into per-structure, per-cell
and per-composition tables, with rates per size bin and per family (pandas only).

Run on a login node from structure_generation/ (env crystal_LLaMA_new):
    python aggregate_batch2.py                      # defaults below
    python aggregate_batch2.py --score-root batch2_score --manifest batch2_manifest.csv --out batch2_score

Re-derive every table from an existing per-structure table with a DIFFERENT hull
(local, no shard files needed):
    python aggregate_batch2.py --from-structures batch2_score/gga_ggau/batch2_structures.csv.gz \
        --hull batch2_score/hull/compositions_labelhull.data --out batch2_score

Inputs, per shard batch2_score/shard_NNN/ (written by score_batch2.sh):
    repaired/<F>_repair_report.csv      one row per INPUT record (the denominators)
    verdicts/<F>_verdicts.csv           is_valid_paper verdict per repaired record
    raw/stoichiometry_check_log.txt     ids dropped by cif2jsonl's composition gate
    logs/a_cif2jsonl.log                seen / written / skipped counts per shard
    predictions/prediction_results.data material_id, predicted E_f (eV/atom)
plus batch2_manifest.csv (formula, group, family, formula_atoms, conv_cells, shard)
and a hull file (deltaE_ref.py or hull_from_labels.py over one placeholder row per
cell composition with E_f = 0, so its third column is MINUS the hull formation
energy at that composition; per structure dE = E_f + that column).

Outputs in --out:
    batch2_structures.csv.gz   one row per structure (2.34 M): identity, cell, flags,
                               verdict, screen status, E_f, dE
    batch2_cells.csv           one row per prompt cell (formula x cell composition)
    batch2_compositions.csv    one row per composition (2,772)
    batch2_rates_by_bin.csv    resolved / screened / valid rates per cell-size bin
    batch2_rates_by_family.csv the same per family, per group and per element count
    batch2_shard_drops.csv     cif2jsonl counts per shard, from its logs (shard mode only)
Conventions: denominators are the repair-report rows; the minimum dE of
a cell is reported only as `dE_min_artifact`, never as a ranking key; the seven
holdout phases are flagged `is_holdout` and are recovery controls, never novel.
"""
import argparse
import glob
import gzip
import os
import re
import sys

import numpy as np
import pandas as pd

HOLDOUTS = {"CeCo5", "Ce2Co17", "CeCo3", "Ce2Co7", "CeCo2", "CeFe2", "Ce2Fe17"}
BINS = [(4, 20), (21, 40), (41, 60), (61, 80), (81, 100), (101, 112)]
EL = re.compile(r"([A-Z][a-z]?)(\d*)")
INT_COLS = ["n", "n_resolved", "n_screened", "n_valid", "n_valid_screened"]
STRUCT_COLS = ["material_id", "shard", "formula", "cellcomp", "cell_atoms", "Z", "size_bin", "group", "family",
               "n_elements", "is_holdout", "is_conv_cell", "space_group", "resolved", "n_sites", "declared_total",
               "obtained_total", "max_displacement_ang", "min_interatomic_ang", "verdict", "bond_length_score",
               "valid", "screen_status", "screened", "E_f", "hull_minus_Ef", "dE"]


def cell_atoms_of(cellcomp):
    return sum(int(n) if n else 1 for _, n in EL.findall(cellcomp))


def size_bin(a):
    for lo, hi in BINS:
        if lo <= a <= hi:
            return f"{lo:03d}-{hi:03d}"
    return "other"


def read_predictions(path):
    ids, efs = [], []
    with open(path) as fh:
        for line in fh:
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 2 and p[0]:
                ids.append(p[0])
                efs.append(float(p[1]))
    return pd.DataFrame({"material_id": ids, "E_f": efs})


def read_stoich_ids(path):
    ids = set()
    if os.path.isfile(path):
        with open(path) as fh:
            for line in fh:
                if line.startswith("#") or "|" not in line:
                    continue
                ids.add(line.split("|", 1)[0].strip())
    return ids


def read_cif2jsonl_log(path):
    d = {"cifs_seen": np.nan, "records_written": np.nan, "skipped": np.nan,
         "stoichiometry_mismatch": 0, "parse_error": 0}
    if not os.path.isfile(path):
        return d
    txt = open(path).read()
    for key, pat in (("cifs_seen", r"CIFs seen\s*:\s*(\d+)"), ("records_written", r"records written:\s*(\d+)"),
                     ("skipped", r"skipped\s*:\s*(\d+)")):
        m = re.search(pat, txt)
        if m:
            d[key] = int(m.group(1))
    for m in re.finditer(r"^\s+(\d+)\s+(\w+)\s*$", txt, flags=re.M):
        d[m.group(2)] = int(m.group(1))
    return d


def read_hull(path):
    hull, n = {}, 0
    with open(path) as fh:
        for line in fh:
            p = [x.strip() for x in line.replace(",", " ").split()]
            if len(p) >= 3:
                hull[p[0].rsplit("_", 1)[0]] = float(p[2])   # minus the hull E_f at this composition
                n += 1
    print(f"hull rows with a third column: {n}  ({path})")
    return hull


def load_manifest(path):
    man = pd.read_csv(path, dtype=str, keep_default_na=False)
    man["formula_atoms"] = man["formula_atoms"].astype(int)
    man["n_elements"] = man["n_elements"].astype(int)
    man["conv_set"] = man["conv_cells"].apply(lambda s: {int(x) for x in s.split()} if s.strip() else set())
    man["group"] = man["batch_group"].str[0]          # A or B
    man["is_holdout"] = man["formula"].isin(HOLDOUTS)
    return man


def intify(df):
    for c in INT_COLS:
        if c in df.columns:
            df[c] = df[c].astype(int)
    return df


def rates(g):
    n = len(g)
    return pd.Series({
        "n": n,
        "n_resolved": int(g["resolved"].sum()),
        "n_screened": int(g["screened"].sum()),
        "n_valid": int(g["valid"].sum()),
        "n_valid_screened": int((g["valid"] & g["screened"]).sum()),
        "resolved_pct": 100.0 * g["resolved"].mean() if n else np.nan,
        "screened_pct": 100.0 * g["screened"].mean() if n else np.nan,
        "valid_pct": 100.0 * g["valid"].mean() if n else np.nan,
    })


def de_stats(g, prefix, mask):
    x = g.loc[mask, "dE"].dropna().to_numpy()
    if len(x) == 0:
        return {f"{prefix}_n": 0, f"{prefix}_median": np.nan, f"{prefix}_p10": np.nan,
                f"{prefix}_p25": np.nan, f"{prefix}_mean": np.nan, f"{prefix}_min_artifact": np.nan}
    return {f"{prefix}_n": len(x), f"{prefix}_median": float(np.median(x)),
            f"{prefix}_p10": float(np.percentile(x, 10)), f"{prefix}_p25": float(np.percentile(x, 25)),
            f"{prefix}_mean": float(x.mean()), f"{prefix}_min_artifact": float(x.min())}


def build_structures(root, man, hull, shards=None):
    """Shard mode: read every shard folder and assemble the per-structure table."""
    man_by_f = man.set_index("formula")
    shard_dirs = sorted(glob.glob(os.path.join(root, "shard_[0-9][0-9][0-9]")))
    if shards:
        want = {f"shard_{int(k):03d}" for k in shards.split(",")}
        shard_dirs = [d for d in shard_dirs if os.path.basename(d) in want]
    print(f"shards: {len(shard_dirs)}")
    reps, verds, preds, drops = [], [], [], []
    stoich_ids = set()
    for d in shard_dirs:
        sid = int(os.path.basename(d)[-3:])
        for f in sorted(glob.glob(os.path.join(d, "repaired", "*_repair_report.csv"))):
            F = os.path.basename(f)[: -len("_repair_report.csv")]
            r = pd.read_csv(f, usecols=["material_id", "space_group", "resolved", "n_sites", "declared_total",
                                        "obtained_total", "max_displacement_ang", "min_interatomic_ang"],
                            dtype={"material_id": str, "space_group": str})
            r["formula"] = F
            r["shard"] = sid
            reps.append(r)
        for f in sorted(glob.glob(os.path.join(d, "verdicts", "*_verdicts.csv"))):
            verds.append(pd.read_csv(f, dtype={"material_id": str, "reason": str}))
        p = os.path.join(d, "predictions", "prediction_results.data")
        if os.path.isfile(p):
            preds.append(read_predictions(p))
        stoich_ids |= read_stoich_ids(os.path.join(d, "raw", "stoichiometry_check_log.txt"))
        dd = read_cif2jsonl_log(os.path.join(d, "logs", "a_cif2jsonl.log"))
        dd["shard"] = sid
        drops.append(dd)
    rep = pd.concat(reps, ignore_index=True)
    ver = pd.concat(verds, ignore_index=True).drop_duplicates("material_id")
    pred = pd.concat(preds, ignore_index=True).drop_duplicates("material_id")
    print(f"repair rows {len(rep):,} | verdict rows {len(ver):,} | predictions {len(pred):,} | stoichiometry drops {len(stoich_ids):,}")

    s = rep
    s["resolved"] = s["resolved"].astype(str).str.lower().eq("true")
    s = s.merge(ver, on="material_id", how="left").merge(pred, on="material_id", how="left")
    s["cellcomp"] = s["material_id"].str.rsplit("_sample_", n=1).str[0]
    s["cell_atoms"] = s["cellcomp"].map(cell_atoms_of)
    s["formula_atoms"] = s["formula"].map(man_by_f["formula_atoms"])
    s["Z"] = (s["cell_atoms"] / s["formula_atoms"]).round().astype(int)
    s["size_bin"] = s["cell_atoms"].map(size_bin)
    s["group"] = s["formula"].map(man_by_f["group"])
    s["family"] = s["formula"].map(man_by_f["family"])
    s["n_elements"] = s["formula"].map(man_by_f["n_elements"])
    s["is_holdout"] = s["formula"].map(man_by_f["is_holdout"])
    conv = man_by_f["conv_set"]
    s["is_conv_cell"] = [c in conv[f] for f, c in zip(s["formula"], s["cell_atoms"])]
    s["verdict"] = s["reason"].fillna("not_repaired")
    s["valid"] = s["verdict"].eq("valid")
    s["screened"] = s["E_f"].notna()
    s["screen_status"] = np.where(~s["resolved"], "unresolved",
                          np.where(s["screened"], "screened",
                          np.where(s["material_id"].isin(stoich_ids), "stoichiometry_mismatch", "parse_error")))
    s = apply_hull(s, hull)
    return s[STRUCT_COLS], pd.DataFrame(drops)


def apply_hull(s, hull):
    s["hull_minus_Ef"] = s["cellcomp"].map(hull)
    s["dE"] = s["E_f"] + s["hull_minus_Ef"]
    missing = int((s["screened"] & s["hull_minus_Ef"].isna()).sum())
    print(f"screened structures without a hull value: {missing}")
    return s


def summarize(s, man, out, drops=None):
    """Write the structures table and every summary table derived from it."""
    man_by_f = man.set_index("formula")
    with gzip.open(os.path.join(out, "batch2_structures.csv.gz"), "wt", newline="") as fh:
        s.to_csv(fh, index=False)
    print(f"wrote batch2_structures.csv.gz ({len(s):,} rows)")

    # ---- per cell
    rows = []
    for (F, cc), g in s.groupby(["formula", "cellcomp"], sort=True):
        r = {"formula": F, "cellcomp": cc, "cell_atoms": int(g["cell_atoms"].iloc[0]), "Z": int(g["Z"].iloc[0]),
             "size_bin": g["size_bin"].iloc[0], "group": g["group"].iloc[0], "family": g["family"].iloc[0],
             "n_elements": int(g["n_elements"].iloc[0]), "is_holdout": bool(g["is_holdout"].iloc[0]),
             "is_conv_cell": bool(g["is_conv_cell"].iloc[0]), "shard": int(g["shard"].iloc[0]),
             "hull_minus_Ef": g["hull_minus_Ef"].iloc[0]}
        r.update(rates(g).to_dict())
        r.update(de_stats(g, "dE_screened", g["screened"]))
        r.update(de_stats(g, "dE_valid", g["valid"] & g["screened"]))
        rows.append(r)
    cells = intify(pd.DataFrame(rows))
    exp = sum(len(m["cell_atoms"].split()) for _, m in man.iterrows())
    print(f"prompt cells in manifest {exp:,}; with any input record {len(cells):,}; "
          f"with a screened structure {int((cells['n_screened'] > 0).sum()):,}; "
          f"with a valid screened structure {int((cells['dE_valid_n'] > 0).sum()):,}")
    cells.to_csv(os.path.join(out, "batch2_cells.csv"), index=False)

    # ---- per composition
    comp_rows = []
    for F, g in s.groupby("formula", sort=True):
        m = man_by_f.loc[F]
        r = {"formula": F, "group": m["group"], "family": m["family"], "n_elements": int(m["n_elements"]),
             "formula_atoms": int(m["formula_atoms"]), "is_holdout": bool(m["is_holdout"]),
             "n_cells": int(g["cellcomp"].nunique()), "n_conv_cells": len(m["conv_set"]), "shard": int(m["shard"])}
        r.update(rates(g).to_dict())
        r.update(de_stats(g, "dE_screened_all_cells", g["screened"]))
        r.update(de_stats(g, "dE_valid_all_cells", g["valid"] & g["screened"]))
        cg = cells[cells["formula"] == F]
        cv = cg[cg["dE_valid_n"] > 0]
        if len(cv):
            b = cv.loc[cv["dE_valid_median"].idxmin()]
            r.update({"best_cell_by_valid_median_atoms": int(b["cell_atoms"]), "best_cell_valid_n": int(b["dE_valid_n"]),
                      "best_cell_valid_median_dE": float(b["dE_valid_median"]), "best_cell_valid_p10_dE": float(b["dE_valid_p10"]),
                      "best_cell_is_conv": bool(b["is_conv_cell"])})
        else:
            r.update({"best_cell_by_valid_median_atoms": np.nan, "best_cell_valid_n": 0, "best_cell_valid_median_dE": np.nan,
                      "best_cell_valid_p10_dE": np.nan, "best_cell_is_conv": False})
        cc = cg[cg["is_conv_cell"] & (cg["dE_valid_n"] > 0)]
        r["conv_cells_with_valid"] = int(len(cc))
        r["conv_cell_valid_median_dE_best"] = float(cc["dE_valid_median"].min()) if len(cc) else np.nan
        comp_rows.append(r)
    comps = intify(pd.DataFrame(comp_rows))
    comps.to_csv(os.path.join(out, "batch2_compositions.csv"), index=False)

    # ---- rates by bin / family / group / element count
    by_bin = intify(s.groupby("size_bin").apply(rates).reset_index())
    by_bin["cells"] = s.groupby("size_bin")["cellcomp"].nunique().values
    by_bin.to_csv(os.path.join(out, "batch2_rates_by_bin.csv"), index=False)
    fam_parts = []
    for key in ("family", "group", "n_elements"):
        t = s.groupby(key).apply(rates).reset_index().rename(columns={key: "value"})
        t.insert(0, "key", key)
        t["compositions"] = s.groupby(key)["formula"].nunique().values
        fam_parts.append(t)
    t = s[s["is_holdout"]].groupby("formula").apply(rates).reset_index().rename(columns={"formula": "value"})
    t.insert(0, "key", "holdout")
    t["compositions"] = 1
    fam_parts.append(t)
    by_fam = intify(pd.concat(fam_parts, ignore_index=True))
    by_fam.to_csv(os.path.join(out, "batch2_rates_by_family.csv"), index=False)
    if drops is not None:
        drops.to_csv(os.path.join(out, "batch2_shard_drops.csv"), index=False)

    # ---- console report
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\n== rates by cell-size bin ==")
    print(by_bin[["size_bin", "cells", "n", "resolved_pct", "screened_pct", "valid_pct"]].round(1).to_string(index=False))
    print("\n== rates by family / group / element count / holdout ==")
    print(by_fam[["key", "value", "compositions", "n", "resolved_pct", "screened_pct", "valid_pct"]].round(1).to_string(index=False))
    print("\n== screen status over all structures ==")
    print(s["screen_status"].value_counts().to_string())
    print("\n== verdicts over repaired structures ==")
    print(s.loc[s["resolved"], "verdict"].value_counts().to_string())
    print("\n== holdout controls at their conventional cells (valid & screened structures) ==")
    hc = cells[cells["is_holdout"] & cells["is_conv_cell"]][
        ["formula", "cell_atoms", "n", "n_valid_screened", "dE_valid_median", "dE_valid_p10", "dE_valid_min_artifact"]]
    print(hc.round(4).to_string(index=False) if len(hc) else "(none)")
    vs = s["valid"] & s["screened"]
    print(f"\n== dE over all valid screened structures: n {int(vs.sum()):,}, median {s.loc[vs, 'dE'].median():.4f}, "
          f"p10 {s.loc[vs, 'dE'].quantile(0.10):.4f} eV/atom")
    print("wrote the tables in", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score-root", default="batch2_score")
    ap.add_argument("--manifest", default="batch2_manifest.csv")
    ap.add_argument("--hull", default=None, help="default <score-root>/hull/compositions.data")
    ap.add_argument("--out", default=None, help="default <score-root>")
    ap.add_argument("--shards", default=None, help="comma list of shard ids to read (default: all present)")
    ap.add_argument("--from-structures", default=None,
                    help="an existing batch2_structures.csv.gz: re-derive every table from it with --hull")
    a = ap.parse_args()
    root = a.score_root
    out = a.out or root
    hull_path = a.hull or os.path.join(root, "hull", "compositions.data")
    os.makedirs(out, exist_ok=True)

    man = load_manifest(a.manifest)
    hull = read_hull(hull_path)
    if a.from_structures:
        s = pd.read_csv(a.from_structures, dtype={"material_id": str, "cellcomp": str, "space_group": str, "verdict": str})
        print(f"loaded {len(s):,} structures from {a.from_structures}")
        s = apply_hull(s, hull)[STRUCT_COLS]
        drops = None
    else:
        s, drops = build_structures(root, man, hull, a.shards)
    summarize(s, man, out, drops)
    return 0


if __name__ == "__main__":
    sys.exit(main())
