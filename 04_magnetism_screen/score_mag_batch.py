#!/usr/bin/env python
"""score_mag_batch.py -- SD-ChemGNN predictions (undecorated mode) for the valid screened structures of
batch 2, with the deployed no-R2 weights (decided 2026-10-10; md5 8cf964791604314311298a893ca2f524).

One run scores a list of shards. Per shard it reads batch2_score/shard_NNN/raw/generated_cifs.jsonl, the
POSCAR records the energy chain scored (cif2jsonl.py on the repaired CIFs), keeps the material ids listed
for that shard in the valid-id file (the 167,823 structures valid on the four criteria), builds the crystal
graphs with the RELEASE builder (02_data_curation/build_crystal_graph_dataset.py of the companion repository: 7 A cutoff,
50 Gaussians, 95 node features = 92 CGCNN + 3 descriptors per element), runs the release model with the
three decoration channels at zero and writes <out-dir>/shard_NNN_mag.csv:
  material_id, shard, formula_pretty, cellcomp, n_atoms, z_fu, atoms_per_fu, volume_per_atom,
  y_fu (signed prediction, muB per formula unit), abs_y_fu, mu_per_atom (= |y| / atoms per formula unit),
  m_sum_cell (sum of the predicted site moments per cell), r_hat_fu (residual per formula unit), sum_abs_m
Z = atoms per cell / atoms of the reduced formula (the builder's z_formula), as in the training labels.
Resumable: a shard whose CSV already holds the expected number of rows is skipped. The temporary graph
dataset of a shard is deleted after scoring. The placeholder formation_energy_per_atom = 0.0 written into
the builder's input is NOT a label: the release builder refuses a record without a number and the model
never reads it.

Usage (cluster, structure_generation/, env crystal_LLaMA_new active):
  python score_mag_batch.py --release-dir sdchemgnn_release --score-root batch2_score \
      --ids batch2_score/magscreen/magscreen_valid_ids_2026-10-10.csv --out-dir batch2_score/magscreen \
      --shards 0-19 --workers 16
Smoke test on a login node (50 structures of shard 0, separate output folder):
  python score_mag_batch.py ... --shards 0 --max-structures 50 --out-dir batch2_score/magscreen/smoke
A local stub test (stub_test_score_mag.py, in the project's records) runs this
file unchanged on a fabricated shard and checks the predictions against the stage-1 table.
"""
import argparse
import csv
import hashlib
import json
import os
import os.path as osp
import shutil
import sys
import time

WEIGHTS_MD5 = "8cf964791604314311298a893ca2f524"
HYPER_NAME = "ChemGNN_magneticBS_Mfu_1791007250277097_hyper_parameters.json"
BASE_IN = 95
EDGE_DIM = 50
SEED_CH = 3
CUTOFF = 7.0
GAUSS = 50
COLS = ["material_id", "shard", "formula_pretty", "cellcomp", "n_atoms", "z_fu", "atoms_per_fu", "volume_per_atom",
        "y_fu", "abs_y_fu", "mu_per_atom", "m_sum_cell", "r_hat_fu", "sum_abs_m"]


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap(release_dir):
    release_dir = osp.abspath(release_dir)
    for sub in ("02_data_curation", "03_sdchemgnn"):
        p = osp.join(release_dir, sub)
        if not osp.isdir(p):
            sys.exit(f"STOP: {p} missing")
        if p not in sys.path:
            sys.path.insert(0, p)
    return release_dir


def check_weights(release_dir):
    trained = osp.join(release_dir, "03_sdchemgnn", "trained_model")
    weights = osp.join(trained, "best_model.pt")
    got = md5(weights)
    if got != WEIGHTS_MD5:
        sys.exit(f"STOP: {weights} has md5 {got}, expected {WEIGHTS_MD5} (the no-R2 deployed run)")
    hyper = json.load(open(osp.join(trained, HYPER_NAME)))
    for key, want in (("init_seed", 90211), ("split_seed", 23647), ("bs_select_mode", "undecorated"),
                      ("bs_arm", "seed_input"), ("base_in_channels", 95), ("seed_channels", 3),
                      ("label_manifest_md5", "f541151f8b")):
        if hyper.get(key) != want:
            sys.exit(f"STOP: hyper record {key} = {hyper.get(key)!r}, expected {want!r}")
    para = json.load(open(osp.join(trained, "best_model_para.json")))
    assert para["in_channels"] == 98 and para["edge_dim"] == 50, para
    log(f"weights {weights} md5 {got} OK")
    return weights


def load_model(weights):
    import torch
    from sdchemgnn_config import config_magnetic as cfg
    from sdchemgnn_model import make_model_bs, SEED_CHANNELS
    assert SEED_CHANNELS == SEED_CH
    model = make_model_bs(BASE_IN + SEED_CHANNELS, EDGE_DIM, cfg)
    sd = torch.load(weights, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    nparam = sum(p.numel() for p in model.parameters())
    assert nparam == 205349, nparam
    model.eval()
    dcfg = {"base_channels": BASE_IN, "p_undecorate": float(cfg.seed_p_undecorate),
            "p_site_mask": float(cfg.seed_p_site_mask), "p_promote": float(cfg.seed_p_promote),
            "fmag_scale": float(cfg.seed_fmag_scale), "coflip": bool(cfg.seed_coflip)}
    log(f"model loaded, {nparam:,} parameters, strict state dict")
    return model, dcfg


def parse_shards(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def read_ids(path):
    by_shard = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            by_shard.setdefault(int(row["shard"]), set()).add(row["material_id"])
    return by_shard


def shard_records(raw_path, keep):
    """The raw POSCAR records of one shard whose id is in keep; metadata from the POSCAR."""
    from pymatgen.core import Structure
    recs, metas, seen = [], [], set()
    with open(raw_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            mid_pos = line.find('"material_id"')
            if mid_pos < 0:
                continue
            d = json.loads(line)
            mid = d["material_id"]
            if mid not in keep or mid in seen:
                continue
            seen.add(mid)
            s = Structure.from_str(d["poscar"], fmt="poscar")
            comp = s.composition
            red, factor = comp.get_reduced_composition_and_factor()
            z = float(round(factor))
            n = len(s)
            recs.append({"material_id": mid, "formula_pretty": d.get("formula_pretty") or comp.reduced_formula,
                         "poscar": d["poscar"], "formation_energy_per_atom": 0.0,
                         "total_magnetization_normalized_formula_units": None, "total_magnetization": None})
            metas.append({"material_id": mid, "formula_pretty": d.get("formula_pretty") or comp.reduced_formula,
                          "cellcomp": mid.split("_sample")[0], "n_atoms": n, "z_fu": z, "atoms_per_fu": n / z,
                          "volume_per_atom": s.volume / n})
    return recs, metas


def build_dataset(records, root, workers):
    from build_crystal_graph_dataset import MPDataset
    if osp.exists(root):
        shutil.rmtree(root)
    os.makedirs(root)
    jsonl = osp.join(root, "input.jsonl")
    with open(jsonl, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    ds = MPDataset(root=root, jsonl_path=jsonl, cutoff=CUTOFF, num_workers=max(1, workers), batch_size=100,
                   edge_gaussians=GAUSS, node_feature_mode="cgcnn")
    store = getattr(ds, "_data", None)
    if store is None:
        store = ds.data
    ids = [str(x[0] if isinstance(x, (list, tuple)) else x) for x in store.material_id]
    if len(ids) != len(records):
        got = set(ids)
        missing = [r["material_id"] for r in records if r["material_id"] not in got]
        raise RuntimeError(f"builder kept {len(ids)} of {len(records)} records; first missing {missing[:5]}")
    d0 = ds[0]
    assert int(d0.x.size(1)) == BASE_IN and int(d0.edge_attr.size(1)) == EDGE_DIM, (d0.x.size(1), d0.edge_attr.size(1))
    return ds


def score(ds, zmap, model, dcfg, batch_size):
    import torch
    from torch_geometric.loader import DataLoader
    from spin_decoration import decorate_batch
    rows = {}
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
            ids = [str(x[0] if isinstance(x, (list, tuple)) else x) for x in batch.material_id]
            N = int(batch.x.size(0))
            G = len(ids)
            batch.seed_sign = torch.zeros(N, dtype=torch.float32)
            batch.seed_fmag = torch.zeros(N, dtype=torch.float32)
            batch.seed_elig = torch.zeros(G, dtype=torch.int8)
            batch.z_fu = torch.tensor([float(zmap[i]) for i in ids], dtype=torch.float32)
            data = decorate_batch(batch, "undecorated", dcfg, None)
            assert int(data.x.size(1)) == BASE_IN + SEED_CH and bool((data.x[:, BASE_IN:] == 0).all())
            out = model.forward_b(data)
            m_hat = out["m_hat"].reshape(-1)
            sum_abs = torch.zeros(G, dtype=m_hat.dtype).index_add(0, data.batch, m_hat.abs())
            for j, mid in enumerate(ids):
                rows[mid] = {"y_fu": float(out["y"][j]), "m_sum_cell": float(out["m_sum"][j]),
                             "r_hat_fu": float(out["r_hat"][j]), "sum_abs_m": float(sum_abs[j])}
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release-dir", required=True)
    ap.add_argument("--score-root", required=True, help="batch2_score (holds shard_NNN/raw/generated_cifs.jsonl)")
    ap.add_argument("--ids", required=True, help="CSV with material_id and shard of the structures to score")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shards", required=True, help="e.g. 0-19 or 3,7,11")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-structures", type=int, default=0, help="smoke test: score only the first N ids of each shard")
    ap.add_argument("--raw-name", default="raw/generated_cifs.jsonl")
    a = ap.parse_args()
    try:                                     # the release builder prints a non-ASCII arrow; Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    import torch
    torch.set_num_threads(max(1, a.workers))
    release_dir = bootstrap(a.release_dir)
    weights = check_weights(release_dir)
    import torch_geometric
    import pymatgen.core
    log(f"torch {torch.__version__}, torch_geometric {torch_geometric.__version__}, pymatgen {pymatgen.core.__version__}, "
        f"threads {torch.get_num_threads()}, workers {a.workers}")
    model, dcfg = load_model(weights)
    by_shard = read_ids(a.ids)
    os.makedirs(a.out_dir, exist_ok=True)
    tmp_root = osp.join(a.out_dir, "tmp")
    shards = parse_shards(a.shards)
    log(f"ids file {a.ids}: {sum(len(v) for v in by_shard.values()):,} ids in {len(by_shard)} shards; this run: shards {shards[0]}-{shards[-1]} ({len(shards)})")
    done = []
    for k in shards:
        tag = f"{k:03d}"
        keep = by_shard.get(k, set())
        if a.max_structures:
            keep = set(sorted(keep)[: a.max_structures])
        out_csv = osp.join(a.out_dir, f"shard_{tag}_mag.csv")
        if not keep:
            log(f"shard {tag}: no ids listed, skipped")
            continue
        if osp.exists(out_csv):
            with open(out_csv, newline="") as fh:
                n_have = sum(1 for _ in fh) - 1
            if n_have == len(keep):
                log(f"shard {tag}: {n_have} rows already present, skipped")
                done.append(tag)
                continue
            log(f"shard {tag}: {n_have} rows present, expected {len(keep)}; redoing")
        t0 = time.time()
        raw = osp.join(a.score_root, f"shard_{tag}", a.raw_name)
        if not osp.exists(raw):
            sys.exit(f"STOP: {raw} missing")
        recs, metas = shard_records(raw, keep)
        if len(recs) != len(keep):
            got = {r["material_id"] for r in recs}
            sys.exit(f"STOP: shard {tag}: {len(recs)} of {len(keep)} listed ids found in {raw}; first missing {sorted(keep - got)[:5]}")
        padded = False
        if len(recs) == 1:                       # PyG's collate needs two or more graphs
            dup = dict(recs[0]); dup["material_id"] = "__pad__"
            recs.append(dup); padded = True
        ds = build_dataset(recs, osp.join(tmp_root, f"shard_{tag}"), a.workers)
        zmap = {m["material_id"]: m["z_fu"] for m in metas}
        if padded:
            zmap["__pad__"] = metas[0]["z_fu"]
        preds = score(ds, zmap, model, dcfg, a.batch_size)
        with open(out_csv + ".part", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            for m in metas:
                p = preds[m["material_id"]]
                y = p["y_fu"]
                w.writerow({"material_id": m["material_id"], "shard": k, "formula_pretty": m["formula_pretty"],
                            "cellcomp": m["cellcomp"], "n_atoms": m["n_atoms"], "z_fu": m["z_fu"],
                            "atoms_per_fu": round(m["atoms_per_fu"], 6), "volume_per_atom": round(m["volume_per_atom"], 6),
                            "y_fu": round(y, 6), "abs_y_fu": round(abs(y), 6), "mu_per_atom": round(abs(y) / m["atoms_per_fu"], 6),
                            "m_sum_cell": round(p["m_sum_cell"], 6), "r_hat_fu": round(p["r_hat_fu"], 6),
                            "sum_abs_m": round(p["sum_abs_m"], 6)})
        os.replace(out_csv + ".part", out_csv)
        shutil.rmtree(osp.join(tmp_root, f"shard_{tag}"), ignore_errors=True)
        done.append(tag)
        log(f"shard {tag}: {len(metas)} structures scored in {time.time() - t0:.0f} s -> {out_csv}")
    with open(osp.join(a.out_dir, f"run_record_shards_{shards[0]:03d}_{shards[-1]:03d}.json"), "w") as fh:
        json.dump({"weights_md5": WEIGHTS_MD5, "release_dir": release_dir, "ids": a.ids, "shards": shards, "done": done,
                   "torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
                   "pymatgen": pymatgen.core.__version__, "max_structures": a.max_structures,
                   "finished": time.strftime("%F %T")}, fh, indent=1)
    log(f"done: {len(done)} of {len(shards)} shards")


if __name__ == "__main__":
    main()
