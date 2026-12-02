"""magsieve_pool_pass.py -- the MagSieve scoring pass (part 0d of the release, score_configurations_with_sdchemgnn.py)
for an EXTERNAL pool: the 1,314 MACE-relaxed group representatives of the batch (2026-10-22: SD-ChemGNN
and MagSieve make the shortlist). The release's pass is tied to the training run's dataset splits; this script
runs the same model, the same decoration code and the same proposer on the pool and writes the same three artifacts
the router and the selector read:
    phase0d_pool_meta.csv   row, material_id, truth_capped (0, unknown), pred_undec, sum_abs_m, sum_m, resid_fu,
                            z_fu, p_net0, p_partial, p_aligned, mode_label (-1, unknown), ordering_raw ('')
    phase0d_pool_h.npy      the pooled graph embedding of the undecorated pass (captured on mode_head, as the release does)
    phase0d_pool_cand.txt   one line per (structure, proposed arrangement): row material_id cand_idx cand_name exact
                            net_formal pred sum_abs_m sum_m resid_fu z_fu sc_frac   (the conditioned prediction of
                            every candidate the proposer builds from the crystal graph, scored in the 'oracle'
                            decoration mode with the formal magnitudes per species, no corruption, no co-flip)
plus pool_ids.csv (row, material_id, formula, atoms_per_fu, z_fu, n_atoms) and a log.
Checks: every structure's node order equals its POSCAR site order (the feature-row classes of x reproduce the species
sequence), and the undecorated predictions equal the driver's (score_mag_batch.py) to 1e-4.
The dataset is built by the driver's own function (release builder, 7 A cutoff, 50 Gaussians, 95 node features), the
model by the driver's loader (deployed no-R2 weights, md5 checked).
Usage: <ChemGNN env python> -B magsieve_pool_pass.py --score-root <root> --ids <ids csv> --out <dir>
       [--driver-csv <shard_000_mag.csv>] [--limit N] [--k 8] [--workers 1] [--batch-size 256]
"""
import argparse
import csv
import importlib.util
import io
import json
import os
import os.path as osp
import shutil
import sys
import time

import numpy as np

ROOT = "<path to the project tree>"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def load_driver():
    spec = importlib.util.spec_from_file_location("smb", ROOT + "/CIF_LLaMA/structure_generation/score_mag_batch.py")
    smb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smb)
    return smb


def ids_in_order(batch):
    return [str(x[0] if isinstance(x, (list, tuple)) else x) for x in batch.material_id]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score-root", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--driver-csv", default=None, help="the driver's predictions of the same structures, for the check")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--fim-first", default="release", choices=("release", "re_vs_tm"),
                    help="release: the proposer's own order of the ferrimagnetic candidates (alphabetical species splits); "
                         "re_vs_tm: the split with the rare earth antiparallel to every transition metal is moved to the front "
                         "of the family (the physical ferrimagnetic hypothesis of rare-earth transition-metal intermetallics, "
                         "whose 3d moments are parallel); the proposer is called with a large cap first so that the split exists")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(a.out, exist_ok=True)
    smb = load_driver()
    import torch
    torch.set_num_threads(max(1, a.workers))
    rd = smb.bootstrap(ROOT + "/for_github")
    weights = smb.check_weights(rd)
    model, dcfg = smb.load_model(weights)
    dcfg = dict(dcfg, coflip=False)                      # evaluation: the gauge co-flip is training-only
    from torch_geometric.loader import DataLoader
    from spin_decoration import decorate_batch, self_consistency
    import propose_spin_configurations as PROP
    from pymatgen.core import Structure
    log(f"torch {torch.__version__}; dcfg {dcfg}; K {a.k}")

    keep = smb.read_ids(a.ids)[0]
    recs, metas = smb.shard_records(osp.join(a.score_root, "shard_000", "raw", "generated_cifs.jsonl"), keep)
    if a.limit:
        recs, metas = recs[:a.limit], metas[:a.limit]
    log(f"records {len(recs)}")
    meta_by_id = {m["material_id"]: m for m in metas}
    species = {}
    for r in recs:
        st = Structure.from_str(r["poscar"], fmt="poscar")
        species[r["material_id"]] = [s.specie.symbol for s in st]
    tmp = osp.join(a.out, "tmp_ds")
    ds = smb.build_dataset(recs, tmp, a.workers)
    order = []
    for i in range(len(ds)):
        it = ds[i]
        mid = it.material_id if not isinstance(it.material_id, (list, tuple)) else it.material_id[0]
        order.append(str(mid))
    assert len(set(order)) == len(order) == len(recs), "dataset order broken"
    # node order check: the classes of identical feature rows must reproduce the POSCAR species sequence
    bad = 0
    for i, mid in enumerate(order):
        x = ds[i].x[:, :92].numpy()
        _, cls = np.unique(x, axis=0, return_inverse=True)
        sp = species[mid]
        first = {}
        want = [first.setdefault(s, len(first)) for s in sp]
        first2 = {}
        got = [first2.setdefault(int(c), len(first2)) for c in np.asarray(cls).reshape(-1)]
        if want != got or len(sp) != x.shape[0]:
            bad += 1
    log(f"node order vs POSCAR species sequence: {len(order) - bad} of {len(order)} structures agree" + (" -- MISMATCH" if bad else ""))
    if bad:
        sys.exit("STOP: node order does not follow the POSCAR site order; the proposer's signs would misalign")
    zmap = {m["material_id"]: float(m["z_fu"]) for m in metas}

    # ---- the undecorated pass with the embedding hook ----------------------------------------------------------------
    holder = {}
    handle = model.mode_head.register_forward_pre_hook(lambda m, args: holder.__setitem__("h", args[0].detach()))
    stats, H = {}, {}
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=a.batch_size, shuffle=False):
            ids = ids_in_order(batch)
            N, G = int(batch.x.size(0)), len(ids)
            batch.seed_sign = torch.zeros(N, dtype=torch.float32)
            batch.seed_fmag = torch.zeros(N, dtype=torch.float32)
            batch.seed_elig = torch.zeros(G, dtype=torch.int8)
            batch.z_fu = torch.tensor([zmap[m] for m in ids], dtype=torch.float32)
            data = decorate_batch(batch, "undecorated", dcfg, None)
            out = model.forward_b(data)
            h = holder["h"]
            assert h.size(0) == G, (h.shape, G)
            m_hat = out["m_hat"].reshape(-1)
            sum_abs = torch.zeros(G, dtype=m_hat.dtype).index_add(0, data.batch, m_hat.abs())
            probs = torch.softmax(out["mode_logits"], dim=1)
            for j, mid in enumerate(ids):
                stats[mid] = [float(out["y"][j]), float(sum_abs[j]), float(out["m_sum"][j]), float(out["r_hat"][j]), zmap[mid],
                              float(probs[j, 0]), float(probs[j, 1]), float(probs[j, 2])]
                H[mid] = h[j].cpu().numpy().astype(np.float32)
    handle.remove()
    log(f"undecorated pass: {len(stats)} structures; embedding dim {H[order[0]].shape[0]}")
    if a.driver_csv:
        drv = {r["material_id"]: float(r["y_fu"]) for r in csv.DictReader(io.open(a.driver_csv, encoding="utf-8", newline=""))}
        diff = max(abs(stats[m][0] - drv[m]) for m in order if m in drv)
        log(f"check against the driver's y_fu: {sum(1 for m in order if m in drv)} matched, max |diff| {diff:.2e}" + (" -- MISMATCH" if diff > 1e-4 else " OK"))
        if diff > 1e-4:
            sys.exit("STOP: the undecorated pass disagrees with the driver")

    # ---- the proposer -------------------------------------------------------------------------------------------------
    cand = {}
    TM = {"Co", "Fe", "Cu"}
    n_moved, n_absent = 0, 0
    for i, mid in enumerate(order):
        ei = ds[i].edge_index.numpy()
        if a.fim_first == "release":
            cand[mid] = PROP.propose(species[mid], ei, k_max=a.k)
            continue
        cl = PROP.propose(species[mid], ei, k_max=64)
        sp = np.array(species[mid])
        tm_sites = np.isin(sp, list(TM)); re_sites = sp == "Ce"
        pick = None
        for j, c in enumerate(cl):
            if not c["name"].startswith("species_split"):
                continue
            s = np.asarray(c["sign"], dtype=int)
            if re_sites.any() and tm_sites.any() and len(set(s[tm_sites].tolist())) == 1 and s[tm_sites][0] != 0 \
                    and len(set(s[re_sites].tolist())) == 1 and s[re_sites][0] == -s[tm_sites][0]:
                pick = j
                break
        if pick is not None:
            first_split = next(j for j, c in enumerate(cl) if c["name"].startswith("species_split"))
            if pick != first_split:
                c = cl.pop(pick); cl.insert(first_split, c); n_moved += 1
        else:
            n_absent += 1
        cand[mid] = cl[:a.k]
    if a.fim_first == "re_vs_tm":
        log(f"ferrimagnetic family reordered: the rare-earth-against-transition-metals split moved to the front for {n_moved} structures; "
            f"no such split (fewer than two magnetic species kinds) for {n_absent}")
    nc = np.array([len(cand[m]) for m in order])
    from collections import Counter
    fam = Counter(c["name"].split("_")[0] for m in order for c in cand[m])
    log(f"proposer: candidates per structure mean {nc.mean():.2f}, min {nc.min()}, max {nc.max()}, zero {int((nc == 0).sum())}; families {dict(fam)}")

    # ---- the decorated slots --------------------------------------------------------------------------------------------
    kmax = int(nc.max())
    fm = {m: PROP.formal_magnitudes(species[m]).astype(np.float32) for m in order}
    cpath = osp.join(a.out, "phase0d_pool_cand.txt")
    with io.open(cpath, "w", encoding="utf-8", newline="\n") as fp:
        fp.write("# row material_id cand_idx cand_name exact net_formal pred sum_abs_m sum_m resid_fu z_fu sc_frac\n")
        row_of = {m: i for i, m in enumerate(order)}
        for k in range(kmax):
            res = {}
            with torch.no_grad():
                for batch in DataLoader(ds, batch_size=a.batch_size, shuffle=False):
                    ids = ids_in_order(batch)
                    N, G = int(batch.x.size(0)), len(ids)
                    counts = torch.bincount(batch.batch, minlength=G).tolist()
                    sign = np.zeros(N, dtype=np.float32); fmag = np.zeros(N, dtype=np.float32); elig = np.zeros(G, dtype=np.int8)
                    lo = 0
                    for j, mid in enumerate(ids):
                        n = counts[j]
                        if k < len(cand[mid]):
                            s = cand[mid][k]["sign"]
                            assert len(s) == n, (mid, len(s), n)
                            sign[lo:lo + n] = s
                            elig[j] = 1
                        fmag[lo:lo + n] = fm[mid]
                        lo += n
                    batch.seed_sign = torch.from_numpy(sign)
                    batch.seed_fmag = torch.from_numpy(fmag)
                    batch.seed_elig = torch.from_numpy(elig)
                    batch.z_fu = torch.tensor([zmap[m] for m in ids], dtype=torch.float32)
                    data = decorate_batch(batch, "oracle", dcfg, None)
                    out = model.forward_b(data)
                    m_hat = out["m_hat"].reshape(-1)
                    sum_abs = torch.zeros(G, dtype=m_hat.dtype).index_add(0, data.batch, m_hat.abs())
                    sc, _ = self_consistency(m_hat, data, tiny=0.05)
                    for j, mid in enumerate(ids):
                        if k < len(cand[mid]):
                            res[mid] = (float(out["y"][j]), float(sum_abs[j]), float(out["m_sum"][j]), float(out["r_hat"][j]), zmap[mid], float(sc[j]))
            for mid in order:
                if k < len(cand[mid]):
                    c = cand[mid][k]
                    p = res[mid]
                    fp.write("%d %s %d %s %d %.4f %.6f %.6f %.6f %.6f %.1f %.6f\n" % (row_of[mid], mid, k, c["name"], int(c["exact"]), c["net_formal"],
                                                                                   p[0], p[1], p[2], p[3], p[4], p[5]))
            log(f"slot {k}: {len(res)} structures scored")

    # ---- the artifacts ----------------------------------------------------------------------------------------------------
    np.save(osp.join(a.out, "phase0d_pool_h.npy"), np.stack([H[m] for m in order]).astype(np.float32))
    with io.open(osp.join(a.out, "phase0d_pool_meta.csv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("row,material_id,truth_capped,pred_undec,sum_abs_m,sum_m,resid_fu,z_fu,p_net0,p_partial,p_aligned,mode_label,ordering_raw\n")
        for i, mid in enumerate(order):
            s = stats[mid]
            fh.write("%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.1f,%.6f,%.6f,%.6f,%d,%s\n" % (i, mid, 0.0, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], -1, ""))
    with io.open(osp.join(a.out, "pool_ids.csv"), "w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh); w.writerow(["row", "material_id", "formula", "atoms_per_fu", "z_fu", "n_atoms"])
        for i, mid in enumerate(order):
            m = meta_by_id[mid]
            w.writerow([i, mid, m["formula_pretty"], m["atoms_per_fu"], m["z_fu"], m["n_atoms"]])
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"wrote phase0d_pool_meta.csv ({len(order)} rows), phase0d_pool_h.npy, phase0d_pool_cand.txt, pool_ids.csv in {a.out}")


if __name__ == "__main__":
    main()
