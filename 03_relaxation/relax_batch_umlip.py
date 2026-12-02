"""relax_batch_umlip.py -- full relaxation (cell and positions) of the valid structures of one batch-2 shard with a
universal machine-learned potential (the pre-relaxation stage, the plan of 2026-10-17: MACE-MPA-0 on all
167,823 valid structures, one rule).

Per shard NNN it reads batch2_score/shard_NNN/raw/generated_cifs.jsonl (the POSCAR records the energy chain scored),
keeps the material ids listed for that shard in the valid-id file (magscreen_valid_ids_2026-10-10.csv: the 167,823
structures valid on the four criteria), relaxes each one with FIRE under the FrechetCellFilter (fmax 0.02 eV/A, at
most --max-steps steps, maxstep 0.1 A), and writes
  <out>/shard_NNN/relax_<pot>_shard_NNN.csv   one row per structure: energies before and after (eV, the potential's
                                               scale), released energy per atom, steps, converged, final fmax, volumes
                                               before and after, largest displacement, shortest contact before and
                                               after, wall time, the relaxed file, any error
  <out>/shard_NNN/relaxed/<material_id>.vasp   the relaxed structure (direct coordinates)
Resumable: ids already in the shard's CSV are skipped. The formation energy is computed afterwards (aggregation) from
the potential's elemental references (the pilot's relax_<pot>_elements.csv), on the label hull.

Potentials: mace (mace-torch, medium-mpa-0, float64), orb (orb-models), lj (ASE Lennard-Jones, stub test only).
Usage (umlip env):
  python relax_batch_umlip.py --potential mace --score-root ../batch2_score --ids magscreen_valid_ids_2026-10-10.csv
         --shard 0 --out ../batch2_score/umlip_relax [--limit 5 --device cpu]   (smoke test on a login node)
"""
import argparse
import csv
import io
import json
import os
import os.path as osp
import sys
import time
import traceback

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
FIELDS = ["material_id", "shard", "formula", "cellcomp", "n_atoms", "e0_eV", "e1_eV", "e1_per_atom", "released_per_atom",
          "steps", "converged", "fmax_final", "vol0_per_atom", "vol1_per_atom", "dvol_pct", "max_disp_A", "min_dist0_A",
          "min_dist1_A", "time_s", "relaxed_file", "error"]


def load_calc(name, device, orb_model, mace_model):
    if name == "lj":
        from ase.calculators.lj import LennardJones
        return LennardJones(sigma=2.3, epsilon=0.4, rc=7.0, smooth=True)
    if name == "mace":
        from mace.calculators import mace_mp
        return mace_mp(model=mace_model, device=device, default_dtype="float64")
    if name == "orb":
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.calculator import ORBCalculator
        try:
            orbff = getattr(pretrained, orb_model)(device=device, precision="float32-high", compile=False)
        except TypeError:
            orbff = getattr(pretrained, orb_model)(device=device, precision="float32-high")
        return ORBCalculator(orbff, device=device)
    sys.exit(f"unknown potential {name}")


def min_distance(atoms):
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def max_displacement(atoms0, atoms1):
    df = atoms1.get_scaled_positions(wrap=False) - atoms0.get_scaled_positions(wrap=False)
    df -= np.round(df)
    return float(np.linalg.norm(df @ atoms1.cell.array, axis=1).max())


def relax(atoms, calc, fmax, max_steps, maxstep):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    atoms.calc = calc
    e0 = float(atoms.get_potential_energy())
    dyn = FIRE(FrechetCellFilter(atoms), maxstep=maxstep, logfile=None)
    converged = bool(dyn.run(fmax=fmax, steps=max_steps))
    f = atoms.get_forces()
    return dict(e0_eV=e0, e1_eV=float(atoms.get_potential_energy()), steps=int(dyn.nsteps), converged=converged,
                fmax_final=float(np.linalg.norm(f, axis=1).max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--potential", required=True, choices=["mace", "orb", "lj"])
    ap.add_argument("--score-root", required=True, help="batch2_score (holds shard_NNN/raw/generated_cifs.jsonl)")
    ap.add_argument("--ids", required=True, help="valid-id CSV with columns material_id, shard")
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fmax", type=float, default=0.02)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--maxstep", type=float, default=0.1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--orb-model", default="orb_v3_conservative_inf_mpa")
    ap.add_argument("--mace-model", default="medium-mpa-0")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many structures (smoke test)")
    a = ap.parse_args()

    from ase.io import read, write
    device = a.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            device = "cpu"
    tag = f"{a.shard:03d}"
    wanted = set()
    with io.open(a.ids, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["shard"]) == a.shard:
                wanted.add(r["material_id"])
    jsonl = osp.join(a.score_root, f"shard_{tag}", "raw", "generated_cifs.jsonl")
    records = []
    seen = set()
    with io.open(jsonl, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            mid = d["material_id"]
            if mid in wanted and mid not in seen:
                records.append((mid, d.get("formula_pretty", ""), d["poscar"]))
                seen.add(mid)
    missing = wanted - seen
    out_dir = osp.join(a.out, f"shard_{tag}")
    os.makedirs(osp.join(out_dir, "relaxed"), exist_ok=True)
    csv_path = osp.join(out_dir, f"relax_{a.potential}_shard_{tag}.csv")
    done = set()
    if osp.exists(csv_path):
        with io.open(csv_path, encoding="utf-8", newline="") as fh:
            done = {r["material_id"] for r in csv.DictReader(fh)}
    todo = [r for r in records if r[0] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"shard {tag}: potential {a.potential} device {device}; valid ids {len(wanted)}, records found {len(records)}"
          f"{f', MISSING from the jsonl {len(missing)}' if missing else ''}; already done {len(done)}, to run {len(todo)}", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return
    calc = load_calc(a.potential, device, a.orb_model, a.mace_model)
    new_file = not osp.exists(csv_path)
    out_fh = io.open(csv_path, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(out_fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
    t_start = time.time()
    for k, (mid, formula, poscar) in enumerate(todo, 1):
        t0 = time.time()
        rec = {f: "" for f in FIELDS}
        rec.update(material_id=mid, shard=a.shard, formula=formula)
        try:
            atoms = read(io.StringIO(poscar), format="vasp")
            atoms0 = atoms.copy()
            n = len(atoms)
            rec.update(cellcomp=atoms.get_chemical_formula(mode="metal", empirical=False), n_atoms=n,
                       vol0_per_atom=atoms.get_volume() / n, min_dist0_A=min_distance(atoms))
            rec.update(relax(atoms, calc, a.fmax, a.max_steps, a.maxstep))
            rec.update(e1_per_atom=rec["e1_eV"] / n, released_per_atom=(rec["e1_eV"] - rec["e0_eV"]) / n,
                       vol1_per_atom=atoms.get_volume() / n, dvol_pct=100.0 * (atoms.get_volume() / atoms0.get_volume() - 1.0),
                       max_disp_A=max_displacement(atoms0, atoms), min_dist1_A=min_distance(atoms))
            rel = osp.join(out_dir, "relaxed", f"{mid}.vasp")
            write(rel, atoms, format="vasp", direct=True, sort=False)
            rec["relaxed_file"] = osp.relpath(rel, a.out)
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:300]
            traceback.print_exc()
        rec["time_s"] = round(time.time() - t0, 2)
        writer.writerow(rec)
        out_fh.flush()
        if k % 50 == 0 or k == len(todo):
            el = time.time() - t_start
            print(f"  {k}/{len(todo)} done, {el/60:.1f} min elapsed, {el/k:.1f} s per structure ({mid}: steps {rec.get('steps')}, "
                  f"released {rec.get('released_per_atom')}, {rec['time_s']} s)", flush=True)
    out_fh.close()
    print("finished", flush=True)


if __name__ == "__main__":
    main()
