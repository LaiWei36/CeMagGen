"""relax_umlip.py -- relax structures with a universal machine-learned interatomic potential (the pilot of the
pre-relaxation stage, the plan of 2026-10-14).

Tasks (one per invocation, each resumable: ids already in the output CSV are skipped):
  free      relax positions and cell (FrechetCellFilter + FIRE), fmax 0.02 eV/A, at most --max-steps steps
  fixed     relax positions only, same optimizer and limits
  single    one energy and force evaluation, no relaxation
  elements  build bcc Fe, hcp Co, fcc Cu, fcc Ce with ase.build.bulk, relax them (free), write energies per atom
Per structure the CSV records: initial and final energy (eV, the potential's own scale), the energy released per atom,
steps, converged, the final maximum force, the volume before and after, the largest atomic displacement, the shortest
interatomic distance before and after, wall time, and any error. Relaxed structures are written as POSCARs under
<out>/relaxed/<task>/<id>.vasp (direct coordinates).

Potentials: orb (orb-models, default orb_v3_conservative_inf_mpa), mace (mace-torch, default medium-mpa-0), lj
(ASE Lennard-Jones, for the stub test only). The weights must be cached before a compute-node run (no network there).

Usage:
  python relax_umlip.py --potential orb --task free --set scope1 --manifest inputs/inputs_manifest.csv --inputs inputs --out results/orb
  python relax_umlip.py --potential orb --task fixed --set scope1 --ids inputs/first120_ids.txt ... (same)
  python relax_umlip.py --potential orb --task single --set dft120 ...
  python relax_umlip.py --potential orb --task elements --out results/orb
"""
import argparse
import csv
import io
import os
import os.path as osp
import sys
import time
import traceback

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

FIELDS = ["id", "set", "task", "potential", "n_atoms", "formula", "e0_eV", "e1_eV", "e1_per_atom", "released_per_atom", "steps",
          "converged", "fmax_final", "vol0_per_atom", "vol1_per_atom", "dvol_pct", "max_disp_A", "min_dist0_A", "min_dist1_A",
          "time_s", "relaxed_file", "error"]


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
        if not hasattr(pretrained, orb_model):
            names = [n for n in dir(pretrained) if n.startswith("orb_v")]
            sys.exit(f"orb model {orb_model} not in orb_models.forcefield.pretrained; available: {names}")
        # compile=False: the torch inductor needs a C++ toolchain that the cluster nodes lack (smoke test 2026-10-14)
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
    """Largest displacement of any atom, fractional difference wrapped into [-0.5, 0.5) and measured in the final cell."""
    f0 = atoms0.get_scaled_positions(wrap=False)
    f1 = atoms1.get_scaled_positions(wrap=False)
    df = f1 - f0
    df -= np.round(df)
    cart = df @ atoms1.cell.array
    return float(np.linalg.norm(cart, axis=1).max())


def relax_one(atoms, calc, task, fmax, max_steps, maxstep):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    atoms.calc = calc
    rec = {}
    e0 = float(atoms.get_potential_energy())
    rec["e0_eV"] = e0
    if task == "single":
        f = atoms.get_forces()
        rec.update(e1_eV=e0, steps=0, converged="", fmax_final=float(np.linalg.norm(f, axis=1).max()))
        return rec
    target = FrechetCellFilter(atoms) if task in ("free", "elements") else atoms
    dyn = FIRE(target, maxstep=maxstep, logfile=None)
    converged = bool(dyn.run(fmax=fmax, steps=max_steps))
    f = atoms.get_forces()
    rec.update(e1_eV=float(atoms.get_potential_energy()), steps=int(dyn.nsteps), converged=converged,
               fmax_final=float(np.linalg.norm(f, axis=1).max()))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--potential", required=True, choices=["orb", "mace", "lj"])
    ap.add_argument("--task", required=True, choices=["free", "fixed", "single", "elements"])
    ap.add_argument("--set", default=None, help="scope1 | reference | dft120 (column 'set' of the manifest)")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--inputs", default=None, help="folder holding the files named in the manifest")
    ap.add_argument("--ids", default=None, help="text file, one id per line: restrict to these ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fmax", type=float, default=0.02)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--maxstep", type=float, default=0.1, help="largest optimizer step, A")
    ap.add_argument("--device", default=None, help="cuda or cpu; default: cuda if available")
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
    print(f"potential {a.potential} task {a.task} set {a.set} device {device}", flush=True)
    calc = load_calc(a.potential, device, a.orb_model, a.mace_model)
    os.makedirs(osp.join(a.out, "relaxed", a.task), exist_ok=True)
    csv_path = osp.join(a.out, f"relax_{a.potential}_{a.task}{'_' + a.set if a.set else ''}.csv")
    done = set()
    if osp.exists(csv_path):
        with io.open(csv_path, encoding="utf-8", newline="") as fh:
            done = {r["id"] for r in csv.DictReader(fh)}
    new_file = not osp.exists(csv_path)
    out_fh = io.open(csv_path, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(out_fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    # the work list
    items = []
    if a.task == "elements":
        from ase.build import bulk
        items = [("Fe_bcc", "elements", bulk("Fe", "bcc", a=2.87, cubic=True)),
                 ("Co_hcp", "elements", bulk("Co", "hcp", a=2.507, c=4.069)),
                 ("Cu_fcc", "elements", bulk("Cu", "fcc", a=3.615, cubic=True)),
                 ("Ce_fcc", "elements", bulk("Ce", "fcc", a=5.16, cubic=True))]
    else:
        if not (a.manifest and a.inputs and a.set):
            sys.exit("--manifest, --inputs and --set are required for this task")
        wanted = None
        if a.ids:
            wanted = {l.strip() for l in io.open(a.ids, encoding="utf-8") if l.strip()}
        with io.open(a.manifest, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["set"] != a.set:
                    continue
                if wanted is not None and r["id"] not in wanted:
                    continue
                items.append((r["id"], r["set"], osp.join(a.inputs, r["file"])))
    todo = [it for it in items if it[0] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(items)} structures in the set, {len(done)} already done, {len(todo)} to run", flush=True)

    for k, (sid, sset, src) in enumerate(todo, 1):
        t0 = time.time()
        rec = {f: "" for f in FIELDS}
        rec.update(id=sid, set=sset, task=a.task, potential=a.potential)
        try:
            atoms = src if a.task == "elements" else read(src, format="vasp")
            atoms0 = atoms.copy()
            rec.update(n_atoms=len(atoms), formula=atoms.get_chemical_formula(), vol0_per_atom=atoms.get_volume() / len(atoms),
                       min_dist0_A=min_distance(atoms))
            rec.update(relax_one(atoms, calc, a.task, a.fmax, a.max_steps, a.maxstep))
            n = len(atoms)
            rec.update(e1_per_atom=rec["e1_eV"] / n, released_per_atom=(rec["e1_eV"] - rec["e0_eV"]) / n,
                       vol1_per_atom=atoms.get_volume() / n, dvol_pct=100.0 * (atoms.get_volume() / atoms0.get_volume() - 1.0),
                       max_disp_A=max_displacement(atoms0, atoms), min_dist1_A=min_distance(atoms))
            if a.task != "single":
                rel = osp.join(a.out, "relaxed", a.task, f"{sid}.vasp")
                write(rel, atoms, format="vasp", direct=True, sort=False)
                rec["relaxed_file"] = osp.relpath(rel, a.out)
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:300]
            traceback.print_exc()
        rec["time_s"] = round(time.time() - t0, 2)
        writer.writerow(rec)
        out_fh.flush()
        if k % 20 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)} done ({sid}: steps {rec.get('steps')}, released {rec.get('released_per_atom')}, {rec['time_s']} s)", flush=True)
    out_fh.close()
    print("finished", flush=True)


if __name__ == "__main__":
    main()
