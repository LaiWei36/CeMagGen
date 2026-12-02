"""make_umlip_inputs.py -- build the input set of the universal-potential pilot (the plan of 2026-10-14).

Three sets of POSCAR files plus one manifest:
  scope1/    the 897 scope-1 representatives (the DFT package's poscars/, generated geometry, repaired)
  reference/ the 53 MP relaxed reference structures of the package
  dft120/    the collaborator's round-2 positions-only relaxed structures for N 1-120, renamed <rep_file>__dft.vasp
plus first120_ids.txt (the scope-1 ids of N 1-120, for the fixed-cell task) and inputs_manifest.csv (one row per file:
id, set, file, formula, cellcomp, n_atoms, and the package / MP / DFT columns that the analysis joins on).
The folder is then packed as umlip_pilot_inputs_<date>.tar.gz for one scp to the cluster.

Usage (hull_env): python -I -B make_umlip_inputs.py <batch2_score dir> <out dir> <date>
"""
import hashlib
import io
import os
import os.path as osp
import shutil
import sys
import tarfile

import pandas as pd
from pymatgen.io.vasp import Poscar

sys.stdout.reconfigure(encoding="utf-8")
bs, out, date = sys.argv[1:4]
pkg = osp.join(bs, "dft_scope1_2026-09-28")
r2 = pd.read_csv(osp.join(bs, "dft_results_scope1_round2_2026-10-14", "ingest", "dft_scope1_results_2026-10-14.csv"))
man = pd.read_csv(osp.join(pkg, "manifest_scope1.csv"))
refp = pd.read_csv(osp.join(pkg, "reference_phases.csv"))
inp = osp.join(out, "inputs")
for sub in ("scope1", "reference", "dft120"):
    os.makedirs(osp.join(inp, sub), exist_ok=True)

rows = []


def describe(path):
    s = Poscar.from_file(path, check_for_potcar=False, read_velocities=False).structure
    return s.composition.formula.replace(" ", ""), len(s), s.volume / len(s)


# scope 1: the 897 generated representatives
r2_by_rep = dict(zip(r2.rep_file, r2.N))
for t in man.itertuples():
    src = osp.join(pkg, t.poscar_file)
    dst = osp.join(inp, "scope1", t.rep_file + ".vasp")
    shutil.copy(src, dst)
    cc, n, v = describe(dst)
    assert cc == t.cellcomp and n == t.cell_atoms, t.rep_file
    rows.append(dict(id=t.rep_file, set="scope1", file=f"scope1/{t.rep_file}.vasp", formula=t.formula, cellcomp=cc, n_atoms=n,
                     vol_per_atom=v, N=r2_by_rep.get(t.rep_file), rep_file=t.rep_file, n_members=t.n_members,
                     priority_tier=t.priority_tier, control=t.control, is_conv_cell=t.is_conv_cell, support=t.support,
                     rep_space_group=t.rep_space_group, Z=t.Z_formula_units_per_cell, family=t.family,
                     screen_Ef=t.screen_Ef_rep_eV_per_atom, screen_dE=t.screen_dE_rep_eV_per_atom))
# the 53 MP reference structures
for t in refp.itertuples():
    src = osp.join(pkg, t.poscar_file)
    dst = osp.join(inp, "reference", t.material_id + ".vasp")
    shutil.copy(src, dst)
    cc, n, v = describe(dst)
    rows.append(dict(id=t.material_id, set="reference", file=f"reference/{t.material_id}.vasp", formula=t.formula, cellcomp=cc,
                     n_atoms=n, vol_per_atom=v, mp_id=t.mp_id, mp_Ef=t.mp_formation_energy_eV_per_atom,
                     mp_Ehull=t.mp_energy_above_hull_eV_per_atom, mp_vol=t.mp_volume_A3_per_atom, rep_space_group=t.spacegroup))
# the 120 collaborator structures (round 2)
ext = osp.join(bs, "dft_results_scope1_round2_2026-10-14", "extracted")
first120 = []
for t in r2.sort_values("N").itertuples():
    src = osp.join(ext, t.poscar_file)
    dst = osp.join(inp, "dft120", t.rep_file + "__dft.vasp")
    shutil.copy(src, dst)
    cc, n, v = describe(dst)
    assert cc == t.cellcomp and n == t.cell_atoms, t.rep_file
    first120.append(t.rep_file)
    rows.append(dict(id=t.rep_file + "__dft", set="dft120", file=f"dft120/{t.rep_file}__dft.vasp", formula=t.formula, cellcomp=cc,
                     n_atoms=n, vol_per_atom=v, N=t.N, rep_file=t.rep_file, n_members=t.n_members, priority_tier=t.priority_tier,
                     control=t.control, dft_round2_Ef=t.dft_Ef, dft_round2_dE_labelhull=t.dft_dE_labelhull,
                     screen_Ef=t.screen_Ef, screen_dE=t.screen_dE))
io.open(osp.join(inp, "first120_ids.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(first120) + "\n")
df = pd.DataFrame(rows)
df.to_csv(osp.join(inp, "inputs_manifest.csv"), index=False, lineterminator="\n")
print(f"manifest rows: {len(df)} = scope1 {sum(df.set == 'scope1')} + reference {sum(df.set == 'reference')} + dft120 {sum(df.set == 'dft120')}; "
      f"first120 ids: {len(first120)}")
assert df.id.is_unique
tar_path = osp.join(out, f"umlip_pilot_inputs_{date}.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(inp, arcname="inputs")
md5 = hashlib.md5(open(tar_path, "rb").read()).hexdigest()
io.open(tar_path + ".md5", "w", encoding="utf-8", newline="\n").write(f"{md5}  {osp.basename(tar_path)}\n")
print(f"wrote {tar_path} ({osp.getsize(tar_path):,} bytes, md5 {md5})")
