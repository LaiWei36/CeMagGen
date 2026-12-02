"""match_ceco12_oqmd_2026-11-05.py -- is the CeCo12 candidate of Table 6 (N 175, CeCo12__g1, Ce2Co24_sample_238, 26 atoms,
I4/mmm, ThMn12 type, support 200) the structure of the one training CIF of its composition, OQMD_1483793 (Ce2Co24,
I4/mmm), found by check_selected_vs_trainsplit_2026-11-05.py? The OQMD CIF is read from cifs_v1_prep.pkl.gz with the
multiplicity-checked reader (cif_read_repair.read_generated_cif, tol 0.02 A, strict), with calculate_cif_similarity's
parse_structure as the second reading, as fm3_match_2026-11-03.py read the test CIFs; the candidate is read from the
final-round package's POSCAR_175 (the collaborator's positions-only result, the structure Table 6 reports) and from the
MACE-relaxed representative POSCAR_175 of the shortlist package. StructureMatcher at the settings of Sect. 2.2.5
(ltol 0.2, stol 0.3, angle_tol 5, primitive cell, scale), species as written. Read-only on project files.

Run: python -I -B match_ceco12_oqmd_2026-11-05.py > match_ceco12_oqmd_2026-11-05.log
"""
import gzip
import importlib.util
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
from pymatgen.analysis.structure_matcher import StructureMatcher  # noqa: E402
from pymatgen.core import Structure  # noqa: E402
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer  # noqa: E402

ROOT = "<path to the project tree>"
PKL = ROOT + "/CIF_LLaMA/scripts/cifs_v1_prep.pkl.gz"
READER_PY = ROOT + "/CIF_LLaMA/structure_generation/cif_read_repair.py"
CCS_PY = ROOT + "/CIF_LLaMA/scripts/calculate_cif_similarity.py"
POS_DFT = ROOT + "/CIF_LLaMA/structure_generation/batch2_score/dft_fullopt_2026-10-30/start_dft_posonly/POSCAR_175"
POS_MACE = ROOT + "/CIF_LLaMA/structure_generation/batch2_score/dft_shortlist_2026-10-22/relaxed_mace/POSCAR_175"
TRAIN_ID = "OQMD_1483793"
MATCHER_KW = dict(ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=True, scale=True, attempt_supercell=False,
                  allow_subset=False)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


with gzip.open(PKL, "rb") as f:
    data = pickle.load(f)
hits = [(i, c) for i, c in data if str(i) == TRAIN_ID]
print(f"entries {len(data)}; {TRAIN_ID} found {len(hits)} time(s)")
cif = hits[0][1]
print("--- the training CIF (first 25 lines) ---")
print("\n".join(cif.split("\n")[:25]))
print("--- end ---")

crr = load_module("cif_read_repair_m", READER_PY)
ccs = load_module("calculate_cif_similarity_m", CCS_PY)
ref, rep = crr.read_generated_cif(cif, tol_ang=0.02, strict=True)
print(f"multiplicity-checked reader: resolved {bool(rep.resolved)}, atoms {len(ref) if ref is not None else None}, "
      f"reasons {'; '.join(rep.reasons)[:200]!r}")
pm, err = ccs.parse_structure(cif)
print(f"parse_structure: atoms {len(pm) if pm is not None else None}, error {err!r}")
if ref is None:
    ref = pm
print("reference formula", ref.composition.reduced_formula, "atoms", len(ref), "space group",
      SpacegroupAnalyzer(ref, symprec=0.1).get_space_group_symbol(), "volume/atom %.2f" % (ref.volume / len(ref)))

sm = StructureMatcher(**MATCHER_KW)
for name, path in (("DFT positions-only (Table 6, POSCAR_175 of the final-round package)", POS_DFT),
                   ("MACE-relaxed representative (POSCAR_175 of the shortlist package)", POS_MACE)):
    s = Structure.from_file(path)
    sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_symbol()
    fit = sm.fit(ref, s)
    rms = sm.get_rms_dist(ref, s)
    print(f"{name}: formula {s.composition.reduced_formula}, atoms {len(s)}, space group {sg}, volume/atom "
          f"{s.volume / len(s):.2f}; fit {fit}; rms (normalized, max) {rms}")
    rms_noscale = StructureMatcher(**{**MATCHER_KW, "scale": False}).get_rms_dist(ref, s)
    print(f"   without scaling: fit {StructureMatcher(**{**MATCHER_KW, 'scale': False}).fit(ref, s)}; rms {rms_noscale}")
