"""
Configuration for the V1 dataset pipeline (Comp-Broad + Magnet-NNk).

All thresholds implement the V1 design spec (21 July 2026):
  - element cap <= 4, atom cap <= 40 (integerized)
  - Magnet-NNk gate: experimental FM/FiM label, OR DFT net moment >= 0.5 uB
    per magnetic atom; AFM/NM excluded; Tc is metadata, never a gate
  - holdout phases carved out before training

v1.1 additions (21 July 2026):
  - MIN_ELEMENTS = 2: compounds only — unaries are excluded at SET
    CONSTRUCTION but kept in the merged data (they anchor the unit-sanity
    table: elemental Fe/Co/Ni/Gd calibrate the moment columns)
  - MAGNDATA joins the default sources (fetch_magndata.py -> data/raw/
    magndata.csv); its experimental orderings outrank all other sources
  - MP loader upgraded to num_magnetic_sites (true per-magnetic-site moments)
  - OQMD + AFLOW enabled by default (slow: run the full build as a batch job)
  - SUSPECT_MOMENT_UB: entries above this are reported + written to
    suspect_moments.csv for review (never silently dropped)
"""
import os

# ----------------------------------------------------------------- paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")    # put NEMAD / curated / MAGNDATA CSVs here
OUT_DIR = os.path.join(DATA_DIR, "out")

# ----------------------------------------------------------------- API access
# Materials Project API key: https://materialsproject.org (Dashboard -> API).
# Either paste it here or set the environment variable MP_API_KEY.
MP_API_KEY = os.environ.get("MP_API_KEY", "")

# ----------------------------------------------------------------- sources
# v1.1: all seven sources by default. v1.1.2: OQMD loads from the JARVIS
# figshare snapshot ('oqmd_3d_no_cfid'; the REST API is only an automatic
# fallback), so the full build is ~1-3 h — for a quick validation build, use:
#     python build_datasets.py --sources mp,jarvis,nemad,curated,magndata
DEFAULT_SOURCES = ["mp", "jarvis", "nemad", "curated", "magndata", "oqmd", "aflow"]

DFT_SOURCES = {"MP", "JARVIS", "OQMD", "AFLOW"}
EXP_SOURCES = {"NEMAD", "MAGNDATA", "CURATED"}

# ----------------------------------------------------------------- spec caps
ELEMENT_CAP = 4          # <= 4 elements (both corpora)
MIN_ELEMENTS = 2         # v1.1: compounds only (>= binary) — applied at set
                         # construction; unaries stay in merged data as
                         # unit-sanity anchors (decided 21 Jul 2026)
ATOM_CAP = 40            # <= 40 atoms per integerized formula (confirmed at v1 build)
MOMENT_GATE = 0.5        # uB per magnetic atom (DFT-side gate only)
SUSPECT_MOMENT_UB = 12.0 # report + review-file threshold (max real 4f ~10.6)

# Integerization of fractional formulas (spec section 2.2)
MAX_DEN = 20             # first pass: rational approx with denominators <= 20
COARSE_DENS = (12, 10, 8, 6, 5, 4, 3, 2, 1)   # fallback rounding passes
TOL_FINE = 0.02          # max relative error per element, first pass
TOL_COARSE = 0.05        # max relative error per element, rounding passes

# ----------------------------------------------------------------- chemistry
# "Magnetic atoms" per spec section 2.1: open-3d TMs + open-shell 4f REs.
MAG_3D = {"Cr", "Mn", "Fe", "Co", "Ni"}
MAG_4F = {"Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb"}
MAG_ELEMENTS = MAG_3D | MAG_4F

# Elements excluded from both corpora (noble gases, heavy actinides, synthetics).
EXCLUDED_ELEMENTS = {
    "He", "Ne", "Ar", "Kr", "Xe", "Rn",
    "Po", "At", "Fr", "Ra", "Ac", "Pa", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
}

# ----------------------------------------------------------------- holdouts
# Targeted recovery test (spec section 7): withheld before training.
HOLDOUT_PHASES = ["CeCo5", "Ce2Co17", "CeCo3", "Ce2Co7", "CeCo2", "CeFe2", "Ce2Fe17"]
# Spec text carves holdouts from Magnet-NNk only; carving them from Comp-Broad
# too keeps the recovery test uncontaminated by pretraining. Recommended: True.
HOLDOUT_FROM_BROAD = True

# Spec-faithful default: Comp-Broad = union of DFT DB compositions only.
# Set True to also add experimental-source formulas to the pretraining corpus.
INCLUDE_EXPERIMENTAL_IN_BROAD = False

# ----------------------------------------------------------------- merge rules
# Experimental ordering hierarchy (higher wins) and DFT moment source priority.
# JARVIS first: its cell-consistent moments matched all elemental references
# (Fe 2.15 / Co 1.57 / Ni 0.62 uB) in the first real pull; MP is per-atom too
# after the loader fix, but JARVIS is the empirically validated primary.
ORDERING_RANK = {"MAGNDATA": 3, "NEMAD": 2, "CURATED": 1}
MOMENT_SOURCE_RANK = ["JARVIS", "MP", "OQMD", "AFLOW"]
EFORM_SOURCE_RANK = ["MP", "OQMD", "JARVIS", "AFLOW"]

# ----------------------------------------------------------------- bulk pulls
OQMD_PAGE = 1000
OQMD_MAX_PAGES = None      # None = all; set an int to cap a test pull
AFLOW_CATALOG = "icsd"     # 'icsd' keeps the AFLOW pull tractable & real-compound

# Unit sanity references printed in the report when present in the data:
# formula -> (expected uB per magnetic atom, tolerance band note)
SANITY_REFS = {
    "Fe": (2.2, "bcc Fe ~2.2"),
    "Co": (1.7, "hcp Co ~1.6-1.7"),
    "Ni": (0.6, "fcc Ni ~0.6"),
    "Gd": (7.5, "hcp Gd ~7.3-7.6"),
    "Fe3O4": (1.37, "magnetite ~4.1 uB/f.u. over 3 Fe"),
}
