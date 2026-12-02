# V1 dataset pipeline — Comp-Broad + Magnet-NNk

Builds the two training corpora defined in the **V1 Design Specification**
(21 July 2026, §6/§7/§10 amended) and writes a report with their **actual
sizes and composition statistics** (`data/out/dataset_report.md`).

- **Comp-Broad** — pretraining corpus: union of DFT-database compositions
  (MP + JARVIS + OQMD + AFLOW in v1.1), 2–4 elements, ≤ 40 atoms.
- **Magnet-NNk** — fine-tuning corpus: FM/FiM per experimental label
  (MAGNDATA > NEMAD > curated), OR DFT net moment ≥ 0.5 μB per magnetic atom;
  AFM/NM excluded; Tc kept as metadata (never a gate); holdout phases carved out.

## v1.1 (21 July 2026) — what changed

1. **MAGNDATA integrated**: `fetch_magndata.py` (this folder) harvests the
   Bilbao database → `data/raw/magndata.csv`; the loader uses commensurate
   FM/FiM/AFM orderings as top-ranked experimental evidence (incommensurate
   entries: temperature metadata only). Overrides of lower-rank orderings are
   counted in the report.
2. **Compounds only** (`MIN_ELEMENTS = 2`): unaries are excluded from both
   corpora at set construction but kept in the merged data — elemental
   Fe/Co/Ni/Gd still anchor the unit-sanity table.
3. **MP per-magnetic-site moments**: the loader requests
   `num_magnetic_sites`; moment = |total_magnetization| / num_magnetic_sites
   (highest-priority moment path — no composition-fraction approximation).
4. **OQMD + AFLOW on by default**. v1.1.2: OQMD loads from the JARVIS-figshare
   snapshot (`oqmd_3d_no_cfid`, ~816k entries, one-time download — the same
   proven mechanism as the dft_3d pull); the live REST API, which read-times-out
   even on page 1, remains only as an automatic fallback. Full build ≈ 1–3 h.
5. **Suspect moments** (> 12 μB/magnetic atom) → `suspect_moments.csv` +
   report count (review, never silent drops).

### v1.1 run order (cluster)

```bash
python build_datasets.py --selftest                                  # must be ALL PASS
python build_datasets.py --sources mp,jarvis,nemad,curated,magndata \
       --out data/out_v11_quick                                      # ~1 h validation build
# inspect data/out_v11_quick/dataset_report.md (floor, overrides, sanity), then:
sbatch <job that runs> python build_datasets.py --out data/out_v11   # full, overnight (OQMD)
# freeze: cp -r data/out_v11 data/v1.1_frozen_<date>
```

## 1. Setup

**Option A — conda (recommended):**

```bat
conda create -n magnetgen python=3.11 -y
conda activate magnetgen
conda install -c conda-forge pymatgen pandas requests -y
pip install mp-api jarvis-tools
conda env config vars set MP_API_KEY=your_key_here
conda deactivate && conda activate magnetgen        :: reload so the var takes effect
```

(pip installs go last, after all conda installs — conda's own recommendation.)

**Option B — venv/pip:**

```bash
python -m venv venv && venv\Scripts\activate        # Windows
pip install pymatgen pandas mp-api jarvis-tools requests
set MP_API_KEY=your_key_here                        # Windows (cmd)
```

Materials Project API key (free): materialsproject.org → Dashboard → API.
Alternatively paste the key into `config.py`.

## 2. Local data files (experimental sources)

Place under `data/raw/`:

| File | Source | Notes |
|---|---|---|
| `nemad_*.csv` | Export from https://www.nemad.org (magnetic-materials collection; anisotropy export optional) | Columns auto-detected (formula / Curie / Néel / type). The chosen mapping is printed at load — **check it on first run**. |
| `curated_tc.csv` | Curated experimental Tc set. NOTE: the Nelson–Sanvito 2019 set (PRMaterials 3, 104405) was never published (proprietary sources; no data-availability statement) — request from the Sanvito group, or use a public equivalent: (a) github.com/malaei/Magnetic_data `FM` folder, ~2,500 DOI-referenced ferromagnet Tc values (arXiv:2509.17464), recommended; (b) github.com/StefanoSanvitoGroup/BERT-PSIE-TC `Tc_dataset.csv`, BERT-extracted (noisier) | Columns: `formula, Tc` (auto-detected) |
| `magndata.csv` | Output of `fetch_magndata.py` (v1.6+; this folder) | Fetcher schema auto-detected (label / formula / ordering / incommensurate / transition T); legacy `formula, ordering` CSVs still accepted |

Without these files the pipeline still runs (DFT sources only), but Magnet-NNk
then relies purely on the DFT moment gate and has no Tc metadata.

## 3. Run

```bash
python build_datasets.py --selftest        # validates all spec rules, no network
python build_datasets.py --sources mp,jarvis,nemad,curated,magndata   # quick build
python build_datasets.py                   # v1.1 default: ALL sources (overnight)
```

Approximate runtimes: MP ~10–30 min (API), JARVIS ~5–15 min (one-time ~0.5 GB
figshare download), NEMAD/curated seconds (local CSV), OQMD ~15–45 min
(one-time figshare snapshot download, then local; `OQMD_PAGE`/`OQMD_MAX_PAGES`
now apply only to the REST fallback). The AFLOW loader is best-effort (AFLUX
API); it stops gracefully if aflow.org does not respond.

## 4. Outputs (`data/out/`)

| File | Contents |
|---|---|
| `dataset_report.md` | **The deliverable numbers**: sizes, per-source funnel, element/atom distributions, top elements, Ce & RE–TM counts, gate breakdown, Tc coverage, holdout status, unit-sanity table |
| `comp_broad.csv` | canonical formula, n(elements), n(atoms), EN-ordered token sequence, sources |
| `magnet_nnk.csv` | + gate path, ordering (+source), moment (μB/magnetic atom), Tc/TN, e_form, e_hull(MP), 4f flag, notes |
| `drop_log.csv` | every dropped record with reason (parse / excluded element / element cap / atom cap) |
| `excluded_4f_review.csv` | 4f entries excluded *only* by the DFT moment gate — review per spec §2.1 |
| `suspect_moments.csv` | Magnet-NNk entries with moment > 12 μB/magnetic atom — review before training |
| `holdout_report.txt` | presence + carving status of the 7 recovery-test phases |

## 5. Spec rules implemented (where)

- Integerization: rational approx den ≤ 20 (tol 2%), then coarser rounding
  (tol 5%), else drop+log — `build_datasets.integerize`
- Electronegativity-ascending token sequence (Ce first in Ce compounds) —
  `canonicalize` (`en_sequence` column)
- Ferrimagnet protection: moment gate applies only when no experimental label —
  `magnet_gate`
- Ce/4f rule: gate-only exclusions of 4f entries captured in the review CSV
- Single-hull rule: `e_hull` taken from MP only
- Ground-state collapse per source (lowest e_hull / stability) before merge
- Holdouts carved from Magnet-NNk (and Comp-Broad if `HOLDOUT_FROM_BROAD=True`)

## 6. After the first real run — two checks

1. **Units:** open `dataset_report.md` → "Unit sanity". Fe should read ~2.2,
   Co ~1.7, Ni ~0.6, Gd ~7.5 μB per magnetic atom per source. If a source is
   systematically off, its column meaning differs — fix that loader in
   `sources.py` before trusting Magnet-NNk.
2. **NEMAD column mapping:** the loader prints which columns it matched
   (formula / Tc / TN / ordering). If NEMAD's export names differ, adjust the
   candidate lists at the top of `sources.py`.

## Troubleshooting

**`CXXABI_1.3.15' not found (required by ...scipy...)` on Linux clusters:**
the loader is resolving the OS's old `/lib64/libstdc++.so.6` ahead of the
newer copy inside the conda env (cluster modules often set LD_LIBRARY_PATH,
which wins). This happens even with conda-forge packages. Primary fix — make
the env's libstdc++ win, scoped to env activation only:

```bash
ls $CONDA_PREFIX/lib/libstdc++.so.6      # the env's copy should exist
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH' > $CONDA_PREFIX/etc/conda/activate.d/zz_libstdcxx.sh
conda deactivate && conda activate magnetgen
```

If the env's copy is missing or too old, install `libstdcxx-ng` from
conda-forge — on a compute node, not the login node (see below).

**`Solving environment: ... Killed`:** the login node's memory limit killed
conda's solver. Run installs inside a compute job (SLURM:
`srun --mem=8G --time=00:30:00 --pty bash -l`), or use conda >= 23.10's
libmamba solver / `mamba`. For scipy/matplotlib specifically,
`pip install scipy matplotlib` needs no solve and auto-selects
glibc-compatible wheels — combined with the LD_LIBRARY_PATH fix above, that
is the low-memory recovery path.

## Notes

- V (vanadium)-based and other exotic magnets outside {Cr,Mn,Fe,Co,Ni}+4f are
  not counted as "magnetic atoms" per the spec; edit `MAG_3D`/`MAG_4F` in
  `config.py` to widen.
- `INCLUDE_EXPERIMENTAL_IN_BROAD=False` is the spec-faithful default; set True
  to add NEMAD/curated formulas to the pretraining corpus as well.
