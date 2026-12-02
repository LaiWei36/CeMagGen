# Environments

Three conda environments were used on the cluster, one per kind of work.

| environment | stages | what it holds |
|---|---|---|
| `magnetgen` | `01_composition_model/` | Python with PyTorch (any version from 2.0 on; `model/` and `harvest/` are PyTorch and the standard library only, no pymatgen). `dataset/` also needs pymatgen, pandas, mp-api, jarvis-tools and requests. Install torch with pip against the GPU driver, as `01_composition_model/model/README_model.md` describes. |
| `crystal_LLaMA_new` | `02_cif_llama/`, the screen of `04_magnetism_screen/` | transformers, peft, flash-attn 2.8.3 and datasets for CIF-LLaMA; torch 2.8.0+cu128, PyTorch Geometric 2.8.0 and pymatgen 2026.5.18 for the magnetism screen; pandas, scikit-learn. The export, `environment_crystal_llama.yml`, was saved on 2026-06-16 and pins pymatgen 2025.10.7; the version above is the one the magnetism screen of October 2026 ran with. The tokenizer step (`02_cif_llama/finetune/add_cif_tokens_to_llama_new.py`) also needs `periodictable` (pip), which the export does not list. |
| `umlip` | `03_relaxation/` | mace-torch (MACE-MPA-0, the `medium-mpa-0` model), orb-models (used only in the check of the potential), ASE 3.29.0, pymatgen, pandas. The relaxation runs MACE in float64. |

The scripts of `05_dft_set/` and `06_analysis/`, the MagSieve pass, the template
comparison and the record scripts ran on a local machine. Their docstrings
name the local environments (ChemGNN env, hull_env). Any environment with the
packages that they import will do.

The Slurm scripts do not activate an environment themselves. The submitting
shell activates it before `sbatch`, and `--export=ALL` carries it to the
job. Set `PYTHONNOUSERSITE=1` so that a user-site package does not shadow the
environment's.

The structure matcher of pymatgen is used at its default tolerances
throughout (`ltol` 0.2, `stol` 0.3, `angle_tol` 5, primitive cell, scaled
volumes).
