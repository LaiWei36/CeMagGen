# V1 composition model — Option A (small LLaMA from scratch)

Implements the V1 design spec §3–§5/§7: an element-level tokenizer, a small
LLaMA-architecture causal LM (RMSNorm, RoPE, SwiGLU, tied embeddings — pure
PyTorch, no HuggingFace), two-phase training, constrained generation, and the
spec's evaluation metrics.

| File | Role |
|---|---|
| `tokenizer.py` | fixed 118-element vocabulary + specials; encode/decode |
| `model.py` | `CompositionLM` (default dim 320 / 8 layers / 8 heads ≈ 10M params) |
| `train.py` | Phase A/B training, early stopping, cosine LR; `--selftest` |
| `generate.py` | sampling: temperature/top-k/top-p, `--prefix "Ce"`, `--elements Ce,Co,Fe,Cu` |
| `evaluate.py` | uniqueness, novelty, holdout recovery, distributions |

## Setup

In the `magnetgen` conda env (with the `activate.d` libstdc++ fix already in
place from the pipeline setup). Install torch via **pip, not conda** (no
solver, no login-node OOM), matching the wheel to the GPU driver:

```bash
conda activate magnetgen
nvidia-smi | head -3                       # note "CUDA Version: XX.Y"

pip install --no-cache-dir torch           # if CUDA Version is 13.x
# CUDA Version 12.x:
#   pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
# CPU-only:
#   pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

python train.py --selftest                 # ~1 min on CPU; must print ALL PASS
```

Notes: `torch.cuda.is_available()` is False on GPU-less login nodes — verify
inside an `srun --gpus=1` session. If an older cluster glibc makes pip pick
an older torch, anything >= 2.0 works with this code. No other new deps
(this folder is torch + stdlib; pymatgen is not required here). Snapshot the
env when done: `conda env export --no-builds > magnetgen_environment.yml`.

## Workflow (paths assume the frozen v1 dataset)

```bash
DATA=../v1_frozen_2026-07-21

# Phase A — pretrain on Comp-Broad (grammar)
python train.py --phase a --data $DATA/comp_broad.csv --out_dir ckpt_phase_a

# Phase B — fine-tune on Magnet-NNk (implicit magnetic condition)
python train.py --phase b --data $DATA/magnet_nnk.csv \
    --init_from ckpt_phase_a/best.pt --out_dir ckpt_phase_b

# Generate (spec §5): main pool + Ce-prefix + focused batches
python generate.py --ckpt ckpt_phase_b/best.pt --n 100000 --out gen_b.csv
python generate.py --ckpt ckpt_phase_b/best.pt --n 20000 --prefix "Ce" --out gen_ce.csv
python generate.py --ckpt ckpt_phase_b/best.pt --n 20000 --elements Ce,Co,Fe,Cu --out gen_focus.csv

# Baseline for the "magnetic shift" comparison: same pool from Phase A only
python generate.py --ckpt ckpt_phase_a/best.pt --n 100000 --out gen_a.csv

# Evaluate (spec §7)
python evaluate.py --generated gen_b.csv --reference $DATA/magnet_nnk.csv --report eval_b.md
python evaluate.py --generated gen_a.csv --reference $DATA/magnet_nnk.csv --report eval_a.md
```

### SLURM example

```bash
#!/bin/bash
#SBATCH -J magnetgen-a
#SBATCH --gpus=1 --mem=32G --time=04:00:00
source ~/.bashrc && conda activate magnetgen
cd ${PROJECT_ROOT}/Ce-Co-Fe-Cu/v1_composition_model
python train.py --phase a --data ../v1_dataset_pipeline/data/v1_frozen_2026-07-21/comp_broad.csv --out_dir ckpt_phase_a
```

Runtimes: Phase A ≈ 10–30 min on one modern GPU (103k short sequences,
~10M-param model); Phase B minutes. CPU works too (hours for Phase A).
Early stopping (val-loss patience: 8 epochs Phase A, 12 Phase B) guards the
overfitting Paper 3 saw at long epoch counts.

## Holdout recovery experiment (spec §7)

The 7 target phases (CeCo5, Ce2Co17, CeCo3, Ce2Co7, CeCo2, CeFe2, Ce2Fe17)
were carved out of BOTH corpora at dataset build. Recovery = they appear in
generated pools. Provisional target: ≥4/7 in a 100k pool. Check `eval_b.md`
("Holdout recovery" line); Ce-prefix and {Ce,Co,Fe,Cu}-whitelist pools count
too and should recover them more easily.

## Notes

- Comparisons use gcd-reduced, order-independent keys ("Ce2Co10" == "CeCo5").
- `generate.py` applies the spec §6 hard filters (≤4 elements, ≤40 atoms,
  EOS-terminated); CN/EB filters are intentionally absent (intermetallics).
- Tune sampling on the uniqueness/novelty trade-off: start temperature 0.8,
  try 0.7–1.0; top_k 0 (off) is fine for a 122-token vocab.
- Checkpoints embed config + vocab; `--init_from` restores architecture
  automatically (CLI dim/layers/heads are ignored when initializing).
- Surrogate ranking (e-above-hull, Tc) is the NEXT milestone — this stage
  produces the raw + focused pools it will rank.
