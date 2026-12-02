#!/bin/bash
# Phase 3 — TRAIN one model-size arm on the v1.1 corpora (Phase A -> Phase B).
#   sbatch run_phase3_train.slurm baseline    # 9.96M  (dim 320)
#   sbatch run_phase3_train.slurm large       # ~25M   (dim 512)
#

#SBATCH --job-name="train_t"
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH -t 0:40:00
#SBATCH --account=<allocation>

set -euo pipefail

ARM="${1:-}"
case "$ARM" in
  baseline) DIM=320; SUF=base ;;
  large)    DIM=512; SUF=25m  ;;
  *) echo "usage: sbatch run_phase3_train.slurm {baseline|large}"; exit 2 ;;
esac

cd ${PROJECT_ROOT}/Ce-Co-Fe-Cu/v1_composition_model

# v1.1 frozen corpora (override with:  DATA=... sbatch ...). If you have not
# frozen yet, point DATA at the live build output: ../v1_dataset_pipeline/data/out_v11
DATA="${DATA:-../v1_dataset_pipeline/data/v1.1_frozen_2026-07-22}"
if [[ ! -f "$DATA/comp_broad.csv" || ! -f "$DATA/magnet_nnk.csv" ]]; then
  echo "ERROR: v1.1 corpora not found under $DATA"
  echo "  freeze first:  cp -r ../v1_dataset_pipeline/data/out_v11 $DATA"
  echo "  or run with:   DATA=../v1_dataset_pipeline/data/out_v11 sbatch run_phase3_train.slurm $ARM"
  exit 1
fi

CKPT_A="ckpt_phase_a_v11_${SUF}"
CKPT_B="ckpt_phase_b_v11_${SUF}"

echo "=== Phase 3 TRAIN | arm=$ARM  dim=$DIM  suffix=$SUF  data=$DATA ==="
nvidia-smi | head -3 || true
python - <<'PY'
import torch
print("[env] torch", torch.__version__, "| cuda", torch.cuda.is_available())
PY

echo "--- Phase A: pretrain on Comp-Broad (dim=$DIM, 20-epoch cosine horizon, early-stop patience 8) ---"
python -u train.py --phase a --data "$DATA/comp_broad.csv" \
    --dim "$DIM" --layers 8 --heads 8 --epochs 20 --seed 0 \
    --out_dir "$CKPT_A"

echo "--- Phase B: fine-tune on Magnet-NNk (init from $CKPT_A/best.pt; dim restored from ckpt) ---"
python -u train.py --phase b --data "$DATA/magnet_nnk.csv" \
    --init_from "$CKPT_A/best.pt" --seed 0 \
    --out_dir "$CKPT_B"

echo "=== TRAIN done | checkpoints: $CKPT_A/best.pt  $CKPT_B/best.pt ==="
echo "    next: sbatch run_phase3_geneval.slurm $ARM"
