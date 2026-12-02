#!/bin/bash
#SBATCH --job-name=umlip_relax
#SBATCH --account=<allocation>
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=04:00:00
#SBATCH --array=0-199%100
#SBATCH --output=logs/slurm-%A_%a.out
# Pre-relaxation stage (the plan of 2026-10-17): MACE-MPA-0 full relaxation of the 167,823 valid structures of
# batch 2, one task per shard (326 to 1,942 structures, 11 to 78 thousand atoms; about 45 min for the median shard at
# the pilot's rate, under 2 h for the largest). Resumable: a task that times out or fails is resubmitted alone with
# `sbatch --array=<k> relax_batch_umlip.slurm`; its CSV keeps what it had. Activate the umlip env in the submitting
# shell before sbatch (no in-script activation, project rule); the MACE weights are cached in ~/.cache/mace.
set -euo pipefail
export PYTHONNOUSERSITE=1
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
K=$SLURM_ARRAY_TASK_ID
echo "host $(hostname) shard $K start $(date)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python relax_batch_umlip.py --potential mace --score-root ../batch2_score --ids magscreen_valid_ids_2026-10-10.csv \
    --shard "$K" --out ../batch2_score/umlip_relax --fmax 0.02 --max-steps 300
echo "shard $K end $(date)"
