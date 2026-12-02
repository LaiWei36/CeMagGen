#!/bin/bash
#SBATCH --job-name=umlip_pilot
#SBATCH --account=<allocation>
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/slurm-%A_%a.out
# Universal-potential pilot (the plan of 2026-10-14): task 0 = orb (orb_v3_conservative_inf_mpa), task 1 = mace
# (MACE-MPA-0). Activate the umlip env in the submitting shell before sbatch (no in-script activation, project rule).
# Weights must already be cached on this account (run the smoke test on a login node first; compute nodes have no network).
set -euo pipefail
export PYTHONNOUSERSITE=1
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
POTS=(orb mace)
POT=${POTS[$SLURM_ARRAY_TASK_ID]}
OUT=results/$POT
mkdir -p "$OUT"
echo "host $(hostname) potential $POT start $(date)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
COMMON="--manifest inputs/inputs_manifest.csv --inputs inputs --out $OUT --fmax 0.02 --max-steps 300"
python relax_umlip.py --potential $POT --task elements --out "$OUT"
python relax_umlip.py --potential $POT --task free   --set reference $COMMON
python relax_umlip.py --potential $POT --task fixed  --set scope1 --ids inputs/first120_ids.txt $COMMON
python relax_umlip.py --potential $POT --task single --set dft120 $COMMON
python relax_umlip.py --potential $POT --task free   --set scope1 $COMMON
echo "potential $POT end $(date)"
