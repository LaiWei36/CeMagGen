#!/bin/bash
#SBATCH --job-name=magscreen_relaxed
#SBATCH --account=<allocation>
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --output=logs/slurm-magrelaxed-%A_%a.out
# SD-ChemGNN magnetism screen of the MACE-relaxed near-hull structures (2026-10-17), with the UNCHANGED driver
# score_mag_batch.py and the deployed no-R2 weights (md5 8cf96479...), reading the mirror score root written by
# make_magscreen_input.py (relaxed POSCAR records per shard). Task k scores shards 20k to 20k+19; resumable per shard.
# Activate crystal_LLaMA_new in the submitting shell before sbatch (torch + PyG + the release code), no in-script activation.
set -euo pipefail
export PYTHONNOUSERSITE=1
cd "$SLURM_SUBMIT_DIR/.."
mkdir -p umlip_batch/logs
K="${SLURM_ARRAY_TASK_ID:?run as an array task}"
PER="${SHARDS_PER_TASK:-20}"
FIRST=$(( K * PER ))
LAST=$(( FIRST + PER - 1 ))
MIRROR="${MIRROR:-batch2_score/umlip_relax/magscreen_in}"
OUT="${OUT:-batch2_score/umlip_relax/magscreen}"
echo "=== magscreen relaxed task ${K}: shards ${FIRST}-${LAST} on $(hostname), ${SLURM_CPUS_PER_TASK} cpus, env ${CONDA_PREFIX:-unset} ==="
python -c "import torch, torch_geometric, pymatgen.core; print('torch', torch.__version__, 'pyg', torch_geometric.__version__, 'pymatgen', pymatgen.core.__version__)"
python score_mag_batch.py --release-dir sdchemgnn_release --score-root "${MIRROR}" \
    --ids "${MIRROR}/magscreen_relaxed_ids.csv" --out-dir "${OUT}" \
    --shards "${FIRST}-${LAST}" --workers "${SLURM_CPUS_PER_TASK}" --batch-size 256
echo "=== task ${K} done ==="
