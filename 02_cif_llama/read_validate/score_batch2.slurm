#!/bin/bash
#SBATCH --job-name="score_batch2"
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64g
#SBATCH -t 03:00:00
#SBATCH --constraint="projects"
#SBATCH --no-requeue
#SBATCH --account=<allocation>
#SBATCH --array=0-199%50

# Score the second Stage-2 batch: one array task = one shard of batch2_out/, scored by
# score_batch2.sh (repair -> validity -> cif2jsonl -> graphs -> ChemGNN; the hull step
# runs afterwards on a login node). Outputs: batch2_score/shard_NNN/.
# Cost basis (first batch): validity 0.08 s per structure at 6 atoms
# to 0.7 s at 57 atoms; this batch averages 62 atoms per cell, 11,709 structures per
# shard, so about 3-5 core-hours per shard = 10-20 min on 32 cores; graphs 100 per second
# on 16 workers; inference minutes. Whole batch roughly 1,000 core-hours, 9 node-hours.
# Activate the env BEFORE submitting (sbatch --export=ALL passes this shell's environment):
#   conda activate crystal_LLaMA_new && sbatch score_batch2.slurm
# One shard only (the pilot):            sbatch --array=0 score_batch2.slurm
# Resubmit shards (stages are resumable): sbatch --array=7,23 score_batch2.slurm

set -euo pipefail
cd ${PROJECT_ROOT}/HIOP_LLLaMA/HIOP-LLaMA/scripts/structure_generation
echo "=== score_batch2 shard ${SLURM_ARRAY_TASK_ID} on $(hostname), ${SLURM_CPUS_PER_TASK} cpus, env ${CONDA_PREFIX:-unset} ==="
python -c "import torch, torch_geometric, pymatgen.core; print('torch', torch.__version__, 'pyg', torch_geometric.__version__, 'pymatgen ok')"
bash score_batch2.sh "${SLURM_ARRAY_TASK_ID}"
