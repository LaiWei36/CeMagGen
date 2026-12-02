#!/bin/bash
#SBATCH --job-name="cif_batch2"
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH -t 12:00:00
#SBATCH --constraint="projects"
#SBATCH --no-requeue
#SBATCH --account=<allocation>
#SBATCH --array=0-199%100

# Second Stage-2 batch: the 2,772 compositions of stage2_batch2.csv, every
# integer multiple of each reduced formula with 4-112 atoms (11,709 prompt cells,
# built by make_batch2_configs.py), 200 structures per cell (2,341,800 in all),
# deployed CIF-LLaMA weights only. One array task = one config shard
# (batch2_cfg_NNN.py) on one A100. The 200 shards are balanced by cell atoms x N;
# measured 3.8-4.9 h each (job 22122469, first 14 shards), so the 12 h request
# leaves a 2.4x margin and lets the scheduler backfill the tasks into short
# gaps (the first submission asked 48 h, the partition maximum, before the
# time was known). "%100" caps the simultaneously running tasks at
# 100 = two waves over the 400 GPUs of gpuA100x4 (chosen 2026-09-16);
# %200 makes it one wave, a lower cap eases queue pressure. The whole batch is
# roughly 1,000-2,000 A100-hours, at most 4,600.
# Activate the env BEFORE submitting:  conda activate crystal_LLaMA_new && sbatch gen_batch2.slurm
# Override the structures per cell:   N_PER_CELL=50 sbatch gen_batch2.slurm
#   (generate_structures.py takes N from this variable; the N_PER_CELL line in
#    the batch2_cfg files is documentation of the layout the shards were sized for)
# Resume a shard that hit the wall time (its JSONL is kept, only the missing
# samples are generated):            sbatch --array=137 gen_batch2.slurm
#
# Output per shard: batch2_out/shard_NNN/<Formula>_cifs.jsonl (no per-sample
# .cif files: millions of files would burden the filesystem; every downstream
# tool reads the JSONL). Copy batch2_out/ (JSONL only) and the slurm-*.out files
# back to CIF_LLaMA/structure_generation/ in the project tree when all tasks are done.

set -euo pipefail

SCRIPTS_DIR="${PROJECT_ROOT}/HIOP_LLLaMA/HIOP-LLaMA/scripts"
STRUCT_DIR="${SCRIPTS_DIR}/structure_generation"
MODEL_DIR="${SCRIPTS_DIR}/llama3-8b-cif-merged"          # the deployed June merge
ID=$(printf "%03d" "${SLURM_ARRAY_TASK_ID}")
OUT_DIR="${STRUCT_DIR}/batch2_out/shard_${ID}"
N_PER_CELL="${N_PER_CELL:-200}"
BATCH_SIZE="${BATCH_SIZE:-32}"      # sequences per generate() call; BATCH_SIZE=16 for a shard that hit a GPU OOM
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # less allocator fragmentation

cd "${STRUCT_DIR}"
mkdir -p "${OUT_DIR}"
echo "=== batch2 shard ${ID} | model ${MODEL_DIR} | N per cell ${N_PER_CELL} ==="
python -c "import torch, transformers; print('cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"

python generate_structures.py \
  --config "batch2_cfg_${ID}" \
  --scripts-dir "${SCRIPTS_DIR}" \
  --model-dir  "${MODEL_DIR}" \
  --out-dir    "${OUT_DIR}" \
  --n-per-cell "${N_PER_CELL}" \
  --batch-size "${BATCH_SIZE}" \
  --temperature 0.8 --top-p 0.90 --top-k 50 --repetition-penalty 1.05 \
  --max-new-tokens 4096 \
  --no-write-cifs \
  --resume

echo "=== shard ${ID} done: $(ls "${OUT_DIR}"/*_cifs.jsonl | wc -l) JSONL files under ${OUT_DIR} ==="
