#!/bin/bash
#SBATCH --job-name="formatcheck_june"
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH -t 8:00:00
#SBATCH --constraint="projects"
#SBATCH --no-requeue
#SBATCH --account=<allocation>
#SBATCH --array=0-7

# Held-out format check RERUN with the DEPLOYED CIF-LLaMA weights (the June 2026 merge).
# Replaces the January one-epoch checkpoint's check (decided 2026-09-16) and the unsubmitted
# scripts/crystal_llama_gen_json_8_gpus_june.sh (one 8-GPU node on gpuA100x8, 6 nodes in all;
# this array runs on gpuA100x4, 100 nodes).
# Decision A (2026-10-05): the batch's sampling settings, T 0.8, top-p 0.90, top-k 50,
# repetition penalty 1.05, 4,096 new tokens (the January check used top-p 0.95 and 2,048).
# Prompts: the same 35,000 held-out test files as the January check, test.txt lines 1-35000,
# one structure each; array task k takes lines 1+4375k .. 4375(k+1). Prompt builder and generation
# routine are the batch's (make_prompt_file.get_prompt, inference_merged_model.generate_cif_batch:
# left padding, <|end_of_text|> blocked, stop at <|end_of_cif|>). Seed = 0 + first line of each call.
# Expected time: about 2 h per task (January: 1.5 s per structure per A100); Delta charges elapsed
# time, so the 8 h limit costs nothing extra. A task that stops early is resubmitted alone with
#     sbatch --array=<k> formatcheck_june_gen.slurm
# and --skip_existing keeps the lines it already wrote.
# Activate the env BEFORE submitting (crystal_LLaMA_new); this script has no conda activate on purpose.
# Output: structure_generation/formatcheck_june/generated.rankNN.jsonl (NN = array task id).
# Next: sbatch formatcheck_june_score.slurm (CPU) when all 8 tasks have finished.
# Test without a GPU: DRY_RUN=1 SLURM_ARRAY_TASK_ID=3 bash formatcheck_june_gen.slurm

set -euo pipefail

SCRIPTS="${SCRIPTS:-${PROJECT_ROOT}/HIOP_LLLaMA/HIOP-LLaMA/scripts}"
STRUCT="${STRUCT:-$SCRIPTS/structure_generation}"
MODEL_DIR="$SCRIPTS/llama3-8b-cif-merged"              # the deployed June merge
TEST_FILE="${TEST_FILE:-$SCRIPTS/../dataset_crystal_cifs/test.txt}"
OUT_DIR="$STRUCT/formatcheck_june"
CHUNK=4375
BATCH_PROMPTS="${BATCH_PROMPTS:-16}"                  # prompts per generate() call; speed and memory only
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

K="${SLURM_ARRAY_TASK_ID:?run as an array task (sbatch) or set SLURM_ARRAY_TASK_ID}"
RANK=$(printf "%02d" "$K")
START=$(( 1 + K * CHUNK ))
END=$(( START + CHUNK - 1 ))

mkdir -p "$OUT_DIR"
echo "=== format check, task $K: test.txt lines $START-$END | model $MODEL_DIR | batch $BATCH_PROMPTS ==="
[ -f "$TEST_FILE" ] || { echo "STOP: no test file $TEST_FILE"; exit 2; }
[ -d "$MODEL_DIR" ] || { echo "STOP: no model folder $MODEL_DIR"; exit 2; }
NT=$(wc -l < "$TEST_FILE")
[ "$NT" -ge "$END" ] || { echo "STOP: test file has $NT lines, fewer than $END"; exit 2; }

CMD=(python "$SCRIPTS/inference_merged_model_batch.py"
     --model_dir "$MODEL_DIR"
     --test_file "$TEST_FILE"
     --out_dir "$OUT_DIR"
     --out_file "$OUT_DIR/generated.rank${RANK}.jsonl"
     --start "$START" --end "$END"
     --batch_prompts "$BATCH_PROMPTS" --n_samples 1
     --do_sample --temperature 0.8 --top_p 0.90 --top_k 50 --repetition_penalty 1.05
     --max_new_tokens 4096 --seed 0
     --skip_existing)

if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi

echo "python: $(which python)"
python -c "import torch, transformers; print('cuda', torch.cuda.is_available(), 'torch', torch.__version__, 'transformers', transformers.__version__)"
"${CMD[@]}"
echo "=== task $K done: $(wc -l < "$OUT_DIR/generated.rank${RANK}.jsonl") records in generated.rank${RANK}.jsonl (expected $CHUNK) ==="
