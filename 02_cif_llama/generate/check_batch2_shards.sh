#!/bin/bash
# check_batch2_shards.sh -- which shards of the second Stage-2 batch need resubmitting,
# and whether THIS shell is fit to submit them.
#
# Run on a Delta login node, in the shell you will run sbatch from, from the batch folder:
#   conda activate crystal_LLaMA_new
#   cd ${PROJECT_ROOT}/HIOP_LLLaMA/HIOP-LLaMA/scripts/structure_generation
#   bash check_batch2_shards.sh          # four views + the resubmit line
#   bash check_batch2_shards.sh ids      # only the comma list of shards to resubmit
#
# Read-only: it submits nothing. Views:
#   0. environment of this shell: sbatch --export=ALL hands the tasks the SUBMITTING
#      shell's environment, so a wrong conda env or a stray PYTHONPATH kills every task
#      at import time after its queue wait (2026-09-23: jobs 22131122 and 22216377 died
#      that way, "No module named 'transformers'" and "numpy.dtype size changed"). The
#      test repeats the generator's own import block on the login node (no GPU needed).
#   1. scheduler (sacct): tasks whose LATEST attempt, in job 22122469 or any
#      resubmission named cif_batch2, ended in a state other than COMPLETED
#      (FAILED = a GPU OOM, TIMEOUT, CANCELLED,
#      NODE_FAIL ...), with exit code, elapsed time and node.
#   2. disk (the authority): JSONL lines in batch2_out/shard_NNN/ against the
#      "N structures" of batch2_cfg_NNN.py; a short shard that is neither
#      running nor pending (squeue -r, one line per array element) is the one
#      to resubmit. This catches failures under any job id, tasks that left no
#      log, and a COMPLETED task that is short on disk.
#   3. reason: the latest slurm-<job>_<task>.out of each shard to resubmit,
#      classified (OOM / TIMEOUT / CANCELLED / NODE_FAIL / import-error / python-error)
#      with the last "[i/total] done" progress line.
# Resubmission: --resume keeps what a shard wrote,
# BATCH_SIZE=16 is the fix for the GPU OOM; needs the new gen_batch2.slurm (the
# one with the BATCH_SIZE line) on the cluster, which this script checks.
set -uo pipefail
cd "$(dirname "$0")"

ACCT_USER="${ACCT_USER:-$USER}"
JOB_NAME="${JOB_NAME:-cif_batch2}"
SINCE="${SINCE:-2026-09-16}"
NSHARDS="${NSHARDS:-200}"
ENV_NAME="${ENV_NAME:-crystal_LLaMA_new}"
SCRIPTS_DIR="$(cd .. && pwd)"        # the shared HIOP-LLaMA scripts tree, parent of this folder
MODE="${1:-all}"

# Shards now in the queue (running or pending), one array element per line.
queued=" $(squeue -u "$ACCT_USER" --name="$JOB_NAME" -r -h -o '%K' 2>/dev/null | tr '\n' ' ') "

# Disk completeness table: task  lines_on_disk  expected  queued|idle
disk_table=$(for k in $(seq 0 $((NSHARDS - 1))); do
    id=$(printf '%03d' "$k")
    exp=$(grep -o -E '[0-9]+ structures' "batch2_cfg_${id}.py" 2>/dev/null | head -1 | cut -d' ' -f1)
    act=$(cat "batch2_out/shard_${id}"/*_cifs.jsonl 2>/dev/null | wc -l)
    case "$queued" in *" $k "*) q=queued ;; *) q=idle ;; esac
    echo "$k $act ${exp:-0} $q"
done)
resubmit=$(echo "$disk_table" | awk '$2 < $3 && $4 == "idle" {print $1}' | paste -sd,)

if [ "$MODE" = "ids" ]; then
    echo "$resubmit"
    exit 0
fi

echo "== 0. Environment of THIS shell (sbatch --export=ALL passes it to every task) =="
env_ok=yes
case "${CONDA_PREFIX:-}" in
    */"$ENV_NAME") echo "   conda env: $CONDA_PREFIX  ok" ;;
    *) echo "   WARNING: CONDA_PREFIX is '${CONDA_PREFIX:-unset}', expected .../$ENV_NAME: run 'conda activate $ENV_NAME' first"; env_ok=no ;;
esac
if [ -n "${PYTHONPATH:-}" ]; then
    echo "   WARNING: PYTHONPATH is set to '$PYTHONPATH': it can shadow the env's packages (numpy!); 'unset PYTHONPATH' in this shell"
    env_ok=no
fi
echo "   python: $(command -v python 2>/dev/null || echo 'not found')"
python - "$SCRIPTS_DIR" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import numpy, torch, transformers
print(f"   numpy {numpy.__version__} from {numpy.__file__}")
print(f"   torch {torch.__version__}, transformers {transformers.__version__}")
from make_prompt_file import get_prompt
from inference_merged_model import generate_cif_batch
from create_cifs_batch import cell_composition, ensure_end_token
from pymatgen.core import Composition
print("   CIF-LLaMA core import (the generator's own import block): ok")
PY
if [ $? -ne 0 ]; then
    echo "   WARNING: the import test FAILED (message above): tasks submitted from this shell would die at start"
    env_ok=no
fi
echo

echo "== 1. Scheduler view: latest attempt per array task, jobs named $JOB_NAME since $SINCE (sacct) =="
acct=$(sacct -u "$ACCT_USER" --name="$JOB_NAME" -S "$SINCE" -X -n -P \
       --format=JobID,State,ExitCode,Elapsed,NodeList 2>/dev/null)
if [ -z "$acct" ]; then
    echo "   (sacct returned nothing: not on the cluster, or no job of that name since $SINCE)"
else
    echo "$acct" | awk -F'|' '$1 ~ /_[0-9]+$/ {split($1, a, "_"); st[a[2]] = $2}
        END {for (k in st) {s = st[k]; sub(/ .*/, "", s); n[s]++}
             for (s in n) printf "   %-12s %d tasks\n", s, n[s]}' | sort
    echo "   tasks whose latest attempt did not complete:"
    echo "$acct" | awk -F'|' '$1 ~ /_[0-9]+$/ {split($1, a, "_"); k = a[2]; st[k] = $2; ex[k] = $3; el[k] = $4; nd[k] = $5; jb[k] = a[1]}
        END {for (k in st) if (st[k] !~ /^(COMPLETED|RUNNING|PENDING|COMPLETING)/)
                 printf "   task %3d  %-20s exit %-5s %10s  %-14s job %s\n", k, st[k], ex[k], el[k], nd[k], jb[k]}' \
        | sort -k2,2n
fi
echo

echo "== 2. Disk view: lines in batch2_out/shard_NNN/*_cifs.jsonl against the config count =="
echo "$disk_table" | awk '$2 < $3 {printf "   shard %03d: %6d of %6d  %s\n", $1, $2, $3, $4}
                          $2 > $3 {printf "   shard %03d: %6d of %6d  OVER the expected count: check for a duplicate run\n", $1, $2, $3}'
echo "$disk_table" | awk '{if ($2 >= $3) c++; else if ($4 == "queued") q++; else r++}
    END {printf "   complete on disk %d | short but queued or running %d | short and idle (resubmit) %d | total %d\n", c + 0, q + 0, r + 0, NR}'
echo

echo "== 3. Reason, from the latest slurm-<job>_<task>.out of each shard to resubmit =="
if [ -z "$resubmit" ]; then
    echo "   nothing to resubmit"
else
    for k in ${resubmit//,/ }; do
        f=$(ls -t slurm-[0-9]*_"${k}".out 2>/dev/null | head -1)
        if [ -z "$f" ]; then
            echo "   task $k: no log found (never started, or the log is elsewhere)"
            continue
        fi
        why="python-error or unclear: read the log"
        if   grep -q -E 'OutOfMemoryError|CUDA out of memory' "$f"; then why="OOM (GPU): resubmit with BATCH_SIZE=16"
        elif grep -q 'DUE TO TIME LIMIT' "$f";                    then why="TIMEOUT: resubmit as is, --resume keeps its structures"
        elif grep -q -E 'ModuleNotFoundError|Could not import the CIF-LLaMA core' "$f"; then why="IMPORT ERROR at start (submitting shell's environment): fix the shell, then resubmit"
        elif grep -q 'CANCELLED' "$f";                            then why="CANCELLED"
        elif grep -q -i 'node fail' "$f";                         then why="NODE_FAIL: resubmit as is"
        elif grep -q 'Traceback' "$f";                            then why="python-error (not OOM): read the log before resubmitting"
        fi
        prog=$(grep -o -E '\[[0-9]+/[0-9]+\] done' "$f" | tail -1)
        echo "   task $k: $why | last progress ${prog:-none} | $f"
    done
fi
echo

echo "== Resubmit =="
if grep -q 'BATCH_SIZE' gen_batch2.slurm 2>/dev/null; then
    echo "   gen_batch2.slurm here is the new one (has the BATCH_SIZE line): ok"
else
    echo "   WARNING: gen_batch2.slurm here is the OLD script (no BATCH_SIZE line): upload the new one first"
    env_ok=no
fi
if grep -q -- '--resume' generate_structures.py 2>/dev/null; then
    echo "   generate_structures.py here supports --resume: ok"
else
    echo "   WARNING: generate_structures.py here has no --resume: upload the new one first"
    env_ok=no
fi
if [ -z "$resubmit" ]; then
    echo "   nothing to resubmit"
elif [ "$env_ok" = yes ]; then
    echo "   all checks passed; from THIS shell run:"
    echo "   BATCH_SIZE=16 sbatch --array=$resubmit gen_batch2.slurm"
else
    echo "   DO NOT submit from this shell until the WARNING lines above are fixed. The line, once they are:"
    echo "   BATCH_SIZE=16 sbatch --array=$resubmit gen_batch2.slurm"
fi
