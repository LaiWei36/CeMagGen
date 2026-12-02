#!/bin/bash
#SBATCH --job-name="formatcheck_score"
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64g
#SBATCH -t 2:00:00
#SBATCH --constraint="projects"
#SBATCH --no-requeue
#SBATCH --account=<allocation>

# Scores the held-out format check (formatcheck_june_gen.slurm) the way the batch was scored
# (decision B, 2026-10-05): the multiplicity-checked reader (cif_read_repair.py, 0.02 A,
# coordinates written at 5 decimals), then the four validity criteria of Antunes et al.
# (is_valid_paper.py, counted at the first criterion failed), plus the cell-range check.
# Rates are over ALL generated files. Run after all 8 generation tasks have finished.
# Activate the env BEFORE submitting (crystal_LLaMA_new); no conda activate here on purpose.
# Outputs (structure_generation/): formatcheck_june_results.csv (one row per file) and
# formatcheck_june_summary.txt; intermediates in formatcheck_june/score/.
# Local test: SCRIPTS=<mirror> STRUCT=<folder> EXPECT=<n> NCPU=4 bash formatcheck_june_score.slurm

set -euo pipefail

SCRIPTS="${SCRIPTS:-${PROJECT_ROOT}/HIOP_LLLaMA/HIOP-LLaMA/scripts}"
STRUCT="${STRUCT:-$SCRIPTS/structure_generation}"
EXPECT="${EXPECT:-35000}"
NCPU="${NCPU:-${SLURM_CPUS_PER_TASK:-8}}"
PIECE="${PIECE:-1000}"
GEN="$STRUCT/formatcheck_june"
W="$GEN/score"

log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p "$W/pieces"
cd "$STRUCT"
export SCRIPTS STRUCT W

log "1 convert the generator's records ($(cat "$GEN"/generated.rank0*.jsonl | wc -l) lines in $(ls "$GEN"/generated.rank0*.jsonl | wc -l) files)"
python "$STRUCT/formatcheck_june.py" convert --in-glob "$GEN/generated.rank0*.jsonl" \
    --expect "$EXPECT" --out "$W/heldout_cifs.jsonl"

log "2 reader (pieces of $PIECE files, $NCPU at a time)"
rm -f "$W"/pieces/p[0-9][0-9][0-9]*
split -l "$PIECE" -d -a 3 "$W/heldout_cifs.jsonl" "$W/pieces/p"
repair_one() {
    python "$STRUCT/cif_read_repair.py" --jsonl "$1" --out-jsonl "$1.repaired.jsonl" \
        --report "$1.report.csv" > "$1.repair.log" 2>&1 || { echo "reader FAILED on $1"; return 1; }
}
export -f repair_one
ls "$W"/pieces/p[0-9][0-9][0-9] | xargs -P "$NCPU" -I{} bash -c 'repair_one "$1"' _ {}
{ head -n 1 "$W/pieces/p000.report.csv"
  for f in "$W"/pieces/p[0-9][0-9][0-9].report.csv; do tail -n +2 "$f"; done; } > "$W/repair_report.csv"
log "   report rows $(($(wc -l < "$W/repair_report.csv") - 1)); resolved files kept $(cat "$W"/pieces/p[0-9][0-9][0-9].repaired.jsonl | wc -l)"

log "3 validity criteria on the resolved files"
valid_one() {
    if [ ! -s "$1.repaired.jsonl" ]; then           # every file of the piece was flagged by the reader
        echo "material_id,reason,bond_length_score" > "$1.verdicts.csv"; return 0
    fi
    python "$SCRIPTS/is_valid_paper.py" --jsonl "$1.repaired.jsonl" --log "$1.verdicts.csv" \
        > "$1.valid.log" 2>&1 || { echo "validity FAILED on $1"; return 1; }
}
export -f valid_one
ls "$W"/pieces/p[0-9][0-9][0-9] | xargs -P "$NCPU" -I{} bash -c 'valid_one "$1"' _ {}
{ echo "material_id,reason,bond_length_score"
  for f in "$W"/pieces/p[0-9][0-9][0-9].verdicts.csv; do tail -n +2 "$f"; done; } > "$W/verdicts.csv"
log "   verdict rows $(($(wc -l < "$W/verdicts.csv") - 1))"

log "4 summary"
python "$STRUCT/formatcheck_june.py" summarize --converted "$W/heldout_cifs.jsonl" \
    --report "$W/repair_report.csv" --verdicts "$W/verdicts.csv" \
    --out-csv "$STRUCT/formatcheck_june_results.csv" --out-summary "$STRUCT/formatcheck_june_summary.txt"
log "done: copy formatcheck_june_results.csv and formatcheck_june_summary.txt back to the project tree"
