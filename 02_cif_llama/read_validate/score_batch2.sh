#!/bin/bash
# score_batch2.sh -- score ONE shard of the second Stage-2 batch, end to end except the hull.
#
#   bash score_batch2.sh <shard 0-199>          (score_batch2.slurm calls this for every array task)
#
# Stages, per shard:
#   1  repair    cif_read_repair.py on every <F>_cifs.jsonl of batch2_out/shard_NNN
#                -> repaired/<F>_cifs_repaired.jsonl + repaired/<F>_repair_report.csv
#                (one report row per INPUT record = the denominators; unresolved records
#                are dropped from the repaired JSONL, as in the first batch)
#   2  validity  is_valid_paper.py on every repaired JSONL -> verdicts/<F>_verdicts.csv
#                (the files are cut into pieces of PIECE records first so that one
#                4,000-record formula does not serialise a 32-core task; pieces are
#                merged back per formula, so the verdict files look exactly like the
#                first batch's and feed compare_to_prototype.py --verdicts unchanged)
#   3  cif2jsonl the shard's repaired records, --check-stoichiometry -> raw/generated_cifs.jsonl
#   4  graphs    dataset_mp_generated.py --vocab-jsonl <training vocabulary> -> dataset/
#   5  ChemGNN   chemgnn_inference.py -> predictions/prediction_results.data
#                (aborts unless the log says "node-feature dims MATCH")
# The hull step (deltaE_ref.py, Materials Project hull) is NOT here: it needs the network, so it
# runs once on a login node over the unique compositions of all shards.
#
# Every stage is resumable: an output that exists with the right record count is kept.
# Stages 3-5 run with the shared scripts/ tree as working directory because those tools
# use bare sibling imports; every output path is absolute, nothing is written into scripts/.
#
# Overrides (environment): STAGES=12 (run only these stages), NCPU (default
# SLURM_CPUS_PER_TASK or 8), PIECE (records per validity piece, default 400),
# SCRIPTS / STRUCT / IN_ROOT / OUT_ROOT / VOCAB / MODEL (paths, for tests).
set -euo pipefail

K="${1:?usage: score_batch2.sh <shard 0-199>}"
ID=$(printf '%03d' "$K")
SCRIPTS="${SCRIPTS:-${PROJECT_ROOT}/HIOP_LLLaMA/HIOP-LLaMA/scripts}"
STRUCT="${STRUCT:-$SCRIPTS/structure_generation}"
IN="${IN_ROOT:-$STRUCT/batch2_out}/shard_$ID"
OUT="${OUT_ROOT:-$STRUCT/batch2_score}/shard_$ID"
VOCAB="${VOCAB:-$SCRIPTS/dataset_mp/mp_dataset.jsonl}"
MODEL="${MODEL:-$SCRIPTS/Results/ChemGNN_06_22_2026_2/best_model.pt}"
NCPU="${NCPU:-${SLURM_CPUS_PER_TASK:-8}}"
PIECE="${PIECE:-400}"
STAGES="${STAGES:-12345}"
CUTOFF=7            # must equal dataset_mp_generated.GAUSSIAN_DMAX

log() { echo "[$(date '+%F %T')] shard $ID: $*"; }
nlines() { if [ -f "$1" ]; then wc -l < "$1"; else echo 0; fi; }
rows() { local n; n=$(nlines "$1"); echo $((n > 0 ? n - 1 : 0)); }   # CSV rows without header

[ -d "$IN" ] || { echo "no input folder $IN"; exit 2; }
mkdir -p "$OUT"/repaired "$OUT"/verdicts/pieces "$OUT"/raw "$OUT"/dataset "$OUT"/predictions "$OUT"/logs
export OUT STRUCT SCRIPTS
log "start; input $IN ($(ls "$IN"/*_cifs.jsonl | wc -l) formula files, $(cat "$IN"/*_cifs.jsonl | wc -l) records); $NCPU cores; stages $STAGES"

# ---------------------------------------------------------------- 1. repair
repair_one() {
    local f="$1" F rep csv
    F=$(basename "$f" _cifs.jsonl)
    rep="$OUT/repaired/${F}_cifs_repaired.jsonl"
    csv="$OUT/repaired/${F}_repair_report.csv"
    if [ -f "$rep" ] && [ -s "$csv" ] && [ "$(($(wc -l < "$csv") - 1))" -eq "$(wc -l < "$f")" ]; then
        return 0
    fi
    python "$STRUCT/cif_read_repair.py" --jsonl "$f" --out-jsonl "$rep" --report "$csv" \
        > "$OUT/logs/repair_${F}.log" 2>&1 || { echo "repair FAILED for $F (logs/repair_${F}.log)"; return 1; }
}
export -f repair_one
if [[ "$STAGES" == *1* ]]; then
    log "stage 1 repair"
    ls "$IN"/*_cifs.jsonl | xargs -P "$NCPU" -I{} bash -c 'repair_one "$1"' _ {}
    log "stage 1 done: $(cat "$OUT"/repaired/*_cifs_repaired.jsonl | wc -l) repaired records kept of $(cat "$IN"/*_cifs.jsonl | wc -l)"
fi

# ---------------------------------------------------------------- 2. validity
validate_piece() {
    local p="$1" out="$1.csv"
    if [ -s "$out" ] && [ "$(($(wc -l < "$out") - 1))" -eq "$(wc -l < "$p")" ]; then
        return 0
    fi
    python "$SCRIPTS/is_valid_paper.py" --jsonl "$p" --log "$out" > "$p.log" 2>&1 \
        || { echo "validity FAILED for $p ($p.log)"; return 1; }
}
export -f validate_piece
if [[ "$STAGES" == *2* ]]; then
    log "stage 2 validity (pieces of $PIECE records)"
    todo=()
    for rep in "$OUT"/repaired/*_cifs_repaired.jsonl; do
        F=$(basename "$rep" _cifs_repaired.jsonl)
        v="$OUT/verdicts/${F}_verdicts.csv"
        if [ -s "$v" ] && [ "$(rows "$v")" -eq "$(nlines "$rep")" ]; then continue; fi
        todo+=("$F")
        rm -f "$OUT/verdicts/pieces/${F}.part"*
        split -l "$PIECE" -d -a 3 "$rep" "$OUT/verdicts/pieces/${F}.part"
    done
    if [ "${#todo[@]}" -gt 0 ]; then
        ls "$OUT"/verdicts/pieces/*.part[0-9][0-9][0-9] | xargs -P "$NCPU" -I{} bash -c 'validate_piece "$1"' _ {}
        for F in "${todo[@]}"; do
            v="$OUT/verdicts/${F}_verdicts.csv"
            { echo "material_id,reason,bond_length_score"
              for c in "$OUT"/verdicts/pieces/"${F}".part[0-9][0-9][0-9].csv; do tail -n +2 "$c"; done; } > "$v"
            [ "$(rows "$v")" -eq "$(nlines "$OUT/repaired/${F}_cifs_repaired.jsonl")" ] \
                || { echo "verdict count mismatch for $F"; exit 1; }
        done
        rm -f "$OUT"/verdicts/pieces/*.part[0-9][0-9][0-9] "$OUT"/verdicts/pieces/*.part[0-9][0-9][0-9].csv "$OUT"/verdicts/pieces/*.part[0-9][0-9][0-9].log
    fi
    log "stage 2 done: valid $(cat "$OUT"/verdicts/*_verdicts.csv | grep -c ',valid,') of $(cat "$OUT"/repaired/*_cifs_repaired.jsonl | wc -l) repaired"
fi

# ---------------------------------------------------------------- 3. cif2jsonl
ALL="$OUT/raw/shard_${ID}_repaired.jsonl"
GEN="$OUT/raw/generated_cifs.jsonl"
if [[ "$STAGES" == *3* ]]; then
    log "stage 3 cif2jsonl (--check-stoichiometry)"
    cat "$OUT"/repaired/*_cifs_repaired.jsonl > "$ALL"
    if [ -s "$GEN" ] && grep -q "records written" "$OUT/logs/a_cif2jsonl.log" 2>/dev/null \
       && [ "$(nlines "$GEN")" -eq "$(grep -o -E 'records written: [0-9]+' "$OUT/logs/a_cif2jsonl.log" | grep -o -E '[0-9]+$')" ]; then
        log "stage 3 kept (already complete)"
    else
        ( cd "$SCRIPTS" && python cif2jsonl.py --cif-jsonl "$ALL" --out-dir "$OUT/raw" \
              --out-name generated_cifs.jsonl --check-stoichiometry ) > "$OUT/logs/a_cif2jsonl.log" 2>&1
    fi
    log "stage 3 done: $(grep -E 'records written|skipped' "$OUT/logs/a_cif2jsonl.log" | tr -s ' ' | paste -sd';')"
fi

# ---------------------------------------------------------------- 4. graphs
if [[ "$STAGES" == *4* ]]; then
    log "stage 4 graphs (vocabulary $VOCAB)"
    if [ -f "$OUT/dataset/processed/data.pt" ]; then
        log "stage 4 kept (data.pt exists)"
    else
        ( cd "$SCRIPTS" && python dataset_mp_generated.py --jsonl "$GEN" --vocab-jsonl "$VOCAB" \
              --root "$OUT/dataset" --cutoff "$CUTOFF" --num-workers "$NCPU" ) > "$OUT/logs/b_dataset.log" 2>&1
    fi
    log "stage 4 done: $(grep -E 'Number of graphs' "$OUT/logs/b_dataset.log" | tr -s ' ')"
fi

# ---------------------------------------------------------------- 5. ChemGNN
PRED="$OUT/predictions/prediction_results.data"
if [[ "$STAGES" == *5* ]]; then
    log "stage 5 ChemGNN inference"
    if [ -s "$PRED" ] && [ "$(nlines "$PRED")" -eq "$(nlines "$GEN")" ]; then
        log "stage 5 kept (predictions complete)"
    else
        ( cd "$SCRIPTS" && CHEMGNN_DATASET_ROOT="$OUT/dataset" CHEMGNN_MODEL_PATH="$MODEL" \
              CHEMGNN_OUTPUT_FOLDER="$OUT/predictions" python chemgnn_inference.py ) > "$OUT/logs/c_inference.log" 2>&1
        grep -q "node-feature dims MATCH" "$OUT/logs/c_inference.log" \
            || { echo "STOP: node-feature dims did not MATCH the checkpoint (wrong vocabulary)"; exit 4; }
    fi
    log "stage 5 done: $(nlines "$PRED") predictions"
fi

# ---------------------------------------------------------------- summary
{
    echo "shard,input_records,repaired_kept,valid,cif2jsonl_written,graphs,predictions"
    echo "$ID,$(cat "$IN"/*_cifs.jsonl | wc -l),$(cat "$OUT"/repaired/*_cifs_repaired.jsonl 2>/dev/null | wc -l),$(cat "$OUT"/verdicts/*_verdicts.csv 2>/dev/null | grep -c ',valid,'),$(nlines "$GEN"),$(grep -o -E 'Number of graphs *: *[0-9]+' "$OUT/logs/b_dataset.log" 2>/dev/null | grep -o -E '[0-9]+$'),$(nlines "$PRED")"
} > "$OUT/shard_${ID}_summary.csv"
log "finished: $(tail -1 "$OUT/shard_${ID}_summary.csv")"
