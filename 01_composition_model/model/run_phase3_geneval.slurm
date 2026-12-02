#!/bin/bash
# Phase 3 — GENERATE + EVALUATE one arm at T=0.8 (V1-final pool suite).
#   sbatch run_phase3_geneval.slurm baseline
#   sbatch run_phase3_geneval.slurm large
# Run AFTER run_phase3_train.slurm for the same arm.
#
#SBATCH --job-name="eval_t"
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH -t 1:00:00
#SBATCH --account=<allocation>

set -euo pipefail

ARM="${1:-}"
case "$ARM" in
  baseline) SUF=base ;;
  large)    SUF=25m  ;;
  *) echo "usage: sbatch run_phase3_geneval.slurm {baseline|large}"; exit 2 ;;
esac

DATA="${DATA:-../v1_dataset_pipeline/data/v1.1_frozen_2026-07-22}"
T=0.8
SEED=0
# Harvest-pool cell-size cap. RE-TM prototypes reduce to <=20 atoms (2:17=19,
# 6:13:1=20); substituted/hand-list Cu variants reach ~24 (e.g. Ce4Co19Cu=24).
# max_atoms=26 keeps the full physical set with headroom and removes the
# constrained-decoding artifact tail (half the uncapped combo pool sat at 34-40
# atoms, jammed against the old cap). Applied to the HARVEST pools only.
MAXATOMS="${MAXATOMS:-26}"
# max_atoms=26 cuts the hard-whitelist pools' raw->kept yield ~3x, so request a
# bigger sample target for them; generation stops at its internal round budget and
# nets ~15-20k kept. gen_ce (no whitelist) keeps its high yield -> stays at 20000.
NHARVEST="${NHARVEST:-40000}"
CKPT_A="ckpt_phase_a_v11_${SUF}/best.pt"
CKPT_B="ckpt_phase_b_v11_${SUF}/best.pt"
for f in "$CKPT_A" "$CKPT_B" "$DATA/magnet_nnk.csv" "$DATA/comp_broad.csv"; do
  [[ -f "$f" ]] || { echo "ERROR: missing $f — run training (and freeze) first"; exit 1; }
done

echo "=== Phase 3 GEN+EVAL | arm=$ARM  T=$T  suffix=$SUF  MAXATOMS(harvest)=$MAXATOMS ==="

# --- generation suite (seed 0; compounds-only via generate.py default min_elements=2) ---
# gen_a / gen_b are the unconditional EVALUATION pools — kept at the default
# max_atoms=40 so their novelty/holdout metrics stay comparable to the A/B decision.
echo "--- gen_a: pretrain-only 100k unconditional (fine-tuning-shift baseline) ---"
python -u generate.py --ckpt "$CKPT_A" --n 100000 --temperature $T --seed $SEED --out "gen_a_${SUF}.csv"
echo "--- gen_b: fine-tuned 100k unconditional (V1-final analog) ---"
python -u generate.py --ckpt "$CKPT_B" --n 100000 --temperature $T --seed $SEED --out "gen_b_${SUF}.csv"

# --- harvest pools for Phase 4 — cell-size capped at $MAXATOMS atoms ---
echo "--- gen_ce: Ce-prefix 20k (harvest; max_atoms=$MAXATOMS) ---"
python -u generate.py --ckpt "$CKPT_B" --n 20000 --temperature $T --seed $SEED --prefix "Ce" \
    --max_atoms "$MAXATOMS" --out "gen_ce_${SUF}.csv"
echo "--- gen_focus: {Ce,Co,Fe,Cu} whitelist (harvest; max_atoms=$MAXATOMS, n=$NHARVEST) ---"
python -u generate.py --ckpt "$CKPT_B" --n "$NHARVEST" --temperature $T --seed $SEED --elements Ce,Co,Fe,Cu \
    --max_atoms "$MAXATOMS" --out "gen_focus_${SUF}.csv"
echo "--- gen_ce_focus: Ce-prefix + whitelist (harvest; max_atoms=$MAXATOMS, n=$NHARVEST) ---"
python -u generate.py --ckpt "$CKPT_B" --n "$NHARVEST" --temperature $T --seed $SEED --prefix "Ce" --elements Ce,Co,Fe,Cu \
    --max_atoms "$MAXATOMS" --out "gen_ce_focus_${SUF}.csv"

# --- evaluation (dual-reference novelty for gen_b; Magnet-NNk for all pools) ---
echo "--- evaluate ---"
python -u evaluate.py --generated "gen_b_${SUF}.csv"        --reference "$DATA/magnet_nnk.csv" --report "eval_b_${SUF}.md"
python -u evaluate.py --generated "gen_b_${SUF}.csv"        --reference "$DATA/comp_broad.csv" --report "eval_b_vs_broad_${SUF}.md"
python -u evaluate.py --generated "gen_a_${SUF}.csv"        --reference "$DATA/magnet_nnk.csv" --report "eval_a_${SUF}.md"
python -u evaluate.py --generated "gen_ce_${SUF}.csv"       --reference "$DATA/magnet_nnk.csv" --report "eval_ce_${SUF}.md"
python -u evaluate.py --generated "gen_focus_${SUF}.csv"    --reference "$DATA/magnet_nnk.csv" --report "eval_focus_${SUF}.md"
python -u evaluate.py --generated "gen_ce_focus_${SUF}.csv" --reference "$DATA/magnet_nnk.csv" --report "eval_ce_focus_${SUF}.md"

# optional overfit probe for the large arm: also score the FINAL (last.pt) fine-tune
if [[ "$ARM" == "large" && -f "ckpt_phase_b_v11_${SUF}/last.pt" ]]; then
  echo "--- overfit probe: last.pt vs best.pt (large arm) ---"
  python -u generate.py --ckpt "ckpt_phase_b_v11_${SUF}/last.pt" --n 100000 --temperature $T --seed $SEED --out "gen_b_${SUF}_last.csv"
  python -u evaluate.py --generated "gen_b_${SUF}_last.csv" --reference "$DATA/magnet_nnk.csv" --report "eval_b_${SUF}_last.md"
fi

echo "=== GEN+EVAL done | harvest pools capped at $MAXATOMS atoms; eval_*_${SUF}.md written ==="
echo "    (baseline is V1.1-final — only 'baseline' needs re-running for the harvest)"
