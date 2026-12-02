#!/bin/bash
# Cap-40 harvest for the directions-map redo (2026-09-15).
#   sbatch run_harvest40.slurm
# Deployed baseline model, unchanged weights. One restricted pool:
# prefix "Ce", whitelist {Ce,Co,Fe,Cu}, max_atoms=40 (the trained sequence
# limit), 500,000 kept samples. Artifact control moved from the length cap
# to the post-filters of directions_map_v2.py (run LOCALLY on the copied
# pool; this job only generates).
#
# Copy back to the project tree afterward (data flows from the cluster only):
#   gen_ce_focus40_500k.csv  and the slurm-*.out of this job
#   -> the folder of the composition model
#
#SBATCH --job-name="harvest40"
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH -t 4:00:00
#SBATCH --account=<allocation>

set -euo pipefail

T=0.8
SEED=0
N="${N:-500000}"
MAXATOMS=40
CKPT_B="ckpt_phase_b_v11_base/best.pt"
[[ -f "$CKPT_B" ]] || { echo "ERROR: missing $CKPT_B"; exit 1; }

echo "=== Cap-40 harvest | deployed baseline | T=$T seed=$SEED n=$N max_atoms=$MAXATOMS ==="
# Note: at the whitelist+prefix setting roughly 4 raw draws are needed per
# kept sample (July run: 79,321 raw for 20,000 kept), hence the 4 h wall.
python -u generate.py --ckpt "$CKPT_B" --n "$N" --temperature $T --seed $SEED \
    --prefix "Ce" --elements Ce,Co,Fe,Cu --max_atoms "$MAXATOMS" \
    --out "gen_ce_focus40_500k.csv"
echo "=== done: gen_ce_focus40_500k.csv ==="
echo "    next (LOCAL, after copying the pool back): python directions_map_v2.py"
echo "    --generated gen_ce_focus40_500k.csv --comp_broad .../out_v11/comp_broad.csv"
echo "    --magnet_nnk .../out_v11/magnet_nnk.csv --out_prefix directions_ce_focus40"
