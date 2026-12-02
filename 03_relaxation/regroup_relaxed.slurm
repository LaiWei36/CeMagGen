#!/bin/bash
#SBATCH --job-name=regroup_relaxed
#SBATCH --account=<allocation>
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128g
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-regroup-%j.out
# Regroup the MACE-relaxed near-hull structures per composition across all cells (regroup_relaxed.py; the plan
# of 2026-10-17). Input: umlip_nearhull_ids.csv from aggregate_umlip_relax.py. Activate an env with pymatgen in the
# submitting shell before sbatch (umlip has pymatgen 2026.10.2; crystal_LLaMA_new 2026.5.18), no in-script activation.
set -euo pipefail
export PYTHONNOUSERSITE=1
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
NEAR="${NEAR:-../batch2_score/umlip_relax/umlip_nearhull_ids.csv}"
OUT="${OUT:-../batch2_score/umlip_relax/regroup}"
echo "host $(hostname) start $(date); near ${NEAR} -> ${OUT}; env ${CONDA_PREFIX:-unset}"
python -c "import pymatgen.core; print('pymatgen', pymatgen.core.__version__)"
python regroup_relaxed.py --near "${NEAR}" --relax-root ../batch2_score/umlip_relax --out-dir "${OUT}" --workers "${SLURM_CPUS_PER_TASK}"
echo "end $(date)"
