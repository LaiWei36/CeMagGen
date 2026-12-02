#!/bin/bash
#SBATCH --job-name="prepare_length"
#SBATCH --partition=cpu                 
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128             # use all 128 cores on the node
#SBATCH --mem=200G                      # dataset + overhead; well within 256GB
#SBATCH --account=<allocation>        
#SBATCH --no-requeue
#SBATCH -t 02:00:00                     # 2 hours should be plenty

cd ${PROJECT_ROOT}/HIOP_LLLaMA/HIOP-LLaMA/scripts

# Threading settings for AMD EPYC 7763
export OMP_NUM_THREADS=128
export MKL_NUM_THREADS=128


python prepare_length.py
