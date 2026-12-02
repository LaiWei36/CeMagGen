#!/bin/bash
#SBATCH --job-name="c_training"
#SBATCH --partition=gpuH200x8            
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96               
#SBATCH --mem=2000G
#SBATCH --account=<allocation>         
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -t 25:00:00

cd ${PROJECT_ROOT}/HIOP_LLLaMA/HIOP-LLaMA/scripts

# Threading / NUMA settings for Intel Xeon Platinum 8558 (4 NUMA domains)
export OMP_NUM_THREADS=10
export MKL_NUM_THREADS=10
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Recommended for NCCL on H200 NVLink
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0               # keep InfiniBand enabled if available

# Make sure LD_LIBRARY_PATH puts the conda lib directory first, 
# otherwise the system libstdc++ can still win at runtime.
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=8 \
  train_lora_cif.py
