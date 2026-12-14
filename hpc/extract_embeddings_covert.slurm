#!/bin/bash
#SBATCH --job-name=cov_embed_ft
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
#
# COVERT OOF leak-free fine-tuned-backbone embedding extraction as a PROPER SLURM job
# (not a login-node process). Forwards run on the GPU; the MONAI transform stays CPU.
# Submit from code/ (run_all.sh does):  sbatch hpc/extract_embeddings_covert.slurm
CODE="$SLURM_SUBMIT_DIR"                 # the code/ folder the job was submitted from
cd "$CODE"
source hpc/env_stage.sh                  # the hccnet conda env on node-local scratch; sets PY
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
echo "##### GPU #####"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
echo "##### COVERT OOF FT EMBEDDING EXTRACTION #####"; date
COVERT_HCC_FEATURES=$CODE/hcc_embeddings.npz \
  "$PY" -u -m experiments.extract_hcc_embeddings_ft --device cuda
RC=$?; date; echo "exit code: $RC"
ls -la "$CODE/hcc_embeddings.npz" 2>&1
echo "##### DONE #####"
