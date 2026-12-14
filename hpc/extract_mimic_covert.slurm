#!/bin/bash
#SBATCH --job-name=cov_mimic_feat
#SBATCH --partition=main-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# CPU-only (scipy Welch + pandas; no GPU) -> no --gres so it backfills onto free CPU cores fast.
#
# COVERT MIMIC-IV 3-party feature extraction (ecg multiway 12x8 + labs + vitals, 1-yr mortality).
# Reads the cluster ~/data MIMIC-IV-ECG zip + MIMIC-IV hosp CSVs; writes mimic_features.npz.
# Submit from code/ (run_all.sh does):  sbatch hpc/extract_mimic_covert.slurm [COHORT_CAP]
cd "$SLURM_SUBMIT_DIR"                   # the code/ folder the job was submitted from
source hpc/env_stage.sh                  # the hccnet conda env on node-local scratch (needs numpy<2); sets PY
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "##### COVERT MIMIC feature extraction (cohort cap=${1:-5000}) #####"; date
COVERT_MIMIC_FEATURES=$HOME/data/mimic-iv/covert/mimic_features.npz \
  "$PY" -m experiments.extract_mimic_features --limit ${1:-5000} --workers 8
RC=$?; date; echo "exit code: $RC"
