#!/bin/bash
#SBATCH --job-name=cov_split
#SBATCH --partition=main-gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# CPU-only (reads the label CSV, seeded scikit-learn splits; no GPU).
#
# The controlled patient-level HCC split that stage2, stage3 and the OOF embedding extraction read:
# experiments.make_hcc_split at its defaults (horizon 12, seed 1234, 5 folds, test fraction 0.25), which
# writes splits/hcc_split_h12_seed1234.json in code/. The labels come from $HCCNET_DATA_DIR/labels/.
# Submit from code/ (run_all.sh does):  sbatch hpc/make_split_covert.slurm
cd "$SLURM_SUBMIT_DIR"                   # the code/ folder the job was submitted from
source hpc/env_stage.sh                  # the hccnet conda env on node-local scratch; sets PY
export PYTHONUNBUFFERED=1
echo "##### COVERT HCC split #####"; date
"$PY" -m experiments.make_hcc_split
RC=$?; date; echo "exit code: $RC"
[ "$RC" -eq 0 ] && [ -f splits/hcc_split_h12_seed1234.json ] || { echo "ERROR: splits/hcc_split_h12_seed1234.json not written"; exit 1; }
