#!/bin/bash
#SBATCH --job-name=cov_p2_decoder
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#
# COVERT stage-2 decoder pretrain: RUNS IN THE COVERT-OWNED FORK, never the HCCNet deposit.
# Label-free SSL (sequence-order); excludes the held-out test patients via the controlled split.
# Reads/writes COVERT results dir; loads the SSL backbone seeded there.
#   Usage (submit from code/, as run_all.sh does): sbatch hpc/stage2_decoder_covert.slurm [GROUP]  (dwi|t1iop)
GROUP="${1:-dwi}"; ARCH="femto"
case "$GROUP" in
  dwi)   MODLIST="DWI_b0 DWI_b150 DWI_b400 DWI_b800" ;;
  t1iop) MODLIST="T1W_IP T1W_OOP T2W_TES T2W_TEL" ;;
  *) echo "unknown GROUP '$GROUP' (use dwi|t1iop)"; exit 1 ;;
esac
TAG="${GROUP}_${ARCH}_paper"
CODE="$SLURM_SUBMIT_DIR"                 # the code/ folder the job was submitted from
FORK=$CODE/hccnet_pipeline              # the COVERT-owned fork of the HCCNet pipeline
RESULTS=$CODE/results
export COVERT_SPLIT_FILE=$CODE/splits/hcc_split_h12_seed1234.json
export COVERT_LABEL_FILE=labels_12months.csv     # (pretrain phase uses lirads.csv; harmless here)
source "$CODE/hpc/env_stage.sh"         # the hccnet conda env on node-local scratch; torchrun from its bin/
cd $FORK
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
NEED=$RESULTS/model_weights/weights_dinopretrain_${TAG}.pth
if [ ! -f "$NEED" ]; then echo "ABORT: missing SSL backbone $NEED"; exit 1; fi
echo "##### GPU #####"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
echo "##### COVERT STAGE 2 DECODER (fork): group=$GROUP tag=$TAG split=$COVERT_SPLIT_FILE #####"; date
torchrun --standalone --nproc_per_node=1 pretrain.py \
  --paper --distributed --loss-fn bce --arch $ARCH \
  --mod-list $MODLIST --batch-size 4 \
  --run-tag $TAG --suffix ${TAG}_te \
  --results-dir $RESULTS
RC=$?; date; echo "torchrun exit code: $RC"
OUT=$RESULTS/model_weights/weights_decoderpretrain_${TAG}.pth
if [ -f "$OUT" ]; then echo "HANDOFF OK: $(basename $OUT)"; else echo "ERROR: handoff $OUT not created"; fi
echo "##### COVERT STAGE 2 DONE #####"
