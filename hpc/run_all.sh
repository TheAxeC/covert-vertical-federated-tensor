#!/bin/bash
# One command to reproduce COVERT end to end from scratch on a SLURM cluster - every reported number.
# Submits the controlled HCC split job, the full HCC imaging chain (per modality group: DINO SSL pretrain ->
# SSL-decoder pretrain -> supervised finetune -> one leak-free OOF embedding extract, afterok-chained), the
# independent MIMIC feature job, and a FINAL analysis job (afterok both features) that emits both datasets' tables,
# the paste-ready macro block, and the seed-level bootstrap margin CIs into results/. Then EXITS in seconds;
# the SLURM DAG runs unattended. No by-hand step, no --R flag (R is resolved per-dataset in run.py).
#
#   bash hpc/run_all.sh            (on the login node; every job is submitted from code/)
# On another cluster than the University of Twente one, set the variables of hpc/cluster.sh first, e.g.
#   GPU_PARTITION=gpu CPU_PARTITION=cpu SCRATCH_ROOT=/scratch bash hpc/run_all.sh
#
# PREREQUISITES (governed data + a COVERT-owned fork; NOT redistributed - see README "Reproduce"), checked below:
#   - the imaging pipeline fork  code/hccnet_pipeline  (rsynced HCCNet source, no weights)
#   - the packed hccnet environment ~/envs/hccnet-env.tar.gz, built once by hpc/env_build.sh; every job stages it to
#     node-local scratch (hpc/env_stage.sh)
#   - governed HCC imaging data ($HCCNET_DATA_DIR) + MIMIC-IV(-ECG) under ~/data
# stage1 DINO produces the SSL backbone in-chain, so this is a genuine from-scratch reproduction of the
# imaging arm (nothing pre-trained is assumed); the four stages match the manuscript's job provenance.
set -e
cd "$(dirname "$0")/.."                  # -> code/; every job finds it as $SLURM_SUBMIT_DIR
mkdir -p logs                            # the jobs write --output=logs/... relative to code/; it must exist or SLURM fails the job at launch
source hpc/cluster.sh
fail(){ echo "[run_all] MISSING PREREQUISITE: $1" >&2; echo "  fix: $2" >&2; exit 1; }
source hpc/env_lib.sh
[ -f "$ENV_ARCHIVE" ] || fail "$ENV_ARCHIVE (the packed hccnet environment)" "build it once on the login node, from code/: bash hpc/env_build.sh"
[ -f hccnet_pipeline/pretrain.py ] || fail "the COVERT-owned fork of the HCCNet pipeline in code/hccnet_pipeline" "rsync the fork's source (no weights) into code/hccnet_pipeline (README \"Reproduce\")"
cluster_check gpu cpu python gpu:hpc/stage1_ssl_covert.slurm gpu:hpc/stage2_decoder_covert.slurm gpu:hpc/stage3_finetune_covert.slurm \
  gpu:hpc/extract_embeddings_covert.slurm cpu:hpc/make_split_covert.slurm cpu:hpc/extract_mimic_covert.slurm cpu:hpc/analysis_covert.slurm

# --- controlled patient-level split (read by stage2, stage3 and the OOF extract) ---
SPL=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} hpc/make_split_covert.slurm)
echo "HCC        split          = $SPL  ->  splits/hcc_split_h12_seed1234.json"

# --- HCC imaging arm: two modality groups, each DINO SSL -> SSL-decoder -> supervised finetune, then one OOF extract ---
P3IDS=""
for G in dwi t1iop; do
  P1=$(sbatch --parsable "${GPU_SBATCH[@]}" hpc/stage1_ssl_covert.slurm "$G")
  P2=$(sbatch --parsable "${GPU_SBATCH[@]}" --dependency=afterok:$P1:$SPL hpc/stage2_decoder_covert.slurm "$G")
  P3=$(sbatch --parsable "${GPU_SBATCH[@]}" --dependency=afterok:$P2 hpc/stage3_finetune_covert.slurm "$G")
  printf 'HCC %-6s dino SSL = %s  ->  decoder = %s  ->  finetune = %s\n' "$G" "$P1" "$P2" "$P3"
  P3IDS="${P3IDS:+$P3IDS:}$P3"
done
EMB=$(sbatch --parsable "${GPU_SBATCH[@]}" --dependency=afterok:$P3IDS hpc/extract_embeddings_covert.slurm)
echo "HCC        OOF embeddings = $EMB (afterok both finetunes)  ->  code/hcc_embeddings.npz"

# --- MIMIC arm: independent CPU feature extraction ---
MIM=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} hpc/extract_mimic_covert.slurm)
echo "MIMIC      features       = $MIM  ->  ~/data/mimic-iv/covert/mimic_features.npz"

# --- final analysis: EVERY reported number + figure, straight into the DAG (afterok BOTH feature jobs) ---
# run.py (accuracy+ablations) + significance (Wilcoxon/TOST/CI) + ablations_extra (component stability) +
# bench_protocol (comms/wall/PSI/Route-A-B/convergence) + dp_curve (epsilon) + make_figures. One command
# reproduces the whole paper; per-dataset R and seeds=10 are baked in (no flags). Every macro is emitted.
ANA=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --dependency=afterok:$EMB:$MIM hpc/analysis_covert.slurm)
echo "ANALYSIS   = $ANA (afterok both features)  ->  results/*.txt (all macros) + manuscript/figures/*.pdf"

echo
echo "submitted. watch: squeue -u $USER ; logs: code/logs/"
echo "when the DAG finishes, every reported number is a \\renewcommand in results/*.txt and every figure in manuscript/figures/."
