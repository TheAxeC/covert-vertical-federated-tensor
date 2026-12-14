# COVERT: vertical federated block-term tensor regression

Code for *"When Masking Meets Sparsity: COVERT for Private, Communication-Efficient Vertical Federated Tensor Regression"* (Faes et al., IEEE J-BHI). Parties hold different modalities of the same patients (imaging / ECG / labs / vitals), with the label held by one active party. COVERT fits one coupled rank-(Lr,Lr,1) block-term regression in which only a low-dimensional, DP-privatized **coupling score** crosses party boundaries, while every party's feature-mode factors stay private. It is the supervised, multilinear, vertical-federated generalization of privacy-preserving PLS: at **parity** accuracy with the centralized model and the linear vertical-PLS baseline, it adds a **differential-privacy guarantee independent of the feature dimension**, **dimension-free communication** (only the cohort-sized score crosses), and **sparse, interpretable multiway components**. The algorithm is in `core/covert.py` (`fit_covert` / `predict_covert`).

## Layout (a Python package; run from this directory)

```
core/        covert.py (the algorithm: rank-(L,L,1) block-term fit + the DP score mechanism, sensitivity 2c),
             baselines.py (P3LS, FBTTR, centralized, concat, single-party), config.py (env-overridable paths),
             align.py (entity-alignment / PSI primitive), data_{hcc,mimic,synth}.py (loaders + a synth fallback)
experiments/ run.py (the driver: grouped-stratified CV, AUROC, the comparison table + rank/party/DP ablations,
             and the paste-ready manuscript macro block), extract_{hcc_embeddings_ft,mimic_features}.py (the
             feature extractors), make_hcc_split.py, sanity_dwi_probe.py
hpc/         run_all.sh (submit the whole from-scratch chain), cluster.sh (cluster settings), env_stage.sh (stages
             the env on each node) + the split, stage1-3, extract, MIMIC and analysis SLURM jobs
results/     generated outputs (not in the deposit)
paper.py     run the synthetic end-to-end pipeline + the HPC feature-extraction map
```

Paths resolve through `core/config.py` (every path env-overridable; `COVERT_HCC_FEATURES` / `COVERT_MIMIC_FEATURES` point at the feature `.npz`, `COVERT_RESULTS_DIR` at the outputs).

## What COVERT is (the forced design)

The privacy precedent (P3LS) is private because PLS reduces to an SVD and orthogonal masks pass through an SVD unchanged. Block-term regression does not: its component selection soft-thresholds a sparse core, and orthogonal masking does not commute with soft-thresholding. The paper's no-go theorem shows the only orthogonal masks that preserve a thresholded support are signed permutations (which hide nothing), so a private sparse vertical decomposition must keep the sparse decomposition LOCAL and move privacy onto the cohort-sized shared score (Route B, the primary design). This preserves the interpretable sparse factors and confines cryptography to an m-dimensional exchange, giving the dimension-free DP and communication.

## Reproduce

COVERT's solver comparison is light and runs anywhere; the real features (HCC backbone embeddings + MIMIC-IV-ECG) are extracted on the cluster from governed data, so they are not in the repo. The HCC imaging features are leak-free out-of-fold embeddings: COVERT re-trains the imaging pipeline in its OWN fork with a controlled, saved split before embedding, and never touches the HCCNet deposit. Start with the synthetic path, then the full reproduction.

**A. Synthetic end-to-end** (no data, no cluster - the quickest check; stand-ins are loudly labelled, never reported as results):
```bash
pip install -r requirements.txt                  # numpy scipy scikit-learn pandas torch monai nibabel scikit-image wfdb
python paper.py                                  # COVERT vs baselines on a MIMIC-shaped stand-in
python -m experiments.run --dataset synth_hcc    # 2-party HCC-shaped stand-in
```

**B. Full reproduction** (regenerate every real number on a SLURM cluster; the defaults are the UTwente HPC, see "Running on another cluster") - **one command**, from `code/` on the login node:

```bash
bash hpc/run_all.sh        # watch: squeue -u $USER
```

This checks the prerequisites and the cluster settings, submits the whole SLURM DAG and exits in seconds; the DAG then runs unattended. Every job is submitted from `code/` and finds it as `$SLURM_SUBMIT_DIR`; logs go to `code/logs/`. It builds the controlled patient-level split (`make_split_covert.slurm`, `experiments.make_hcc_split` at its defaults) and the HCC imaging features from scratch (per modality group: DINO SSL pretrain -> SSL-decoder pretrain -> supervised finetune -> leak-free OOF embedding extract, afterok-chained), the independent MIMIC feature job, and a **final analysis job** (afterok both features) that regenerates EVERY reported number and figure: it runs all six generators (accuracy + ablations, paired-Wilcoxon/TOST significance, component stability, protocol cost, DP accounting) and the figure builder, emitting every manuscript `\renewcommand` into `results/*.txt` and every panel into `manuscript/figures/`. Each `\newcommand` in `main.tex` has a matching emitted `\renewcommand` (verified). The headline rank `R` is resolved per-dataset (HCC `R=2` - it overfits at higher `R` since d>>n; MIMIC `R=8` - the convergence plateau) and every generator runs at `seeds=10`, so there is no `--R`/`--seeds` flag and no by-hand step. Wall-clock and PSI timings are machine-dependent and reported as indicative.

Prerequisites (governed data + a COVERT-owned fork, not redistributed - see Data contract), checked by `run_all.sh` before it submits anything: the imaging pipeline fork in `code/hccnet_pipeline` (rsynced HCCNet source, no weights), governed HCC data in `$HCCNET_DATA_DIR` (default `/deepstore/datasets/bms/hcc_study`, the UTwente share; set it on another cluster) and MIMIC-IV(-ECG) under `~/data`, and the packed hccnet environment `~/hccnet-env.tar.gz` (`HCCNET_ENV_ARCHIVE` names another path), built once on the login node with `bash hpc/env_build.sh`: CPython 3.10.20 (`hpc/python.sh`) with the exact packages of `hpc/requirements-lock.txt`, the packages of the environment that produced the reported numbers (a conda-pack archive of the same packages and Python version). Every job stages that archive to its own folder on node-local scratch (`hpc/env_stage.sh` with `hpc/env_lib.sh`: extract, the environment's `bin/` first on `PATH`), runs the environment's Python, and removes the folder when it exits. The split (`code/splits/hcc_split_h12_seed1234.json`), the fold checkpoints (`code/results/model_weights/`) and the HCC embeddings (`code/hcc_embeddings.npz`) are written in `code/`. Nothing pre-trained is assumed - stage1 DINO builds the SSL backbone in-chain.

The pipeline stage by stage:

| stage | job / command | output | manuscript |
|---|---|---|---|
| HCC split | `make_split_covert.slurm` | `splits/hcc_split_h12_seed1234.json` | patient-level split |
| HCC imaging (per group dwi, t1iop) | `stage1_ssl_covert.slurm` -> `stage2_decoder_covert.slurm` -> `stage3_finetune_covert.slurm` -> `extract_embeddings_covert.slurm` | `hcc_embeddings.npz` (leak-free OOF) | imaging arm |
| MIMIC | `extract_mimic_covert.slurm` | `mimic_features.npz` (ecg 12x8 + labs + vitals) | ECG-labs-vitals arm |
| analysis (all numbers + figures) | `analysis_covert.slurm` -> `run` (accuracy+ablations) + `significance` (Wilcoxon/TOST/CI) + `ablations_extra` (stability) + `bench_protocol` (comms/wall/PSI/Route-A-B) + `dp_curve` (epsilon) + `make_figures` | `results/*.txt` (every `\renewcommand`) + `manuscript/figures/*.pdf` | all tables + figures |

Baselines are P3LS, FBTTR, centralized (upper bound), concat, and best-single-party at matched protocol (grouped-stratified CV, AUROC).

### Running on another cluster

`run_all.sh` reads its cluster settings from environment variables, each with the University of Twente value as its default (`hpc/cluster.sh`), and stops before it submits anything when one of them does not exist on the cluster it runs on:

| Variable | Default | What it sets |
| --- | --- | --- |
| `GPU_PARTITION` | `main-gpu` | partition of the GPU jobs |
| `GPU_GRES` | empty | GPU request of each GPU job; empty: the `--gres` line of each job script |
| `GPU_CONSTRAINT` | empty | node feature of the GPU jobs (the GPU model); empty: any node |
| `GPU_EXCLUDE` | empty | nodes the GPU jobs avoid; empty: none |
| `CPU_PARTITION` | `main-gpu` | partition of the jobs that use no GPU; empty: the `--partition` line of each job script |
| `SLURM_QOS` | empty | quality of service of every job; empty: the cluster default |
| `SCRATCH_ROOT` | `/local` | node-local disk the jobs stage the environment and work on |
| `ENV_PYTHON` | empty | the Python that builds and runs the packed environment; empty: the Python 3.10 the environment carries |

For example: `GPU_PARTITION=gpu CPU_PARTITION=cpu SCRATCH_ROOT=/scratch bash hpc/run_all.sh`. `GPU_GRES` is empty because the jobs ask for different GPU counts: `stage1_ssl_covert.slurm` takes 4 GPUs (`--gres=gpu:4`, 4-process DDP, `NGPU=4`), stages 2 and 3 and the embedding extraction take 1. Setting `GPU_GRES` applies one value to every GPU job; for stage 1 on 1 GPU, also set `NGPU=1`. The reported runs took any GPU of the partition, so no GPU model is pinned. The MIMIC and analysis jobs use no GPU but ran on the `main-gpu` partition, which is why `CPU_PARTITION` defaults to it; the split job uses no GPU either and takes the same setting. `ENV_PYTHON` is not used: the jobs run the Python of the packed hccnet conda env. No job script loads a module; the env carries its own Python, so nothing has to be loaded instead.

## Data contract

Every loader (`data_{hcc,mimic,synth}.py`) returns a row-aligned cohort:
```python
dict(parties=[X_p, ...], party_names=[...], y=(n,), groups=(n,), name=str)
```
Each party array is `(n, d1, d2)` for a genuinely multiway party (e.g. ECG: patient x lead x time-feature) or `(n, d)` for a tabular party (passed as `(n, d, 1)`, a linear party). Datasets are free / public (MIMIC-IV-ECG open access and MIMIC-IV under credentialed access, both via PhysioNet; the HCC cohort is governed by the hosting centre); no raw data is redistributed. The full proofs of the privacy and convergence guarantees are in the companion theory paper.

License: MIT (`LICENSE`).
