# Sourced by every SLURM job of hpc/: stages the packed hccnet environment ($HCCNET_ENV_ARCHIVE, default
# ~/envs/hccnet-env.tar.gz, built once on the login node by `bash hpc/env_build.sh` from code/) to this job's own folder on
# node-local scratch ($SCRATCH_ROOT/$USER/covert-<job id>), puts its bin/ first on PATH (python, torchrun) and sets PY
# to its Python. The folder is removed when the job exits. The environment carries its own Python 3.10, so no module
# has to be loaded; hpc/env_lib.sh does the unpacking and the version check.
source "$(dirname "${BASH_SOURCE[0]}")/env_lib.sh"
ENV_ROOT="${SCRATCH_ROOT:-/local}/$USER/covert-${SLURM_JOB_ID:-$$}"
trap "rm -rf '$ENV_ROOT'" EXIT
echo "[env_stage $(date +%T)] extracting $ENV_ARCHIVE to $ENV_ROOT/env"
env_extract "$ENV_ROOT/env"
env_use "$ENV_ROOT/env"
export PY=python
