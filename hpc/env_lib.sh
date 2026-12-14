# Sourced by every job that runs in the packed hccnet environment ($HCCNET_ENV_ARCHIVE, default ~/envs/hccnet-env.tar.gz).
# The archive carries its own Python 3.10 at its top level (bin/, lib/): hpc/env_build.sh writes it, and the archive
# of the reported runs is a conda-pack archive of the same packages.
#   env_extract <folder>   unpacks the archive into <folder>; for a conda-pack archive it rewrites the prefix with
#                          conda-unpack
#   env_use <folder>       puts <folder>/bin first on PATH, so python, python3.10 and torchrun are the environment's;
#                          with ENV_PYTHON set, that Python runs instead, with PYTHONPATH at the environment's
#                          site-packages; it stops the job unless the Python is 3.10, the version the packages are for
export PYTHONNOUSERSITE=1   # the job imports only from its packed env, never from ~/.local
ENV_ARCHIVE="${HCCNET_ENV_ARCHIVE:-$HOME/envs/hccnet-env.tar.gz}"
env_check_archive() {
  [ -f "$ENV_ARCHIVE" ] || { echo "ERROR: $ENV_ARCHIVE is missing. Build it once on the cluster login node, from code/: bash hpc/env_build.sh" >&2; exit 1; }
}
env_extract() {
  env_check_archive
  mkdir -p "$1"
  tar -xzf "$ENV_ARCHIVE" -C "$1"
  if [ -x "$1/bin/conda-unpack" ]; then PATH="$1/bin:$PATH" "$1/bin/conda-unpack"; fi
}
env_use() {
  local d="$1" v
  export PATH="$d/bin:$PATH"
  if [ -n "${ENV_PYTHON:-}" ]; then
    mkdir -p "$d/env_python"
    for n in python python3 python3.10; do ln -sf "$ENV_PYTHON" "$d/env_python/$n"; done
    export PATH="$d/env_python:$PATH"
    export PYTHONPATH="$d/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
  fi
  # setuptools' vendored distutils of the conda-pack archive is incomplete; Python 3.10's own stdlib distutils is
  # used instead. Build tools only; no effect on what the jobs compute.
  export SETUPTOOLS_USE_DISTUTILS=stdlib
  v=$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  [ "$v" = 3.10 ] || { echo "ERROR: the environment's packages are for Python 3.10, but $(command -v python) is $v; leave ENV_PYTHON empty or set it to a Python 3.10" >&2; exit 1; }
  echo "[env_use] python: $(command -v python) ($(python --version 2>&1))"
}
