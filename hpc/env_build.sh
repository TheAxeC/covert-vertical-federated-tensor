#!/bin/bash
# Builds the packed hccnet environment $HCCNET_ENV_ARCHIVE (default ~/envs/hccnet-env.tar.gz) on the cluster login node's
# /tmp: CPython 3.10.20, the version of the environment that produced the reported numbers, from hpc/python.sh, with
# the exact packages of hpc/requirements-lock.txt (torch 1.13.1+cu116 from the PyTorch cu116 index) installed into it.
# The archive holds that Python at its top level (bin/, lib/), the layout hpc/env_lib.sh extracts. With ENV_PYTHON
# set, the environment is a venv of that Python instead, which must then exist on every node. Installing packages is
# the only thing this does on the login node; it refuses to overwrite an existing archive.
#   bash hpc/env_build.sh      (on the login node, from code/)
set -euo pipefail
export PYTHONNOUSERSITE=1   # pip ignores ~/.local, so every locked package is installed into the env itself
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/python.sh"
LOCK="$HERE/requirements-lock.txt"
ENV_ARCHIVE="${HCCNET_ENV_ARCHIVE:-$HOME/envs/hccnet-env.tar.gz}"
BUILD=/tmp/$USER/hccnet_build
export TMPDIR=/tmp
[ -f "$LOCK" ] || { echo "ERROR: $LOCK is missing" >&2; exit 1; }
[ ! -e "$ENV_ARCHIVE" ] || { echo "ERROR: $ENV_ARCHIVE exists; move it away before building a new one" >&2; exit 1; }
rm -rf "$BUILD"; mkdir -p "$BUILD"
if [ -n "${ENV_PYTHON:-}" ]; then "$ENV_PYTHON" -m venv "$BUILD/python"; else fetch_python 3.10.20 "$BUILD"; fi
PYBIN="$BUILD/python/bin/python3.10"
"$PYBIN" --version
"$PYBIN" -m pip install --no-cache-dir --no-deps --extra-index-url https://download.pytorch.org/whl/cu116 -r "$LOCK"
# The console scripts (torchrun among them) name the build path in their first line; point them at python3.10 on PATH
# so they run wherever the archive is extracted.
for f in "$BUILD"/python/bin/*; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  head -1 "$f" | grep -q '^#!.*python' || continue
  sed -i '1s|^#!.*|#!/usr/bin/env python3.10|' "$f"
done
[ -e "$BUILD/python/bin/python" ] || ln -s python3.10 "$BUILD/python/bin/python"
mkdir -p "$(dirname "$ENV_ARCHIVE")"
tar czf "$ENV_ARCHIVE" -C "$BUILD/python" .
rm -rf "$BUILD"
echo "built $ENV_ARCHIVE"
