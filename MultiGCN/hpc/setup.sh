#!/bin/bash
# One-time setup, on a login node (needs internet). From the repository root:
#     bash hpc/setup.sh
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/config.sh
load_conda
echo "conda: $CONDA_CMD   env: $MULTIGCN_ENV"
mkdir -p "$(dirname "$MULTIGCN_ENV")"
if [ ! -x "$MULTIGCN_ENV/bin/python" ]; then
  if [ "$CONDA_CMD" = conda ]; then conda env create -p "$MULTIGCN_ENV" -f hpc/environment.yml
  else micromamba create -y -p "$MULTIGCN_ENV" -f hpc/environment.yml; fi
fi
activate_env
pip install -e ".[inference]"
Rscript hpc/install_r_extras.R
mkdir -p "$MULTIGCN_EXT"
[ -d "$MULTIGCN_EXT/dynGENIE3" ] || git clone --depth 1 https://github.com/vahuynh/dynGENIE3 "$MULTIGCN_EXT/dynGENIE3"
[ -d "$MULTIGCN_EXT/SWING" ] || git clone --depth 1 https://github.com/bagherilab/SWING "$MULTIGCN_EXT/SWING"
echo; multigcn list | tail -3
echo "Setup done. Next: python hpc/prepare_benchmarks.py ... then bash hpc/check.sh"
