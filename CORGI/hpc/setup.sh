#!/bin/bash
# One-time setup, on a login node (needs internet). From the repository root:
#     bash hpc/setup.sh
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/config.sh
load_conda
echo "conda: $CONDA_CMD   env: $CORGI_ENV"
mkdir -p "$(dirname "$CORGI_ENV")"
if [ ! -x "$CORGI_ENV/bin/python" ]; then
  if [ "$CONDA_CMD" = conda ]; then conda env create -p "$CORGI_ENV" -f hpc/environment.yml
  else micromamba create -y -p "$CORGI_ENV" -f hpc/environment.yml; fi
fi
activate_env
pip install -e ".[inference]"
Rscript hpc/install_r_extras.R
mkdir -p "$CORGI_EXT"
[ -d "$CORGI_EXT/dynGENIE3" ] || git clone --depth 1 https://github.com/vahuynh/dynGENIE3 "$CORGI_EXT/dynGENIE3"
[ -d "$CORGI_EXT/SWING" ] || git clone --depth 1 https://github.com/bagherilab/SWING "$CORGI_EXT/SWING"
echo; corgi list | tail -3
echo "Setup done. Next: python hpc/prepare_benchmarks.py ... then bash hpc/check.sh"
