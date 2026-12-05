#!/bin/bash
#SBATCH --job-name=corgi-voting-grid
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
GRID=experiments/ecoli_voting_grid_2026-12
trap 'echo $? > "$GRID/run.exit"' EXIT
python -m pytest -q > "$GRID/tests.log" 2>&1
python "$GRID/build_graphs.py"
