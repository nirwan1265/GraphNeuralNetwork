#!/bin/bash
#SBATCH --job-name=corgi-path-audit
#SBATCH --partition=compute
#SBATCH --account=maize_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
RUN=experiments/frozen_path_diagnostics_2026-12
trap 'echo $? > "$RUN/logs/run.exit"' EXIT
python -m pytest -q > "$RUN/logs/tests.log" 2>&1
python -m pytest -q "$RUN/test_diagnostics.py" > "$RUN/logs/diagnostic-tests.log" 2>&1
python "$RUN/diagnostics.py" prepare
python "$RUN/diagnostics.py" score
