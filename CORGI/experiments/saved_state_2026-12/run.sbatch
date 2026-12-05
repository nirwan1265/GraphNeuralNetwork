#!/bin/bash
#SBATCH --job-name=corgi-save-audit
#SBATCH --partition=compute
#SBATCH --account=maize_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=experiments/saved_state_2026-12
trap 'echo $? > "$RUN/logs/run.exit"' EXIT
python -m pytest -q > "$RUN/logs/tests.log" 2>&1
python "$RUN/verify.py"
