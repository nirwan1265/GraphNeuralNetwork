#!/bin/bash
#SBATCH --job-name=corgi-tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
python -m pytest -q
status=$?
printf '%s\n' "$status" > "${1:-test-suite.exit}"
exit "$status"
