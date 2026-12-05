#!/bin/bash
#SBATCH --job-name=corgi-filtered-score
#SBATCH --partition=compute
#SBATCH --account=maize_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/filtered_acat_2026-12/score.py
python -m pytest -q
