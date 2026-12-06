#!/bin/bash
#SBATCH --job-name=corgi-score-audit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --export=ALL
#SBATCH --output=logs/saved_score_audit_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Inherit the environment already activated by the user. No inference.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/saved_score_audit_2026-12/audit.py "$@"
