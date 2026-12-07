#!/bin/bash
#SBATCH --job-name=corgi-family
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=experiments/family_acat_2026-12/logs/%j.out
#SBATCH --error=experiments/family_acat_2026-12/logs/%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
PYTHON=/usr/local/usrapps/maize/ntanduk/corgi_env/bin/python
"$PYTHON" experiments/family_acat_2026-12/predict.py
"$PYTHON" experiments/family_acat_2026-12/score.py
