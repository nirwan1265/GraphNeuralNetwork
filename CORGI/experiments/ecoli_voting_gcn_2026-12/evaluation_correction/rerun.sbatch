#!/bin/bash
#SBATCH --job-name=corgi-eval-fix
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
RUN=experiments/ecoli_voting_gcn_2026-12
trap 'echo $? > "$RUN/logs/correction.exit"' EXIT
python -m pytest -q > "$RUN/logs/final-tests.log" 2>&1
python -m pytest -q "$RUN/evaluation_correction/test_ordering.py" > "$RUN/logs/ordering-tests.log" 2>&1
python "$RUN/evaluation_correction/score_corrected.py"
