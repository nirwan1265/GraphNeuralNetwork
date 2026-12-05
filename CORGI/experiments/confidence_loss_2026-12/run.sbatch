#!/bin/bash
#SBATCH --job-name=corgi-confidence-loss
#SBATCH --partition=compute
#SBATCH --account=maize_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
RUN=experiments/confidence_loss_2026-12
trap 'echo $? > "$RUN/logs/run.exit"' EXIT
python -m pytest -q > "$RUN/logs/tests.log" 2>&1
python -m pytest -q "$RUN/test_confidence.py" > "$RUN/logs/confidence-tests.log" 2>&1
python "$RUN/experiment.py"
python "$RUN/score.py"
