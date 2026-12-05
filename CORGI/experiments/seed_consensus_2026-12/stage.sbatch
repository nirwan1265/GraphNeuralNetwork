#!/bin/bash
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
RUN=experiments/seed_consensus_2026-12
STAGE="$1"
TAG="$STAGE"
if [ "$STAGE" = fit ]; then TAG="fit_${SLURM_ARRAY_TASK_ID}"; fi
trap 'echo $? > "$RUN/logs/$TAG.exit"' EXIT
if [ "$STAGE" = prepare ]; then
    python -m pytest -q > "$RUN/logs/tests.log" 2>&1
    python -m pytest -q "$RUN/test_consensus.py" > "$RUN/logs/consensus-tests.log" 2>&1
    python "$RUN/experiment.py" prepare
elif [ "$STAGE" = fit ]; then
    test "$(cat "$RUN/logs/prepare.exit")" = 0
    python "$RUN/experiment.py" fit --index "$SLURM_ARRAY_TASK_ID"
elif [ "$STAGE" = score ]; then
    for i in {0..7}; do test "$(cat "$RUN/logs/fit_${i}.exit")" = 0; done
    python "$RUN/experiment.py" aggregate
    python "$RUN/score.py"
else
    exit 2
fi
