#!/bin/bash
#SBATCH --job-name=corgi-voting-gcn
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
RUN=experiments/ecoli_voting_gcn_2026-12
STAGE="$1"
INDEX="${SLURM_ARRAY_TASK_ID:-single}"
mkdir -p "$RUN/logs"
trap 'echo $? > "$RUN/logs/${STAGE}_${INDEX}.exit"' EXIT
case "$STAGE" in
  prepare)
    python -m pytest -q > "$RUN/logs/tests.log" 2>&1
    python -m pytest -q "$RUN/test_protocol.py" > "$RUN/logs/protocol-tests.log" 2>&1
    python "$RUN/experiment.py" prepare
    ;;
  fit)
    python "$RUN/experiment.py" fit --index "$INDEX"
    ;;
  evaluate)
    python "$RUN/experiment.py" seal
    python "$RUN/score.py"
    ;;
  *) exit 2 ;;
esac
