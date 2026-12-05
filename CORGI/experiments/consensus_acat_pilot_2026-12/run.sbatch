#!/bin/bash
#SBATCH --job-name=corgi-consensus-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PILOT=experiments/consensus_acat_pilot_2026-12
trap 'echo $? > "$PILOT/run.exit"' EXIT
python -m pytest -q > "$PILOT/tests.log" 2>&1
python -m pytest -q "$PILOT/test_methods.py" > "$PILOT/method-tests.log" 2>&1
python "$PILOT/run_pilot.py" prepare
python "$PILOT/run_pilot.py" run
# Independent process, only after every prediction is frozen.
python "$PILOT/score.py"
