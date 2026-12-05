#!/bin/bash
#SBATCH --job-name=corgi-acat-dream5
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
RUN=experiments/agreement_acat_dream5_2026-12
trap 'echo $? > "$RUN/run.exit"' EXIT
python -m pytest -q > "$RUN/tests.log" 2>&1
python -m pytest -q experiments/consensus_acat_pilot_2026-12/test_methods.py > "$RUN/method-tests.log" 2>&1
python "$RUN/run_comparison.py" prepare
python "$RUN/run_comparison.py" run
python "$RUN/score.py"
