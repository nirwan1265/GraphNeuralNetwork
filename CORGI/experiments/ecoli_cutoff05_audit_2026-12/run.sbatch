#!/bin/bash
#SBATCH --job-name=corgi-cutoff05-audit
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
AUDIT=experiments/ecoli_cutoff05_audit_2026-12
trap 'echo $? > "$AUDIT/run.exit"' EXIT
python -m pytest -q > "$AUDIT/tests.log" 2>&1
python "$AUDIT/audit.py"
