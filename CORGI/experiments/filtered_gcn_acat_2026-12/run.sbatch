#!/bin/bash
#SBATCH --job-name=corgi-filtered-gcn
#SBATCH --partition=compute
#SBATCH --account=maize_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=experiments/filtered_gcn_acat_2026-12/run_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=experiments/filtered_gcn_acat_2026-12
trap 'echo $? > "$RUN/run.exit"' EXIT
python "$RUN/experiment.py" predict
python "$RUN/experiment.py" score
python -m pytest -q | tee "$RUN/tests.log"
python "$RUN/experiment.py" report
printf '\nFinished. Results: %s/results.csv\nComparison: %s/comparison.csv\nTables: %s/TABLES.md\n' "$RUN" "$RUN" "$RUN"
