#!/bin/bash
#SBATCH --job-name=corgi-wp2-score
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
python experiments/gcn_features_2026-12/experiment.py seal
rc=$?
if [ "$rc" -eq 0 ]; then
  python experiments/gcn_features_2026-12/score.py
  rc=$?
fi
echo "$rc" > experiments/gcn_features_2026-12/evaluation.exit
exit "$rc"
