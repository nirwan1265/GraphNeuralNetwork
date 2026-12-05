#!/bin/bash
#SBATCH --job-name=corgi-wp2
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
STAGE="$1"; DATASET="$2"
mkdir -p "experiments/gcn_features_2026-12/logs/$DATASET"
case "$STAGE" in
  select|fit|fitall|fitbatch|freeze)
    if ! python experiments/gcn_features_2026-12/validate_ready.py "$DATASET" "$STAGE"; then
      echo 1 > "experiments/gcn_features_2026-12/logs/$DATASET/${STAGE}_${SLURM_ARRAY_TASK_ID:-single}.exit"
      exit 1
    fi
    ;;
esac
args=(); [ -z "${SLURM_ARRAY_TASK_ID:-}" ] || args=(--index "$SLURM_ARRAY_TASK_ID")
if [ "$STAGE" = fitall ]; then
  python experiments/gcn_features_2026-12/fit_batch.py "$DATASET"
elif [ "$STAGE" = fitbatch ]; then
  python experiments/gcn_features_2026-12/fit_batch.py "$DATASET" --batches 8 "${args[@]}"
else
  python experiments/gcn_features_2026-12/experiment.py "$STAGE" "$DATASET" "${args[@]}"
fi
rc=$?
mkdir -p "experiments/gcn_features_2026-12/logs/$DATASET"
echo "$rc" > "experiments/gcn_features_2026-12/logs/$DATASET/${STAGE}_${SLURM_ARRAY_TASK_ID:-single}.exit"
exit "$rc"
