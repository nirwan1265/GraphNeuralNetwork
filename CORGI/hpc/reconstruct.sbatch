#!/bin/bash
#SBATCH --job-name=corgi-gcn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x.out
# The R-GCN for ONE dataset, once its algorithm jobs are done: trains on every
# edge list in results/<dataset>/lists (GCN_ITERATIONS trainings averaged) and
# saves results/<dataset>/rgcn.npz. No ACAT here (hpc/combine_all.sh, later).
# Submitted by hpc/submit_all.sh with a dependency on that dataset's arrays.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
D="$1"; B="$BENCH/$D"; R="$RESULTS/$D"
n=$(ls "$R"/lists/GRN_*.csv 2>/dev/null | wc -l)
echo "$(date)  $D: $n edge lists; R-GCN with $GCN_ITERATIONS trainings"
[ "$n" -ge 2 ] || { echo "fewer than 2 edge lists - no R-GCN"; exit 1; }
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
args=(); [ -f "$B/regulators.txt" ] && args+=(--regulators "$B/regulators.txt")
corgi reconstruct "$R/lists" --expression "$B/expression.csv" --iterations "$GCN_ITERATIONS" \
  -o "$R/rgcn.npz" "${args[@]}" ${CORGI_GCN_ARGS:-} || { echo "R-GCN failed"; exit 1; }
echo "$(date)  done: $R/rgcn.npz"
