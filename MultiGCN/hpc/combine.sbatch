#!/bin/bash
#SBATCH --job-name=mgcn-combine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/combine_%A_%a.out
# R-GCN + ACAT over every edge list a dataset has so far, then scoring.
# Line $SLURM_ARRAY_TASK_ID of jobs/datasets.txt. Safe to rerun at any time.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
D=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
B="$BENCH/$D"; R="$RESULTS/$D"
n=$(ls "$R"/lists/GRN_*.csv 2>/dev/null | wc -l)
if [ "$n" -lt 2 ]; then echo "$D: only $n edge list(s), nothing to combine"; exit 0; fi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
args=()
[ -f "$B/regulators.txt" ] && args+=(--regulators "$B/regulators.txt")
echo "$(date)  $D: combining $n algorithms"
multigcn run "$B/expression.csv" -a cached --use-cached --allow-slow -o "$R" "${args[@]}" ${MULTIGCN_COMBINE_ARGS:-}
python hpc/score_benchmarks.py --bench "$BENCH" --results "$RESULTS" --dataset "$D"
