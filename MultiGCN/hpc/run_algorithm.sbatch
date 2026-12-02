#!/bin/bash
#SBATCH --job-name=mgcn-alg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/alg_%A_%a.out
# One algorithm on one dataset; line $SLURM_ARRAY_TASK_ID of the job list.
# Submitted by hpc/submit.sh (time, memory and CPUs are set there).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
JOBS="$1"
IFS=$'\t' read -r D A TS < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$JOBS")
B="$BENCH/$D"; W="$RESULTS/$D/runs/$A"; L="$RESULTS/$D/lists"
mkdir -p "$L"
if [ -s "$L/GRN_$A.csv" ]; then echo "$D $A: already done"; exit 0; fi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
args=()
[ -f "$B/regulators.txt" ] && args+=(--regulators "$B/regulators.txt")
[ "$TS" = 1 ] && args+=(--time-series "$B/timeseries.csv")
echo "$(date)  $D  $A  on $(hostname), $SLURM_CPUS_PER_TASK CPUs"
start=$(date +%s)
multigcn run "$B/expression.csv" -a "$A" --no-fuse --allow-slow --strict -o "$W" "${args[@]}"
rc=$?
if [ $rc -eq 0 ] && [ -s "$W/lists/GRN_$A.csv" ]; then
  cp "$W/lists/GRN_$A.csv" "$L/GRN_$A.csv.tmp" && mv "$L/GRN_$A.csv.tmp" "$L/GRN_$A.csv"
  echo -e "$D\t$A\tok\t$(( $(date +%s) - start ))s" >> "$RESULTS/status.tsv"
else
  echo -e "$D\t$A\tFAILED(rc=$rc)\t$(( $(date +%s) - start ))s" >> "$RESULTS/status.tsv"
fi
exit $rc
