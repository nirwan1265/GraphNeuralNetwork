#!/bin/bash
#SBATCH --job-name=corgi-alg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x_%a.out
# ONE algorithm on ONE dataset = one job (an array task): the algorithm, then a
# GCN on its network, in the same job. Line $SLURM_ARRAY_TASK_ID of the job list
# given as $1 ("dataset<TAB>algorithm<TAB>ts").
# Output: results/<dataset>/lists/GRN_<alg>.csv and results/<dataset>/gcn/<alg>.npz
# Submitted by hpc/submit_all.sh, which sets time, memory and CPUs.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env
JOBS="$1"
IFS=$'\t' read -r D A TS < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$JOBS")
B="$BENCH/$D"; W="$RESULTS/$D/runs/$A"; L="$RESULTS/$D/lists"
G="$RESULTS/$D/gcn"
mkdir -p "$L" "$G"
if [ -s "$L/GRN_$A.csv" ] && [ -e "$G/$A.npz" -o -e "$G/$A.none" ]; then echo "$D $A: already done"; exit 0; fi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK LOKY_MAX_CPU_COUNT=$SLURM_CPUS_PER_TASK
args=()
[ -f "$B/regulators.txt" ] && args+=(--regulators "$B/regulators.txt")
[ "$TS" = 1 ] && args+=(--time-series "$B/timeseries.csv")
echo "$(date)  $D  $A  on $(hostname), $SLURM_CPUS_PER_TASK CPUs"
start=$(date +%s)
rc=0
if [ ! -s "$L/GRN_$A.csv" ]; then
  corgi run "$B/expression.csv" -a "$A" --no-fuse --allow-slow --strict -o "$W" "${args[@]}"
  rc=$?
  [ $rc -eq 0 ] && [ -s "$W/lists/GRN_$A.csv" ] && \
    cp "$W/lists/GRN_$A.csv" "$L/GRN_$A.csv.tmp" && mv "$L/GRN_$A.csv.tmp" "$L/GRN_$A.csv"
  if [ $rc -eq 0 ] && [ "$A" = LEAP ] && [ -f "$W/lists/GRN_LEAP.input_contract.txt" ]; then
    cp "$W/lists/GRN_LEAP.input_contract.txt" "$L/GRN_LEAP.input_contract.txt"
  fi
fi
t_alg=$(( $(date +%s) - start ))
if [ -s "$L/GRN_$A.csv" ]; then
  # its GCN, right away (GCN_ITERATIONS trainings averaged)
  mkdir -p "$W/gcn_in" && cp "$L/GRN_$A.csv" "$W/gcn_in/"
  reg=(); [ -f "$B/regulators.txt" ] && reg=(--regulators "$B/regulators.txt")
  echo "$(date)  GCN on $A"
  corgi reconstruct "$W/gcn_in" --expression "$B/expression.csv" --iterations "$GCN_ITERATIONS" \
    -o "$G/$A.npz" "${reg[@]}" ${CORGI_GCN_ARGS:-}
  grc=$?
  if [ -e "$G/$A.npz" ]; then gst="gcn ok"
  elif [ $grc -eq 0 ]; then gst="gcn skipped (too few scored pairs)"; touch "$G/$A.none"
  else gst="GCN FAILED(rc=$grc)"; rc=$grc; fi
  st="ok; $gst"
elif [ $rc -eq 143 ] || [ $rc -eq 137 ]; then st="KILLED(time/memory limit)"
else st="FAILED(rc=$rc)"; fi
printf "%s\t%s\t%s\t%ss algorithm, %ss total\n" "$D" "$A" "$st" "$t_alg" "$(( $(date +%s) - start ))" >> "$RESULTS/$D/status.tsv"
exit $rc
