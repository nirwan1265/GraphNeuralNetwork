#!/bin/bash
#SBATCH --job-name=mgcn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%j.out
# One dataset = one node = one job: every algorithm (PARALLEL_ALGS at a time),
# then the R-GCN on all their edge lists (GCN_ITERATIONS trainings averaged).
# Output: results/<dataset>/lists/GRN_<alg>.csv and results/<dataset>/rgcn.npz.
# The ACAT combination and scoring come later: bash hpc/combine_all.sh
#
#   sbatch hpc/run_dataset.sbatch dream4_ts100_1
#   sbatch hpc/run_dataset.sbatch dream5_net3_ecoli --containers
#   sbatch hpc/run_dataset.sbatch dream4_ts100_1 --algorithms PORTIA,CLR,GENIE3_ET
#
# Rerunning skips algorithms that already have an edge list.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source hpc/config.sh
activate_env
[ $# -ge 1 ] || { echo "usage: sbatch hpc/run_dataset.sbatch <dataset> [make_jobs options]"; exit 1; }
D="$1"; shift
export B="$BENCH/$D" R="$RESULTS/$D"
[ -f "$B/expression.csv" ] || { echo "no $B/expression.csv"; exit 1; }
mkdir -p "$R/lists" "$R/logs" logs

NCPU=${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc)}}
P=$PARALLEL_ALGS; [ "$P" -gt "$NCPU" ] && P=$NCPU
export C=$(( NCPU / P )); [ "$C" -lt 1 ] && C=1
python hpc/make_jobs.py --bench "$BENCH" --out "$R/jobs" --datasets "$D" "$@" || { echo "could not build the job list"; exit 1; }
cat "$R/jobs/slow.tsv" "$R/jobs/fast.tsv" > "$R/jobs/all.tsv"     # slow ones start first
echo "$(date)  $D on $(hostname): $(wc -l < "$R/jobs/all.tsv") algorithms, $P at a time x $C CPUs, limit $ALG_TIMEOUT each"

run_one() {
  local A="$2" TS="$3" args=() s rc
  if [ -s "$R/lists/GRN_$A.csv" ]; then echo "  $A: already done"; return 0; fi
  [ -f "$B/regulators.txt" ] && args+=(--regulators "$B/regulators.txt")
  [ "$TS" = 1 ] && args+=(--time-series "$B/timeseries.csv")
  s=$(date +%s)
  OMP_NUM_THREADS=$C OPENBLAS_NUM_THREADS=$C MKL_NUM_THREADS=$C LOKY_MAX_CPU_COUNT=$C \
    timeout "$ALG_TIMEOUT" corgi run "$B/expression.csv" -a "$A" --no-fuse --allow-slow --strict \
      -o "$R/runs/$A" "${args[@]}" > "$R/logs/$A.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -s "$R/runs/$A/lists/GRN_$A.csv" ]; then
    cp "$R/runs/$A/lists/GRN_$A.csv" "$R/lists/GRN_$A.csv"; st=ok
    if [ "$A" = LEAP ] && [ -f "$R/runs/$A/lists/GRN_LEAP.input_contract.txt" ]; then
      cp "$R/runs/$A/lists/GRN_LEAP.input_contract.txt" "$R/lists/GRN_LEAP.input_contract.txt"
    fi
  elif [ $rc -eq 124 ]; then st="TIMEOUT"
  else st="FAILED(rc=$rc)"; fi
  printf "%s\t%s\t%s\t%ss\n" "$(basename "$R")" "$A" "$st" "$(( $(date +%s) - s ))" | tee -a "$R/status.tsv"
}
export -f run_one
xargs -P "$P" -L 1 bash -c 'run_one "$@"' _ < "$R/jobs/all.tsv"

n=$(ls "$R"/lists/GRN_*.csv 2>/dev/null | wc -l)
echo "$(date)  $n edge lists; training the R-GCN ($GCN_ITERATIONS trainings averaged)"
[ "$n" -ge 2 ] || { echo "fewer than 2 edge lists - no R-GCN"; exit 1; }
args=(); [ -f "$B/regulators.txt" ] && args+=(--regulators "$B/regulators.txt")
OMP_NUM_THREADS=$NCPU corgi reconstruct "$R/lists" --expression "$B/expression.csv" \
  --iterations "$GCN_ITERATIONS" -o "$R/rgcn.npz" "${args[@]}" ${CORGI_GCN_ARGS:-} \
  || { echo "R-GCN failed"; exit 1; }
echo "$(date)  done: $R/lists/ ($n algorithms) and $R/rgcn.npz"
