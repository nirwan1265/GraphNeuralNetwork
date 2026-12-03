#!/bin/bash
#SBATCH --job-name=mgcn-check
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/check_%j.out
# Smoke test: every algorithm on DREAM4 time series network 1 (100 genes), one after the
# other, then the combination. Tells you what works before the big submit.
#     sbatch hpc/check.sh        (or: bash hpc/check.sh on an interactive node)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source hpc/config.sh
activate_env
mkdir -p logs
D=dream4_ts100_1; B="$BENCH/$D"; R="check_results/$D"
python hpc/make_jobs.py --bench "$BENCH" --out check_jobs --datasets "$D" "$@" >/dev/null
cat check_jobs/fast.tsv check_jobs/slow.tsv | while IFS=$'\t' read -r _ A TS; do
  args=(); [ "$TS" = 1 ] && args+=(--time-series "$B/timeseries.csv")
  s=$(date +%s)
  timeout 900 corgi run "$B/expression.csv" -a "$A" --no-fuse --allow-slow --strict -o "$R" "${args[@]}" > "logs/check_$A.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    printf "  %-14s ok       %5ss\n" "$A" "$(( $(date +%s) - s ))"
  elif [ $rc -eq 124 ]; then
    printf "  %-14s TIMEOUT  %5ss  (slow: over this test's 15 min; the real jobs allow 54 h)\n" "$A" "$(( $(date +%s) - s ))"
  else
    printf "  %-14s FAILED   %5ss  (logs/check_$A.log)\n" "$A" "$(( $(date +%s) - s ))"
  fi
done
corgi run "$B/expression.csv" -a cached --use-cached --allow-slow -o "$R" > logs/check_combine.log 2>&1 \
  && python hpc/score_benchmarks.py --bench "$BENCH" --results check_results --dataset "$D"
