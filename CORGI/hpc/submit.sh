#!/bin/bash
# Submit everything: one job per (dataset, algorithm), then the combination.
#     bash hpc/submit.sh                       # all datasets, Python + R algorithms
#     bash hpc/submit.sh --datasets dream4_ts100_1   # one dataset
#     bash hpc/submit.sh --containers          # also the container algorithms (Apptainer)
# Two combine passes per dataset: a first look once the fast algorithms are
# done, and the final one once the slow ones are done (or hit their time limit).
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/config.sh
activate_env
mkdir -p logs "$RESULTS"
python hpc/make_jobs.py --bench "$BENCH" --out jobs "$@"
C=$(sbatch_common)
nf=$(wc -l < jobs/fast.tsv); ns=$(wc -l < jobs/slow.tsv); nd=$(wc -l < jobs/datasets.txt)
deps=""
if [ "$nf" -gt 0 ]; then
  F=$(sbatch --parsable $C --array=1-"$nf"%"$MAX_PARALLEL" --cpus-per-task="$ALG_CPUS" \
        --time="$FAST_TIME" --mem="$FAST_MEM" hpc/run_algorithm.sbatch jobs/fast.tsv)
  echo "fast algorithms: job $F ($nf tasks)"; deps="$F"
  P=$(sbatch --parsable $C --dependency=afterany:"$F" --array=1-"$nd" --cpus-per-task="$COMBINE_CPUS" \
        --time="$COMBINE_TIME" --mem="$COMBINE_MEM" hpc/combine.sbatch jobs/datasets.txt)
  echo "first combine (fast algorithms only): job $P"
fi
if [ "$ns" -gt 0 ]; then
  S=$(sbatch --parsable $C --array=1-"$ns"%"$MAX_PARALLEL" --cpus-per-task="$ALG_CPUS" \
        --time="$SLOW_TIME" --mem="$SLOW_MEM" hpc/run_algorithm.sbatch jobs/slow.tsv)
  echo "slow algorithms: job $S ($ns tasks)"; deps="${deps:+$deps:}$S"
fi
if [ -n "$deps" ]; then
  Z=$(sbatch --parsable $C --dependency=afterany:"$deps" --array=1-"$nd" --cpus-per-task="$COMBINE_CPUS" \
        --time="$COMBINE_TIME" --mem="$COMBINE_MEM" hpc/combine.sbatch jobs/datasets.txt)
  echo "final combine (all algorithms): job $Z"
fi
echo "Progress: squeue -u $USER   |   cat $RESULTS/status.tsv   |   results: $RESULTS/summary.csv"
