#!/bin/bash
# ONE ALGORITHM x ONE DATASET = ONE JOB: the algorithm, then the GCN on its
# network, in the same job. Nothing waits for anything else.
# Per dataset: one job array of its fast algorithms, one of its slow ones (longer
# time limit). Optional, later: a joint R-GCN over all of a dataset's algorithms,
#     sbatch --cpus-per-task=16 --mem=96G --time=1-00:00:00 hpc/reconstruct.sbatch <dataset>
#     bash hpc/submit_all.sh                          # every dataset in benchmarks/
#     bash hpc/submit_all.sh dream4_ts10_1 dream5_net3_ecoli
#     ALGORITHMS=PORTIA,CLR bash hpc/submit_all.sh dream4_ts10_1   # some algorithms only
# Afterwards: bash hpc/combine_all.sh   (ACAT + AUPR table)
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/config.sh
activate_env
mkdir -p logs jobs
C=$(sbatch_common)
sets=("$@"); [ ${#sets[@]} -gt 0 ] || sets=($(ls "$BENCH" | grep -v README))
sel=(); [ -n "${ALGORITHMS:-}" ] && sel=(--algorithms "$ALGORITHMS")
total=0
for d in "${sets[@]}"; do
  [ -f "$BENCH/$d/expression.csv" ] || { echo "skip $d: no $BENCH/$d/expression.csv"; continue; }
  python hpc/make_jobs.py --bench "$BENCH" --out "jobs/$d" --datasets "$d" "${sel[@]}" > /dev/null
  nf=$(wc -l < "jobs/$d/fast.tsv"); ns=$(wc -l < "jobs/$d/slow.tsv")
  deps=""
  if [ "$nf" -gt 0 ]; then
    F=$(sbatch --parsable $C -J "corgi_${d}_fast" --array=1-"$nf"%"$MAX_PARALLEL" \
          --cpus-per-task="$ALG_CPUS" --time="$FAST_TIME" --mem="$FAST_MEM" \
          hpc/run_algorithm.sbatch "jobs/$d/fast.tsv")
    deps="$F"
  fi
  if [ "$ns" -gt 0 ]; then
    S=$(sbatch --parsable $C -J "corgi_${d}_slow" --array=1-"$ns"%"$MAX_PARALLEL" \
          --cpus-per-task="$ALG_CPUS" --time="$SLOW_TIME" --mem="$SLOW_MEM" \
          hpc/run_algorithm.sbatch "jobs/$d/slow.tsv")
    deps="${deps:+$deps:}$S"
  fi
  total=$((total + nf + ns))
  printf "%-22s %2d fast + %2d slow jobs  (arrays %s%s)\n" "$d" "$nf" "$ns" "${F:-}" "${S:+, $S}"
  unset F S
done
echo "$total jobs submitted (each: one algorithm + its GCN)."
echo "Watch: squeue -u ${USER:-$(id -un)}  |  cat $RESULTS/<dataset>/status.tsv  |  logs in logs/"
