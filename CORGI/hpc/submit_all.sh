#!/bin/bash
# Submit one job per dataset (one node each): every algorithm + the R-GCN.
#     bash hpc/submit_all.sh                     # every dataset in benchmarks/
#     bash hpc/submit_all.sh dream4_ts10_1 dream5_net3_ecoli
# Then, when they are done:  bash hpc/combine_all.sh   (ACAT + scores)
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/config.sh
mkdir -p logs
C=$(sbatch_common)
sets=("$@"); [ ${#sets[@]} -gt 0 ] || sets=($(ls "$BENCH"))
for d in "${sets[@]}"; do
  [ -f "$BENCH/$d/expression.csv" ] || { echo "skip $d: no $BENCH/$d/expression.csv"; continue; }
  id=$(sbatch --parsable $C -J "corgi_$d" hpc/run_dataset.sbatch "$d")
  echo "$d -> job $id"
done
echo "Watch: squeue -u ${USER:-$(id -un)}   |   per algorithm: cat $RESULTS/<dataset>/status.tsv"
