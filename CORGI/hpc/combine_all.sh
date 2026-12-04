#!/bin/bash
# After the jobs: every combination of {acat, vote, rank_average} x {no GCN,
# per-algorithm GCN, joint GCN} for every dataset, then the AUPR table.
#     sbatch -J corgi_combine -o logs/combine_all.out --cpus-per-task=4 --mem=96G \
#            --time=12:00:00 hpc/combine_all.sh
#     METHODS=acat GCN=none,separate bash hpc/combine_all.sh     # a subset
# Uses whatever has finished; rerun any time.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source hpc/config.sh
activate_env
python hpc/combine_variants.py --bench "$BENCH" --results "$RESULTS" \
  --methods "${METHODS:-acat,vote,rank_average}" --gcn "${GCN:-none,separate,joint}"
for R in "$RESULTS"/*/; do
  d=$(basename "$R")
  [ -d "$R/fused" ] && ls "$BENCH/$d"/gold.* >/dev/null 2>&1 && \
    python hpc/score_benchmarks.py --bench "$BENCH" --results "$RESULTS" --dataset "$d" > /dev/null
done
python - <<PY
import sys; sys.path.insert(0, "hpc")
from pathlib import Path
from score_benchmarks import summary
t = summary(Path("$RESULTS"))
c = t[[i.startswith("CORGI") for i in t.index]]
print(c.round(3).to_string() if len(c) else "no scores")
PY
echo "Full AUPR table (every algorithm, every GCN matrix, every CORGI variant): $RESULTS/summary.csv"
