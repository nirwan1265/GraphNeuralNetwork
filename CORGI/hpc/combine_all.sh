#!/bin/bash
# After the dataset jobs: ACAT over every dataset's edge lists + R-GCN matrices,
# then score everything against the gold standards. Light: run on a login or
# interactive node, or `sbatch --mem=64G --time=4:00:00 hpc/combine_all.sh`.
#     bash hpc/combine_all.sh                    # every dataset in results/
#     METHOD=rank_average bash hpc/combine_all.sh
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source hpc/config.sh
activate_env
METHOD=${METHOD:-acat}
for R in "$RESULTS"/*/; do
  d=$(basename "$R"); B="$BENCH/$d"
  [ -d "$R/lists" ] || continue
  args=(); [ -f "$B/regulators.txt" ] && args+=(--regulators "$B/regulators.txt")
  rec=()
  if [ -d "$R/gcn" ] && ls "$R"/gcn/*.npz >/dev/null 2>&1; then rec=(--reconstructions "$R/gcn")
  elif [ -f "$R/rgcn.npz" ]; then rec=(--reconstructions "$R/rgcn.npz")
  else echo "$d: no GCN matrices - raw lists only"; fi
  echo "== $d"
  corgi combine "$R/lists" --expression "$B/expression.csv" --method "$METHOD" "${rec[@]}" \
    -o "$R/fused_edges.csv" "${args[@]}" || { echo "$d: combine failed"; continue; }
  ls "$B"/gold.* >/dev/null 2>&1 && python hpc/score_benchmarks.py --bench "$BENCH" --results "$RESULTS" --dataset "$d" > /dev/null
done
python - <<PY
import sys; sys.path.insert(0, "hpc")
from pathlib import Path
from score_benchmarks import summary
t = summary(Path("$RESULTS"))
print(t.round(3).to_string() if len(t) else "no scores")
PY
echo "AUPR table: $RESULTS/summary.csv"
