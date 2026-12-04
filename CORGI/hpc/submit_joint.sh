#!/bin/bash
# One joint-GCN job per dataset: one R-GCN over all of the dataset's edge lists
# (the algorithms learn from each other), -> results/<dataset>/rgcn.npz.
# Run once the algorithm jobs are done (it uses whatever lists exist).
#     bash hpc/submit_joint.sh                      # every dataset with results
#     bash hpc/submit_joint.sh dream5_net3_ecoli
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/config.sh
mkdir -p logs
C=$(sbatch_common)
sets=("$@"); [ ${#sets[@]} -gt 0 ] || sets=($(ls "$RESULTS"))
for d in "${sets[@]}"; do
  [ -d "$RESULTS/$d/lists" ] || continue
  id=$(sbatch --parsable $C -J "corgi_${d}_joint" -o "logs/corgi_${d}_joint.out" \
        --cpus-per-task="$GCN_CPUS" --mem="$GCN_MEM" --time="$GCN_TIME" hpc/reconstruct.sbatch "$d")
  echo "$d -> joint GCN job $id"
done
