#!/bin/bash
#SBATCH --job-name=corgi-tune
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
activate_env || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Arguments: dataset, grid, output directory, optional network snapshot folder.
D="$1"; GRID="$2"; OUT="$3"; LISTS="${4:-results/$D/lists}"
mkdir -p "$OUT"
reg=(); [ ! -f "benchmarks/$D/regulators.txt" ] || reg=(--regulators "benchmarks/$D/regulators.txt")
python -m corgi.cli tune "$LISTS" --expression "benchmarks/$D/expression.csv" \
  --grid "$GRID" --threads 1 --config-index "$SLURM_ARRAY_TASK_ID" \
  -o "$OUT/task_$SLURM_ARRAY_TASK_ID.json" "${reg[@]}"
rc=$?
echo "$rc" > "$OUT/task_$SLURM_ARRAY_TASK_ID.exit"
exit "$rc"
