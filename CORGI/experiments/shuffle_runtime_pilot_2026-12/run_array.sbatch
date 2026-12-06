#!/bin/bash
#SBATCH --job-name=corgi-shuffle5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --array=0-149%4
#SBATCH --output=logs/shuffle5_%A_%a.out
#SBATCH --export=ALL
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
# Use the already activated environment inherited from the submitting shell.
set -u
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python experiments/shuffle_runtime_pilot_2026-12/pilot.py run \
  --out "$1" --task-id "$SLURM_ARRAY_TASK_ID"
