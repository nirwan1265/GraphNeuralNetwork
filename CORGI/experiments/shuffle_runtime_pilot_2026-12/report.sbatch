#!/bin/bash
#SBATCH --job-name=corgi-shuffle5-report
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/shuffle5_report_%j.out
#SBATCH --export=ALL
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/config.sh
# Use the already activated environment inherited from the submitting shell.
set -u
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python experiments/shuffle_runtime_pilot_2026-12/pilot.py report --out "$1"
