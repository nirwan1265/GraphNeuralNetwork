#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/covid_%x_%j.out
#SBATCH --export=ALL
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python experiments/covid_positive_longitudinal_2026-12/pipeline.py run \
  --out "$1" --algorithm "$2"
