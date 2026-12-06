#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/arabidopsis_%x_%j.out
#SBATCH --export=ALL
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python experiments/arabidopsis_nitrogen_2018/pipeline.py run --out "$1" --algorithm "$2"
