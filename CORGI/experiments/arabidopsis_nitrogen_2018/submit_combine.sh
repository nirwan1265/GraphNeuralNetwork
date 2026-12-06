#!/bin/bash
set -euo pipefail
experiment=experiments/arabidopsis_nitrogen_2018
test -f "$experiment/pipeline.py" || { echo 'Run from CORGI/'; exit 1; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python "$experiment/pipeline.py" ready
out="$PWD/$experiment/artifacts"
test ! -e "$out/acat_jobs.tsv" || { echo 'ACAT submission already started: inspect artifacts/acat_jobs.tsv'; exit 1; }
mkdir -p logs
(set -o noclobber; printf 'tissue\tjob_id\n' > "$out/acat_jobs.tsv")
for tissue in roots shoots; do
  job=$(sbatch --parsable "$@" --job-name="ara-$tissue-acat" "$experiment/combine.sbatch" "$tissue")
  printf '%s\t%s\n' "$tissue" "$job" | tee -a "$out/acat_jobs.tsv"
done
