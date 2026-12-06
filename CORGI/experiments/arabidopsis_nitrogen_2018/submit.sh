#!/bin/bash
# Run from CORGI/ with corgi_env already active. No activation or installation.
set -euo pipefail
experiment=experiments/arabidopsis_nitrogen_2018
test -f "$experiment/pipeline.py" || { echo 'Run from CORGI/'; exit 1; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export DYNGENIE3_PATH="${DYNGENIE3_PATH:-/usr/local/usrapps/maize/ntanduk/corgi_ext/dynGENIE3/dynGENIE3_python}"
test -f "$DYNGENIE3_PATH/dynGENIE3.py" || { echo 'Set DYNGENIE3_PATH to the installed source directory'; exit 1; }
command -v Rscript >/dev/null
command -v sbatch >/dev/null
python -c 'import numpy, pandas, scipy, openpyxl'
out="$PWD/$experiment/artifacts"
test ! -e "$out/jobs.tsv" || { echo 'Submission already started: inspect artifacts/jobs.tsv before any retry.'; exit 1; }
for tissue in roots shoots; do
  if [ ! -f "$out/$tissue/protocol.json" ]; then
    python "$experiment/pipeline.py" prepare --tissue "$tissue"
  fi
done
python "$experiment/pipeline.py" status
mkdir -p logs
(set -o noclobber; printf 'tissue\talgorithm\tjob_id\n' > "$out/jobs.tsv")
for tissue in roots shoots; do
  while IFS= read -r algorithm; do
    job=$(sbatch --parsable "$@" --job-name="ara-$tissue-$algorithm" \
      "$experiment/run.sbatch" "$out/$tissue" "$algorithm")
    printf '%s\t%s\t%s\n' "$tissue" "$algorithm" "$job" | tee -a "$out/jobs.tsv"
  done < "$out/$tissue/members.txt"
done
echo 'Submitted 42 separate jobs (21 per tissue). ACAT is a later, separate step.'
