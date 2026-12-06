#!/bin/bash
# Run from CORGI/ with the user's environment ALREADY active.
set -euo pipefail
experiment=experiments/covid_positive_longitudinal_2026-12
test -f "$experiment/pipeline.py" || { echo 'Run from CORGI/'; exit 1; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export DYNGENIE3_PATH="${DYNGENIE3_PATH:-/usr/local/usrapps/maize/ntanduk/corgi_ext/dynGENIE3/dynGENIE3_python}"
test -f "$DYNGENIE3_PATH/dynGENIE3.py" || { echo 'Set DYNGENIE3_PATH to the installed source directory'; exit 1; }
command -v Rscript >/dev/null
command -v sbatch >/dev/null
python -c 'import openpyxl' || { echo "Install the workbook reader: python -m pip install 'openpyxl>=3.0.10'"; exit 1; }
out="$PWD/$experiment/artifacts"
if [ ! -f "$out/protocol.json" ]; then
  python "$experiment/pipeline.py" prepare --out "$out"
fi
# Verify hashes even when preparation was already performed separately.
python "$experiment/pipeline.py" status --out "$out"
test ! -e "$out/jobs.tsv" || { echo 'Already submitted: inspect jobs.tsv and status.csv; do not submit twice.'; exit 1; }
mkdir -p logs
# Atomic submission lock: retain partial job IDs if Slurm rejects a later job.
(set -o noclobber; printf 'algorithm\tjob_id\n' > "$out/jobs.tsv")
while IFS= read -r algorithm; do
  job=$(sbatch --parsable "$@" --job-name="covid-$algorithm" \
    "$experiment/run.sbatch" "$out" "$algorithm")
  printf '%s\t%s\n' "$algorithm" "$job" | tee -a "$out/jobs.tsv"
done < "$out/members.txt"
echo 'Submitted individual algorithm jobs. Fusion is a separate, explicit step after status review.'
