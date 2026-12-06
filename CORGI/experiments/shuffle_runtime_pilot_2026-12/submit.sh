#!/bin/bash
# Run from CORGI with its conda environment already activated. Never submits 100 shuffles.
set -euo pipefail
pilot_dir=experiments/shuffle_runtime_pilot_2026-12
test -f "$pilot_dir/pilot.py" || { echo 'Run this script from CORGI/'; exit 1; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs
pilot_out="$PWD/$pilot_dir/artifacts"
python "$pilot_dir/pilot.py" prepare --out "$pilot_out"
pilot_job=$(sbatch --parsable "$@" "$pilot_dir/run_array.sbatch" "$pilot_out")
pilot_job=${pilot_job%%;*}
printf '%s\n' "$pilot_job" > "$pilot_out/array_job_id.txt"
report_job=$(sbatch --parsable "$@" --dependency="afterany:$pilot_job" "$pilot_dir/report.sbatch" "$pilot_out")
printf '%s\n' "$report_job" > "$pilot_out/report_job_id.txt"
printf 'Array: %s (150 tasks, max four concurrent)\nReport: %s\nOutput: %s\n' "$pilot_job" "$report_job" "$pilot_out"
