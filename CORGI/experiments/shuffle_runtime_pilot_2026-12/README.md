# Five-shuffle runtime pilot

Prepared for execution by the user; no pilot inference has been run by Codex.
This is a feasibility measurement, not a calibrated-p-value or accuracy experiment.

## Fixed scope

- One dataset: `dream4_mf100_1`, 100 genes x 100 multifactorial samples.
- Exactly the 30 algorithms in `filtered_acat_2026-12/records/dream4_mf100_1/filtered.members.txt`.
  No performance-based selection and no dropping slow members.
- Five independent shuffles, seeds 2026120501–2026120505. The CSV is genes x
  samples, so independently permute **each gene row**, preserving its values.
  All algorithms receive the same shuffled matrix for a given replicate.
- Same inference CLI/default hyperparameters as `hpc/run_algorithm.sbatch`:
  `python -m corgi.cli run EXPRESSION -a METHOD --no-fuse --allow-slow --strict -o OUTPUT`.
  No algorithm seed overrides: stochastic wrappers keep their existing seeds/defaults.
  The shuffle seeds affect input permutation only. This does not guarantee
  bitwise deterministic outputs for wrappers without deterministic defaults.
- Fixed eight CPUs per task and existing wrapper defaults; resource limits are
  documented pilot settings, not a claim that every historical job used eight CPUs.
- No gold-standard files, scoring scripts, result metrics, GCN, fusion, parameter
  tuning, or 100-shuffle submission. Only the historical **member list** is read.
  Package source, original and shuffled input hashes, registered defaults, Python
  environment, task commands, output hashes and resource measurements are saved.
- Five shuffles have p-value resolution 1/6: do not compute or interpret edge
  significance from this pilot. A future experiment must also address wrapper
  score normalization and the validity of the chosen null before comparing scores.

## Server commands

```bash
cd /share/maize/ntanduk/GraphNeuralNetwork
git pull --ff-only origin main
cd CORGI
bash experiments/shuffle_runtime_pilot_2026-12/submit.sh --partition=compute --account=maize_cpu
```

The environment must already be active in the submitting shell. Both batch
scripts inherit it with `--export=ALL`; neither activates conda again.

If the pull is blocked by the previous filtered-GCN results that were already
published from the Mac, preserve those local files in a stash before pulling:

```bash
cd /share/maize/ntanduk/GraphNeuralNetwork
git stash push -u -m "Server filtered-GCN results backup before pilot pull" -- \
  README.md CORGI/README.md CORGI/docs/BENCHMARK_RESULTS_2026-12.md \
  CORGI/experiments/filtered_gcn_acat_2026-12
git pull --ff-only origin main
```

Keep that stash as a backup; do not automatically pop it over the published
results. `-u` saves untracked files but leaves ignored prediction artifacts on
disk. No server push is required.

`submit.sh` prepares the five inputs on the login node (no inference), submits
150 array tasks with at most four concurrent, then submits a dependent report
job using `afterany` so failures are reported too. It does not install or update
dependencies or download missing algorithm wrappers. Use the existing configured
server environment that ran the original algorithms. Missing dependencies fail
explicitly, rather than silently changing the member set.

Each array task requests **8 CPUs, 16 GB RAM, 15 minutes**, not an exclusive node.
Inference has a **10-minute timeout**; the extra five minutes allow startup,
imports, source checks and output recording. Timeout kills the subprocess group.
This cap is an engineering safeguard; it does not change algorithm hyperparameters.
If a member cannot finish, its cost is unresolved and there is no full-ensemble
100-shuffle estimate. Do not interpret its timeout as an exclusion recommendation.

Do not override CPU counts or array dimensions on submission: they are fixed in
the protocol. Optional submission arguments are intended for account/partition/QOS.
Preparation refuses an existing output directory, and tasks refuse reused task
directories, preventing cached or mixed runs. If submission fails after preparation,
manually submit `run_array.sbatch ABSOLUTE_ARTIFACTS_PATH`; do not prepare again.
Do not pull new inference-code changes or modify the environment during the run.

## Inspect runtime

```bash
squeue -u "$USER"
cat experiments/shuffle_runtime_pilot_2026-12/artifacts/RUNTIME_REPORT.md
cat experiments/shuffle_runtime_pilot_2026-12/artifacts/summary.json

# Scheduler resource measurements (includes task/setup accounting):
pilot_job=$(cat experiments/shuffle_runtime_pilot_2026-12/artifacts/array_job_id.txt)
sacct -j "$pilot_job" --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS,ExitCode
```

The report appears after the array finishes. To refresh a partial/final report:

```bash
python experiments/shuffle_runtime_pilot_2026-12/pilot.py report
```

Outputs under ignored `artifacts/`:

- `protocol.json`, `environment.txt`, `inputs/`: frozen inputs/settings.
- `tasks/NNN/record.json`, `algorithm.log`, `run/`: per-task timings, CPU time,
  process RSS, commands, validated edge output and failures.
- `runtime_tasks.csv`, `runtime_by_algorithm.csv`, `summary.json`, `RUNTIME_REPORT.md`.

Projection for each fully completed algorithm is `100 * mean(five task runtimes)`.
Summing yields sequential task-hours; multiplying by eight estimates allocated
CPU-hours; dividing by four gives an ideal wall-time lower bound (queue delays,
setup and stragglers excluded). Report measured CPU time separately from allocated
CPU-hours. Incomplete/failed/censored members get no projected full cost. A killed
task can lack its final timing record; check `sacct` for that allocation.

**Stop after this report.** Review failures, compute cost, and score usability before
deciding whether a 100-shuffle experiment is worthwhile. No benchmark tables or
defaults change, and no claim about biological accuracy follows from this pilot.

## Code validation before publication

Full package suite: **155 passed, 1 skipped**, four existing numeric warnings.
Executed on the development Mac with OMP/OpenBLAS/MKL/LOKY thread limits set to
one after a native-library abort in the initial unrestricted-thread attempt.
Seven new checks cover independent gene-wise shuffling, frozen membership/input
integrity, inference-only commands, invalid edge output, censored runtime estimates,
worker success/timeout records, and refusal to reuse output directories.
Worker tests use tiny synthetic subprocesses, not inference algorithms. All three
shell scripts pass `bash -n`. The server pilot itself has not been launched.
