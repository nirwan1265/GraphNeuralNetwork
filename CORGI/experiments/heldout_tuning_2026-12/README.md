# WP1: label-free selection harness (December 2026)

Question: can a configuration be chosen entirely by recovery of other
algorithms' predicted edges? This is a surrogate criterion, not biological
validation, and it may favor correlated inference errors.

The timing acceptance run uses all cached algorithms on `dream4_mf100_1`,
20 configurations (`grid.json`), 3 deterministic masks, 300 epochs maximum,
and a Slurm array with at most 8 concurrent one-CPU tasks. No gold standard
is read. `summarize.py` requires all tasks with matching input/protocol hashes.

Protocol decisions resolving ambiguities in PLAN_2026-12.md:

- Five negatives per positive (not the contradictory “equal-size” wording).
- Cross recovery uses the ACAT consensus of the *other* algorithms. It does
  not fit the held-out algorithm's decoder. Directed inputs retain direction.
- Validation targets are the algorithm's fixed top 10% (or an explicit fixed
  degree budget). Cross positives must be absent from every candidate training
  topology, making positives/negatives identical across the density grid.
- Hidden unordered pairs are removed in both directions. Validation positives
  and negatives never enter the training loss or training negative pool.
- Within-algorithm recovery uses three masks of the first eligible algorithm
  in alphabetical order, fixed before fitting. Cross recovery uses one fixed
  panel for each algorithm and averages algorithms equally. A panel
  without positives or enough 5:1 negatives is recorded as skipped; the same
  panels are skipped for all configurations. All-skipped selection fails.
- Ties within 0.005 prefer fewer parameters, then fewer epochs, then a stable
  configuration ordering. The complete grid must finish before selection.
- The selected configuration and both surrogate scores can be saved into
  reconstruction `.npz` metadata with `corgi tune --save`.

The existing file-based gold-standard reader is moved out of `corgi/` into
`hpc/score_benchmarks.py`. Legacy package scoring entry points fail explicitly;
numeric metric utilities remain available for scoring already supplied arrays.

This dataset's biological results were inspected before this plan. It is a
development benchmark, not an untouched biological test.

## Acceptance result (4 December 2026)

All 20 tasks completed successfully. First task start to last task end was
12.28 minutes, including scheduler gaps between waves: **passes the
under-30-minute, eight-CPU acceptance**. The tasks allocated 24.58
CPU-minutes in total; individual task elapsed times were 37–127 seconds.
The final wave's reservation was shortened from 30 to 5 minutes after observing
prior task runtimes; model settings were unchanged. See `scheduler.psv`.

| Configuration | Cross-algorithm AP | Held-out input-edge AP |
|---|---:|---:|
| Selected: hidden 8, embedding 16, 200 epochs | 0.2217 | 0.2687 |
| Highest cross score: hidden 16, embedding 16, 300 epochs | 0.2235 | 0.2857 |

The selected model is within 0.005 of the highest cross score and has fewer
parameters. All configurations use top_x=0.1. The input has 31
algorithms; cross AP averages 31 eligible algorithms. The
within-algorithm reference is `ANOVA`, with three masks.
These are algorithm-edge recovery scores, **not biological AUPR**.

Validation: 122 tests passed, 1 skipped (optional dependency), with two existing
NARROMI warnings. The tuning module contains no gold-file reader. Package
file-based scoring entry points reject calls before opening a label file.
`results.csv` contains every configuration; `selected.json` includes all panel
counts, hashes, scores and selection details. No biological labels were read.


## Reproduction

From `CORGI/` with its environment activated:

```bash
sbatch -p compute -A maize_cpu --cpus-per-task=1 --mem=4G --time=00:30:00 \
  --array=0-19%8 --output=experiments/heldout_tuning_2026-12/tasks/slurm_%A_%a.log \
  hpc/tune_array.sbatch dream4_mf100_1 \
  experiments/heldout_tuning_2026-12/grid.json \
  experiments/heldout_tuning_2026-12/tasks
python experiments/heldout_tuning_2026-12/summarize.py
```

For a small local run, `corgi tune LISTS --expression expression.csv --grid
GRID.json -o selection.json --save reconstructions.npz` performs the whole grid,
selects and saves final reconstructions. Add `--regulators regulators.txt` for
ordered TF-source pairs. `--target-degree` fixes validation targets independently
of graph densities in the grid. Array tasks use `--config-index` and cannot save
final reconstructions until the entire grid has been collected.
