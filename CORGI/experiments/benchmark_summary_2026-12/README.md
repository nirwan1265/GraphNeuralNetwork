# Saved benchmark results and rank sums

This is a summary of existing results, not a new training experiment.

The [results page](../../docs/BENCHMARK_RESULTS_2026-12.md) reports AUPR,
individual algorithm counts, the best individual algorithm and GCN + ACAT's
rank. Current and earlier configurations are kept separate. The five DREAM4
100-gene time-series networks are marked as the historical tuning set.

## Files

- `input_scores.csv`: full-precision AUPR snapshot, with dataset, method,
  configuration panel and individual/ensemble status. Each panel contains its
  own matched evaluation results; panels must not be pooled as one model.
- `sources.json`: source CSV paths relative to `CORGI/`, with SHA-256 hashes.
- `dataset_summary.csv`: all 20 dataset/configuration rows (18 unique datasets).
  The results page shows current E. coli and simulated runs, retaining their
  earlier counterparts here for traceability.
- `individual_rank_sum_18.csv` and `individual_ranks_18.csv`: overall and
  per-dataset ranks for the 26 individual methods with results on all 18 networks.
- `individual_rank_sum_13.csv` and `individual_ranks_13.csv`: a separate summary
  excluding the five historical tuning networks; these 13 networks have also
  been examined during development.
- `current_rank_sum_2.csv` and `current_ranks_2.csv`: the two current DREAM5
  experiments, comparing 28 individual algorithms, raw ACAT and GCN + ACAT.
- `summarize.py`: standard-library-only summary generator. It reads saved score
  tables, never gold standards, expression matrices or prediction arrays.

Each dataset has equal weight. Rankings use unrounded AUPR and average ranks
for exact ties. Lower rank sums and mean ranks are better. The comparison set
is fixed within each leaderboard and includes only methods with all required
results. Counts therefore differ from some full per-dataset comparisons.
The 18-dataset summary gives 15/18 of its weight to DREAM4; it is a descriptive
benchmark summary, not a universally best-algorithm claim. No model or member
selection is performed from these rankings.

## Reproduce

From `CORGI/`, regenerate the documentation and tables from the committed snapshot:

```bash
python experiments/benchmark_summary_2026-12/summarize.py --from-snapshot
```

To refresh the snapshot from the original saved score files, where available:

```bash
python experiments/benchmark_summary_2026-12/summarize.py
```

The individual-method global table uses the 13-dataset WP2 raw-score records
and the five historical time-series benchmark score files. It does not
substitute per-dataset winners or duplicate the two current DREAM5 experiments.
For the current simulated experiment, GLASSO is excluded: its saved score is
a reference and it is not one of the matched 28 model inputs.

The current GCN has results on only two datasets, so it receives no 18-dataset
rank. Its two-dataset rank sum ties raw ACAT and GENIE3_RF at 10 (mean rank 5).
GENIE3_RF leads the 26-method individual comparison over all 18 datasets
with rank sum 74 (mean rank 4.11).

## Validation

Snapshot regeneration must preserve all generated file bytes. For each
dataset, ranks must sum to n(n+1)/2, including ties. Dataset counts and the
identical 28-member current input sets are asserted by the generator.
Validation on December 5, 2026: all source hashes matched; regeneration, tie
handling, rank sums and documentation links passed. The required repository
check, `python -m pytest -q`, passed: **137 passed, 1 skipped** (Slurm job 2345237).
