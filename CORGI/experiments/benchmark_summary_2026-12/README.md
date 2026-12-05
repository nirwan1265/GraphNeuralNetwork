# Saved benchmark results and rank sums

This is a summary of existing results, not a new training experiment.

The [repository README](../../../README.md), [package README](../../README.md)
and [results page](../../docs/BENCHMARK_RESULTS_2026-12.md) show the full tables inline: AUPR,
individual algorithm counts, the best individual algorithm and GCN + ACAT's
rank. Per-algorithm, joint and voting-graph configurations are kept separate. The five DREAM4
100-gene time-series networks are marked as the historical tuning set.

## Files

- `input_scores.csv`: full-precision AUPR snapshot, with dataset, method,
  configuration panel and individual/ensemble status. Each panel contains its
  own matched evaluation results; panels must not be pooled as one model.
- `sources.json`: source CSV paths relative to `CORGI/`, with SHA-256 hashes.
- `dataset_summary.csv`: all 20 dataset/configuration rows (18 unique datasets).
  All configurations appear in separately labelled tables on the README.
- `gcn_acat_rank_sum_13.csv` and `gcn_acat_ranks_13.csv`: the primary comparison,
  using the per-algorithm GCN + ACAT workflow on all five DREAM4 multifactorial,
  five DREAM4 10-gene time-series and three DREAM5 datasets. Every dataset is
  ranked against the same 26 complete individual algorithms plus raw ACAT and
  GCN + ACAT. The input rows are `raw_plus_current` references from WP2, not
  the WP2-selected model or the two-dataset voting-graph variant.
- `individual_rank_sum_18.csv` and `individual_ranks_18.csv`: overall and
  per-dataset ranks for the 26 individual methods with results on all 18 networks.
- `individual_rank_sum_13.csv` and `individual_ranks_13.csv`: a separate summary
  excluding the five historical tuning networks; these 13 networks have also
  been examined during development.
- `current_rank_sum_2.csv` and `current_ranks_2.csv`: retained supporting tables
  for the separate voting-graph experiment on two DREAM5 datasets. These are
  not the primary 13-dataset rank comparison.
- `summarize.py`: standard-library-only summary generator. It reads saved score
  tables, never gold standards, expression matrices or prediction arrays.

Each dataset has equal weight. Rankings use unrounded AUPR and average ranks
for exact AUPR ties. Lower rank sums are better. Tied sums share an integer
position using competition ranking (1, 2, 2, 4). No mean-rank column is reported. The comparison set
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

The per-algorithm GCN + ACAT workflow has results on all 13 primary datasets:
its rank sum is 95, placing it fifth among 28 entries. Raw ACAT ranks first
with sum 54. The separate voting-graph model has results on only two datasets
and is not substituted into this comparison. GENIE3_RF leads the separate
26-method individual comparison over all 18 datasets with rank sum 74.

## Validation

Snapshot regeneration must preserve all generated file bytes. For each
dataset, ranks must sum to n(n+1)/2, including ties. Dataset counts and the
identical 28-member current input sets are asserted by the generator.
The initial summary passed all source-hash, regeneration, tie-handling,
rank-sum and documentation-link checks and the repository tests
(137 passed, 1 skipped; Slurm job 2345237). The inline-table revision adds an
independent check of all 13 dataset ranks and their summed leaderboard.
The revision passed source-hash, independent-rank, inline-table, reproduction
and link checks, plus **137 passed, 1 skipped** in the repository suite
(Slurm job 2345354, December 5, 2026).
