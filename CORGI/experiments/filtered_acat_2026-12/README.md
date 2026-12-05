# Filtered raw ACAT on thirteen datasets

Question: does the input-type compatibility correction change raw ACAT's AUPR
and aggregate rank relative to its original results and individual algorithms?

## Results

Filtered raw ACAT improved AUPR on **8/13** datasets and decreased it on **5/13**.
With the original comparison set held fixed, its rank sum improved from **54 to
51**. In the updated simultaneous comparison against eligible individuals and
the two historical ensembles, filtered raw ACAT is first (sum **56**), original
raw ACAT is second (62), and GENIE3_RF is third (70). Those sums use a different
competitor set and must not be compared directly with 54/51.

DREAM5 AUPR changed from 0.275083 to 0.277488 (simulated), 0.107332 to 0.107628
(E. coli), and 0.025296 to 0.025222 (yeast). These are modest mixed changes;
filtering does not make the ensemble the best method on each dataset.

All 13 original raw-ACAT predictions reproduced bit-for-bit. Every unchanged
individual and historical ensemble AUPR/AUROC reproduced within 1e-12.
[Full per-dataset tables and rank sums](TABLES.md) are also shown inline in both
GitHub READMEs and the benchmark documentation.

## Fixed protocol

- Five DREAM4 multifactorial 100-gene networks, five DREAM4 10-gene time-series
  networks and all three DREAM5 networks. The historical 100-gene time-series
  tuning set is excluded.
- Reuse the **original WP2 matched raw prediction vectors and candidate pairs**.
  Do not add algorithms that were absent from that comparison, change their
  scores, rerun inference, or train GCNs.
- Apply the input-requirement policy committed at `208e5a2`. The old frozen
  LEAP outputs cannot acquire the corrected ordered-trajectory contract from
  newer live files. Exclude them on temporal data; exclude LEAP for incompatible
  input requirements on unordered data. No accuracy-based member selection.
- Keep equal-weight package ACAT unchanged. Recompute the original unfiltered
  ACAT and require bit-identical predictions before any biological scoring.
- Save a protocol with source/input hashes, member lists, exclusion reasons and
  dataset metadata. Freeze **all 13** predictions before scoring starts.
- The separate scorer verifies every source and prediction hash before opening
  any gold standard. DREAM4 uses the same undirected pairs; DREAM5 preserves
  directed TF→target candidates and evaluates only explicitly labelled pairs.
- Report AUPR, AUROC and TP/FP/FN at fixed budgets; check every unchanged score
  against the original published table. Do not launch another filtering rule
  or weight sweep after seeing results.

The input correction was fixed before this run. These datasets have already
been inspected during development, so this is not a new blind validation set.

## Rank comparisons

`comparison.csv` reports paired AUPR and both fixed-reference and eligible-only
per-dataset ranks. `fixed_reference_rank_sums.csv` inserts **one ACAT variant
at a time** into the original common comparison set (26 original individual
methods plus the historical GCN + ACAT). It must reproduce the published raw
ACAT rank sum of 54. Legacy LEAP is a reference only in this comparison.

`primary_rank_sums.csv` compares the 25 eligible individual methods with complete
results on all 13 datasets, both raw-ACAT versions and the historical GCN + ACAT
(28 simultaneous competitors). Its comparison set differs from the fixed-reference
one; the sums must not be compared across those tables. All dataset contributions
have equal weight. Exact AUPR ties split occupied ranks; tied sums share an integer
position. We report rank sums, not mean ranks.

All individual methods are included in `results.csv`, with an eligibility flag.
Methods without results on every dataset still appear in each dataset's scores
but are not assigned misleading aggregate ranks over smaller dataset subsets.

## Files and execution

- `protocol.json`: fixed members, input/source hashes and rules before scoring.
- `records/<dataset>/`: member lists and frozen-output manifests.
- `FROZEN_ALL.json`: seal covering all thirteen datasets.
- `artifacts/`: prediction arrays, retained on HPC and excluded from Git.
- `results.csv`, `comparison.csv`, `edge_changes.csv`: full scores and changes.
- `primary_*.csv`, `fixed_reference_*.csv`, `original_individuals_*.csv`: ranks
  and their per-dataset inputs, so sums can be checked directly.
- `evaluation.json`: unchanged-score checks and hashes of every result CSV.
- [Full tables](TABLES.md), also displayed directly in the repository README.

From `CORGI/`, with the configured conda environment active:

```bash
sbatch experiments/filtered_acat_2026-12/predict.sbatch
# Only after the entire prediction job completes and FROZEN_ALL.json exists:
sbatch experiments/filtered_acat_2026-12/score.sbatch
python experiments/filtered_acat_2026-12/report.py
```

Prediction/scoring scripts refuse to overwrite sealed predictions or existing
scores. The report generator reads scored CSVs only and can be rerun safely.
No frozen files from earlier experiments are modified.

## Validation

Prediction job 2345918 completed in 69 seconds. The separate scoring and test
job 2345968 completed in 93 seconds: **148 passed, 1 skipped**. Source and
prediction hashes were rechecked after scoring; both rank-sum tables were
independently recomputed from the saved AUPRs. Rebuilding the historical tables
also preserves the filtered tables byte-for-byte. `validation.json` records
these checks and result hashes. No benchmark settings were changed after scoring.
