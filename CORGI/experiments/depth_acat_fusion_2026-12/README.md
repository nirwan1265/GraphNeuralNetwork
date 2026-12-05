# ACAT with frozen depth ensembles as one extra member

## Fixed protocol

The user authorized two combinations on E. coli and DREAM5 simulated:

1. The same 28 raw algorithms plus the frozen depth-0/1/2 mean-rank ensemble.
2. The same 28 raw algorithms plus the frozen depth-0/1/2 vote-ranked ensemble.

Each combination has **29 equally weighted members**. The depth ensemble counts
as one, and each original algorithm still counts as one. We use the unchanged
native rank-to-pvalue and Cauchy transforms, not an average of final scores or
an ACAT operation treating the already-combined raw baseline as one member.

All input scores and the depth ensembles are frozen. The vote member uses the
existing full ranking (3/2/1/0 votes, then mean percentile rank), including lower
vote tiers below the majority network. No new threshold or binary filter is
introduced. Its existing member budgets remain 626 E. coli / 756 simulated.

Before producing the new outputs, reconstruct the frozen raw ACAT baseline
and all four earlier raw-plus-single-depth fusions to tolerance 1e-13. Freeze
both new combinations on both datasets before a separate external scorer reads
gold. Report AUPR (average precision), AUROC and TP/FP/FN/precision/recall at top
100/500/1000/2000 **labelled directed pairs**. Unlabelled pairs are not negatives.
Also report gained/lost true and false edges against raw ACAT at each budget.

No model training, gold-based tuning, new member selection or default changes.
Both benchmarks have already been examined; this is a fixed diagnostic test,
not fresh held-out confirmation. Large arrays stay in ignored HPC artifacts.

## Results

Completed **job 2339308** on 2026-12-05, exit 0, wall time **1m48s**. Package
suite: **137 passed, 1 skipped**. No retraining. The frozen raw baselines and
all eight earlier single-depth fusion vectors reproduced **exactly**, with
maximum absolute difference zero on both datasets. New outputs on both
datasets froze before the separate scorer read gold. Result hashes, budgets,
TP/FP/FN identities and gained/lost counts were independently verified.

### AUPR and top 1,000 labelled pairs

| Dataset | Combination | AUPR | TP | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: |
| E. coli | Raw ACAT | 0.107332 | 272 | 728 | 1794 |
| E. coli | + depth average | 0.108143 | 272 | 728 | 1794 |
| E. coli | + depth vote | 0.108159 | 272 | 728 | 1794 |
| Simulated | Raw ACAT | 0.275334 | 667 | 333 | 3345 |
| Simulated | + depth average | 0.274860 | 665 | 335 | 3347 |
| Simulated | + depth vote | 0.274876 | 664 | 336 | 3348 |

E. coli AUPR increases by **0.000812** with the depth average and **0.000827**
with the depth vote. Both keep the same number of truths and false positives
at top 1,000 as raw ACAT. Each gains one true edge and loses another; the average
also swaps nine false edges for nine others, and the vote swaps ten for ten.

Simulated AUPR decreases by **0.000475** with the depth average and **0.000458**
with the depth vote. At top 1,000 the average gains 8 truths but loses 10 (net
-2 TP, +2 FP), while the vote gains 8 and loses 11 (net -3 TP, +3 FP).

### Other fixed labelled budgets

Cells are TP / FP; selection is within explicitly labelled directed pairs.

| Dataset | Combination | Top 100 | Top 500 | Top 2,000 |
| --- | --- | --- | --- | --- |
| E. coli | Raw ACAT | 63 / 37 | 211 / 289 | 331 / 1669 |
| E. coli | + depth average | 69 / 31 | 212 / 288 | 332 / 1668 |
| E. coli | + depth vote | 69 / 31 | 212 / 288 | 332 / 1668 |
| Simulated | Raw ACAT | 80 / 20 | 378 / 122 | 1002 / 998 |
| Simulated | + depth average | 81 / 19 | 375 / 125 | 997 / 1003 |
| Simulated | + depth vote | 81 / 19 | 376 / 124 | 996 / 1004 |

Both new members improve E. coli top-100 TP by six (63 to 69), with only one
additional TP at 500 and 2,000. On simulated they gain one TP at top 100 but
lose truths at the larger budgets. A small early-ranking benefit does not
translate into a consistent overall improvement.

### Verdict

Adding a depth ensemble as one equal-weight ACAT member gives a small E. coli
ranking gain, but a small simulated decline. Neither demonstrates a consistent
benefit over raw ACAT across these two datasets. The average and vote versions
are very similar. This is a deterministic comparison of existing three-seed
ensembles, not independent new fits or a statistical reliability test. No
fusion weight, budget or ensemble membership was selected using these scores,
no follow-up sweep was run, and no default changed.

For context, the previously frozen E. coli raw-plus-three-layer result was
0.111683 AUPR, higher than either new combination; the previous simulated
raw-plus-zero-layer result was 0.275554. Those historical values are diagnostic
context, not grounds for choosing different models per dataset using gold.

## Files and reproduction

- `experiment.py`: label-free combination, 28+1 membership, frozen raw/member
  hashes, historical equivalence checks and both-dataset freeze.
- `score.py`: separate post-freeze labelled scoring and raw-reference checks.
- `run.sbatch`, `execution.json`: activation, tests, calculation and scoring job.
- `protocol.json`, `records/`, `FROZEN_ALL.json`: exact rules, members, source/input
  hashes and frozen prediction references.
- `results.csv`: AUPR/AUROC and TP/FP/FN/precision/recall at all four budgets.
- `comparisons.csv`: AUPR and TP/FP deltas against raw ACAT.
- `changes_vs_raw.csv`: true/false edges gained and lost at each budget.
- `RESULTS_FROZEN.json`: result checksums tied to the prediction freeze.

From CORGI, activate `/usr/local/usrapps/maize/ntanduk/corgi_env` before running
`python experiments/depth_acat_fusion_2026-12/score.py` to reproduce scoring with
existing HPC arrays. The batch executes the full workflow but refuses an
existing protocol rather than overwriting frozen artifacts. Large arrays remain
on HPC under ignored `artifacts/` or the referenced prior experiments. Core
package files and older frozen source/prediction files were not modified.
