# ACAT with frozen 100-run two-layer GCN ensembles

## Fixed protocol

The user authorized both combinations on E. coli and DREAM5 simulated:

1. The same 28 raw algorithms plus the frozen arithmetic mean of 100 two-layer
   GCN predictions (seeds 2026–2125) as one extra member.
2. The same 28 raw algorithms plus the frozen 100-run selection-frequency
   ranking, with mean100 scores breaking frequency ties, as one extra member.

Each combination has **29 equally weighted members**, using the unchanged
native rank-to-pvalue, Cauchy transform and ACAT implementation. The raw ACAT
output itself is not treated as one member, and the 100 individual fits are
not added as 100 separate members. No strict 50–90% subset is chosen or tuned.
The frequency member ranks all eligible pairs using the existing fixed per-run
budgets (626 E. coli, 756 simulated) from the seed-consensus experiment.

Verify every frozen seed/ensemble input before calculating the combinations.
Recompute the raw baseline and earlier two-/three-layer ACAT fusions as checks.
Freeze both combinations on both datasets before a separate scorer reads gold.
No training, new thresholds, fusion weights, member selection or default change.

Report AUPR (average precision), AUROC, TP/FP/FN and precision/recall at top
100/500/1000/2000 labelled directed TF-target pairs, plus gained/lost true and
false edges versus raw ACAT. Unlabelled pairs are not counted as negatives.
These datasets have been examined before: this is a fixed diagnostic comparison,
not fresh held-out confirmation.

## Execution

From CORGI, submit `sbatch experiments/seed_acat_fusion_2026-12/run.sbatch`.
The batch activates the CORGI conda environment before Python, runs the full
package tests, calculates/freezes both combinations on both datasets, and then
runs the external scorer. Large arrays stay in ignored HPC artifacts.

## Results

Job **2344593** completed on 2026-12-05, exit 0, in **2m09s** excluding queue
wait. Full package suite: **137 passed, 1 skipped**. No GCN retraining. Both raw
ACAT baselines and all four historical two-/three-layer fusion checks reproduced
exactly, with maximum absolute difference zero. All new predictions on both
datasets froze before external gold access. Frozen manifests, result hashes,
fixed budgets and gained/lost TP/FP counts were independently verified.

### AUPR and top 1,000 labelled directed pairs

| Dataset | Combination | AUPR | TP | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: |
| E. coli | Raw ACAT | 0.107332 | 272 | 728 | 1794 |
| E. coli | + 100-run mean | 0.108193 | 272 | 728 | 1794 |
| E. coli | + 100-run frequency ranking | 0.110741 | 272 | 728 | 1794 |
| Simulated | Raw ACAT | 0.275334 | 667 | 333 | 3345 |
| Simulated | + 100-run mean | 0.274446 | 664 | 336 | 3348 |
| Simulated | + 100-run frequency ranking | 0.274591 | 665 | 335 | 3347 |

E. coli gains **0.000861 AUPR** with mean100 and **0.003409** with the frequency
ranking. Each combination has the same TP/FP totals as raw ACAT at top 1,000:
one true edge gained and one lost, plus 18 false edges gained and 18 lost.
The frequency version is the stronger of these two on E. coli by AUPR, but its
0.110741 remains below the earlier three-layer fusion result of 0.111683.
This historical comparison is diagnostic context, not gold-based model selection.

Simulated loses **0.000888 AUPR** with mean100 and **0.000743** with frequency.
At top 1,000, mean100 fusion gains 9 truths and loses 12 (net -3 TP, +3 FP);
frequency fusion gains 9 and loses 11 (net -2 TP, +2 FP). Neither beats raw ACAT.

### Other fixed labelled budgets

Cells are TP / FP. Candidate direction and explicit label masking are identical.

| Dataset | Combination | Top 100 | Top 500 | Top 2,000 |
| --- | --- | --- | --- | --- |
| E. coli | Raw ACAT | 63 / 37 | 211 / 289 | 331 / 1669 |
| E. coli | + 100-run mean | 69 / 31 | 212 / 288 | 331 / 1669 |
| E. coli | + 100-run frequency ranking | 69 / 31 | 214 / 286 | 331 / 1669 |
| Simulated | Raw ACAT | 80 / 20 | 378 / 122 | 1002 / 998 |
| Simulated | + 100-run mean | 80 / 20 | 374 / 126 | 994 / 1006 |
| Simulated | + 100-run frequency ranking | 81 / 19 | 372 / 128 | 996 / 1004 |

E. coli top-100 TP rises from 63 to 69 for both additions. At top 500, mean100
adds one truth and frequency adds three; at top 2,000 neither changes the total.
Simulated gains at most one truth at top 100 and loses truths at larger budgets.

### Interpretation

The 100-run frequency ranking contributes some useful early-ranking information
when added to raw ACAT on E. coli. It does not establish an overall advantage
across datasets, and it does not improve the top-1,000 TP/FP totals on E. coli.
The two combinations remain slightly worse than raw ACAT on simulated data.
No new weight, consensus threshold, seed or member was selected after seeing
these results; no default changed and no further fits were run. These repeatedly
examined benchmarks provide diagnostic evidence, not independent confirmation
or a statistical reliability claim.

## Files and reproduction

- `experiment.py`: verification of frozen 100-seed outputs, unchanged 28+1 ACAT,
  historical equivalence checks and both-dataset prediction freeze.
- `score.py`: separate post-freeze labelled scoring and raw-baseline verification.
- `run.sbatch`, `execution.json`: tests, environment activation and job resources.
- `protocol.json`, `records/`, `FROZEN_ALL.json`: exact members, source/input/output
  hashes and frozen references to mean100 and frequency ranking.
- `results.csv`: AUPR/AUROC and TP/FP/FN/precision/recall at all four budgets.
- `comparisons.csv`, `changes_vs_raw.csv`: metric deltas and gained/lost true and
  false edges relative to raw ACAT.
- `RESULTS_FROZEN.json`: table checksums tied to the prediction freeze.

From CORGI, activate `/usr/local/usrapps/maize/ntanduk/corgi_env` before running
`python experiments/seed_acat_fusion_2026-12/score.py` to reproduce scoring with
existing HPC arrays. The batch refuses an existing protocol instead of
replacing frozen predictions. Large arrays remain in ignored HPC artifacts.
Core package files and all earlier frozen sources/predictions remain unchanged.
