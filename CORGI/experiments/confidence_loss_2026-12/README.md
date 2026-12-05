# Confidence-aware negative loss: fixed three-layer controls

## Fixed design

The user authorized reducing negative penalties for pairs with strong raw ACAT
support, with graph, three-layer encoder, decoder and seeds matched on E. coli
and DREAM5 simulated. No gold in training or tuning.

Keep the existing 0.4/30% voting graphs, identity features, 300 epochs, directed
bilinear decoder, optimizer and seeds **0/1/2**. Only the negative loss changes.
The same candidates are sampled in the same order for every matched arm.

Let r be a pair's raw ACAT percentile midrank across all eligible directed
TF-target candidates: `(midrank - 1) / (N - 1)`. Fix, before scoring:

`w(r) = 1 - 0.9 * clip((r - 0.9) / 0.1, 0, 1)`

The bottom 90% retain full negative penalty; at percentile 95 the weight is
0.55; the highest percentile gets 0.1. This is input support, not a probability
of biological truth. Positive loss is unchanged. Negative loss is the mean of
weighted negative log-loss terms, without division by the sum of weights.
There is no hard-negative mining, new sampling distribution or rank cutoff sweep.

Three matched arms:

1. **Native:** exact original reconstruction loss; freshly reproduce each frozen
   seed and verify matching initial encoder/decoder and all 300 negative batches.
2. **Confidence:** edge-specific fixed weights above.
3. **Uniform reduction control:** each negative in a batch receives the batch's
   mean confidence weight. Total weight mass matches the confidence arm, but
   allocation no longer depends on which edge is being penalized. This separates
   selective weighting from merely reducing the overall negative penalty.

The loss override exists only inside an experiment-local context and is restored
after each fit. Core package and old experiment files remain untouched. Record
initializer, sampled-index and sampled-weight hashes. Same three-seed averaging;
each mean enters unchanged equal-weight ACAT as one member beside the 28 raw
algorithms. Freeze all modes/seeds on both datasets before external scoring.

Evaluate AUPR/AUROC, TP/FP/FN at top 100/500/1000/2000 labelled directed pairs,
seed variation, input-edge retention, outside-input proposals, and gains/losses
against both native and uniform controls. Unlabelled pairs are not scored as
negatives. No weight/threshold/model selection or default changes after scoring.
These are previously examined benchmarks, so this is diagnostic evidence.

## Execution

From CORGI, submit `sbatch experiments/confidence_loss_2026-12/run.sbatch`.
The batch activates the conda environment outside Python, runs package and
focused tests, reproduces native fits, trains the two fixed alternatives,
freezes both datasets, and then invokes the separate scorer. Large arrays
remain in ignored HPC artifacts.

## Results

Completed job **2344644** on 2026-12-05, exit 0, wall time **3m33s**. Package suite: **137 passed,
1 skipped**. Focused tests: **3 passed**, covering the percentile-weight rule,
unchanged positive gradients, weighted negative gradients, equal-mass control,
native reproduction and matched random streams. No package defaults changed.

All six fresh native seed outputs reproduced the frozen three-layer predictions
bit-for-bit. Each matched triplet shared exact initial encoder/decoder states,
all 300 negative-index batches, and the same per-pair confidence-weight batches.
All seeds and both datasets froze before external gold access. Result hashes,
paired audits, input/outside-input breakdowns and fixed-budget count totals were
independently checked.

### Model-only results

Three-seed mean predictions, seeds 0/1/2. TP/FP/FN use the top **1,000 explicitly
labelled directed pairs**. Unlabelled predictions are not counted as negatives.

| Dataset | Loss | AUPR | TP | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: |
| E. coli | Original loss | 0.070106 | 147 | 853 | 1919 |
| E. coli | Confidence-aware | 0.060140 | 150 | 850 | 1916 |
| E. coli | Uniform penalty reduction | 0.058148 | 149 | 851 | 1917 |
| Simulated | Original loss | 0.091061 | 463 | 537 | 3549 |
| Simulated | Confidence-aware | 0.083992 | 384 | 616 | 3628 |
| Simulated | Uniform penalty reduction | 0.090936 | 432 | 568 | 3580 |

### Final ACAT combination

The same 28 raw algorithms plus one three-seed GCN mean, equally weighted.
Raw ACAT has only the 28 original members.

| Dataset | Combination | AUPR | TP at 1,000 | FP at 1,000 |
| --- | --- | ---: | ---: | ---: |
| E. coli | Raw ACAT | 0.107332 | 272 | 728 |
| E. coli | Raw + Original loss | 0.111683 | 271 | 729 |
| E. coli | Raw + Confidence-aware | 0.109183 | 271 | 729 |
| E. coli | Raw + Uniform penalty reduction | 0.108556 | 272 | 728 |
| Simulated | Raw ACAT | 0.275334 | 667 | 333 |
| Simulated | Raw + Original loss | 0.273297 | 662 | 338 |
| Simulated | Raw + Confidence-aware | 0.273608 | 664 | 336 |
| Simulated | Raw + Uniform penalty reduction | 0.273977 | 665 | 335 |

### Input retention versus outside-input proposals

Within the model-only top 1,000 labelled pairs. Outside-input means absent from
the fixed voting graph, not necessarily absent from every raw algorithm.

| Dataset | Loss | Input TP / FP | Outside-input TP / FP |
| --- | --- | --- | --- |
| E. coli | Original loss | 91 / 58 | 56 / 795 |
| E. coli | Confidence-aware | 91 / 58 | 59 / 792 |
| E. coli | Uniform penalty reduction | 91 / 58 | 58 / 793 |
| Simulated | Original loss | 435 / 195 | 28 / 342 |
| Simulated | Confidence-aware | 352 / 179 | 32 / 437 |
| Simulated | Uniform penalty reduction | 409 / 191 | 23 / 377 |

### All fixed budgets and individual seeds

TP counts below; FP equals the labelled selection budget minus TP.

| Dataset | Prediction | AUPR | TP at 100 | TP at 500 | TP at 1,000 | TP at 2,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E. coli | raw_acat | 0.107332 | 63 | 211 | 272 | 331 |
| E. coli | gcn_native | 0.070106 | 75 | 146 | 147 | 157 |
| E. coli | combined_native | 0.111683 | 69 | 213 | 271 | 331 |
| E. coli | gcn_native_seed0 | 0.043993 | 43 | 118 | 147 | 160 |
| E. coli | gcn_confidence_seed0 | 0.058711 | 67 | 138 | 152 | 161 |
| E. coli | gcn_uniform_seed0 | 0.051225 | 58 | 136 | 152 | 158 |
| E. coli | gcn_native_seed1 | 0.043679 | 49 | 123 | 146 | 158 |
| E. coli | gcn_confidence_seed1 | 0.037910 | 45 | 95 | 149 | 163 |
| E. coli | gcn_uniform_seed1 | 0.038971 | 43 | 93 | 136 | 153 |
| E. coli | gcn_native_seed2 | 0.052836 | 59 | 136 | 148 | 156 |
| E. coli | gcn_confidence_seed2 | 0.048918 | 46 | 135 | 147 | 161 |
| E. coli | gcn_uniform_seed2 | 0.050340 | 54 | 129 | 147 | 153 |
| E. coli | gcn_confidence | 0.060140 | 65 | 148 | 150 | 162 |
| E. coli | combined_confidence | 0.109183 | 68 | 214 | 271 | 332 |
| E. coli | gcn_uniform | 0.058148 | 55 | 143 | 149 | 155 |
| E. coli | combined_uniform | 0.108556 | 66 | 212 | 272 | 332 |
| Simulated | raw_acat | 0.275334 | 80 | 378 | 667 | 1002 |
| Simulated | gcn_native | 0.091061 | 50 | 227 | 463 | 592 |
| Simulated | combined_native | 0.273297 | 80 | 374 | 662 | 989 |
| Simulated | gcn_native_seed0 | 0.073331 | 50 | 177 | 309 | 537 |
| Simulated | gcn_confidence_seed0 | 0.068639 | 51 | 175 | 283 | 514 |
| Simulated | gcn_uniform_seed0 | 0.070627 | 48 | 139 | 277 | 505 |
| Simulated | gcn_native_seed1 | 0.081389 | 40 | 220 | 392 | 570 |
| Simulated | gcn_confidence_seed1 | 0.079771 | 62 | 177 | 321 | 542 |
| Simulated | gcn_uniform_seed1 | 0.081907 | 58 | 194 | 348 | 553 |
| Simulated | gcn_native_seed2 | 0.081172 | 54 | 201 | 352 | 564 |
| Simulated | gcn_confidence_seed2 | 0.080094 | 49 | 200 | 333 | 546 |
| Simulated | gcn_uniform_seed2 | 0.081806 | 49 | 217 | 385 | 560 |
| Simulated | gcn_confidence | 0.083992 | 55 | 188 | 384 | 591 |
| Simulated | combined_confidence | 0.273608 | 79 | 382 | 664 | 989 |
| Simulated | gcn_uniform | 0.090936 | 58 | 220 | 432 | 590 |
| Simulated | combined_uniform | 0.273977 | 81 | 377 | 665 | 992 |

### Weighting and matching audit

Only the upper decile of raw support changes the edge-specific penalty. The
uniform arm uses each identical sampled batch's mean weight, so it has the same
weight mass but does not distinguish strong from weak edges within that batch.
This matches weight mass, not necessarily realized loss values, because scores
and their correlations with weights differ during training.

| Dataset | Negative-pool mean weight | Fraction of pool downweighted | Training/combination seconds |
| --- | ---: | ---: | ---: |
| E. coli | 0.955354 | 9.96% | 64.5 |
| Simulated | 0.956990 | 9.79% | 26.7 |

## Interpretation

**This fixed confidence-aware rule does not improve the overall reconstruction.**
Model-only AUPR declines on both datasets: E. coli 0.070106 -> 0.060140 and
simulated 0.091061 -> 0.083992. E. coli gains three TP at top 1,000 (147 -> 150),
but loses ten at top 100 (75 -> 65), so the small fixed-budget gain does not
translate into higher AUPR. Seed-wise AUPR improves only for seed 0 on E. coli;
the other two decline. Simulated AUPR declines in all three matched seeds.

The simulated model-only top-1,000 result deteriorates substantially: TP falls
463 -> 384 and FP rises 537 -> 616. It retains **83 fewer true input edges**
(435 -> 352), while adding only **four more true outside-input edges** (28 -> 32).
Outside-input false positives increase **342 -> 437**. The reduced penalty does
allow more outside-input selections, but most of the extra selections are false
among the labelled pairs. This does not demonstrate useful hidden-edge recovery.

**The equal-mass control matters.** On simulated, uniform reduction gives
0.090936 AUPR and 432 TP at 1,000, versus confidence weighting 0.083992 and 384.
Its input retention is also better (409 true input edges versus 352). Thus
selectively protecting ACAT-supported negatives is worse here than weakening
the same batches uniformly. On E. coli confidence weighting modestly exceeds
uniform reduction (AUPR 0.060140 versus 0.058148; TP150 versus149), but both
remain below the original loss in AUPR. There is no consistent selective-weighting
advantage across the two datasets.

After ACAT fusion, E. coli falls from 0.111683 with the native GCN to 0.109183
with confidence weighting; TP at 1,000 stays 271. Simulated rises slightly from
0.273297 to 0.273608 and gains two TP (662 -> 664), but uniform reduction is
better still (0.273977, 665 TP), and raw ACAT remains ahead (0.275334, 667 TP).
The small fusion gain on simulated therefore does not establish a specific
benefit from confidence allocation.

The result rejects this **one predeclared upper-decile, linear-to-0.1 rule** as
a demonstrated general fix. It does not prove all uncertainty-aware objectives
fail, nor justify sweeping the percentile cutoff or minimum weight using these
same gold scores. No follow-up tuning or default change was made.

All weights were fixed before fitting; biological labels did not select any
rule, seed, checkpoint or threshold. All three arms and all seeds are reported.
These repeatedly examined benchmarks provide diagnostic evidence, not fresh
held-out confirmation. The high-support weights come from algorithms, not known
regulation; even the training positives are noisy pseudo-labels. This is not a
standard positive-unlabelled estimator or a calibrated biological classifier.

## Files and reproduction

- `experiment.py`: experiment-local loss override, unchanged positive loss,
  matched native/confidence/uniform fits, paired hashes and prediction freeze.
- `test_confidence.py`: loss-gradient, weight-rule and matching checks.
- `score.py`: external post-freeze scoring only.
- `run.sbatch`, `execution.json`: conda activation, tests and execution metadata.
- `protocol.json`, `records/`, `FROZEN_ALL.json`: fixed rule, inputs, original
  control references, seed audits and frozen predictions/weight vectors.
- `results.csv`: all 32 output vectors, including 18 per-seed predictions,
  full-ranking metrics and all fixed-budget TP/FP/FN/precision/recall counts.
- `comparisons.csv`: confidence versus native, uniform versus native and
  confidence versus uniform, model-only and after ACAT separately.
- `input_vs_noninput.csv`, `changes.csv`: retention, proposed edges and gained/lost
  truths/false edges with matched selection sizes.
- `RESULTS_FROZEN.json`: output hashes tied to prediction freeze.

From CORGI, activate `/usr/local/usrapps/maize/ntanduk/corgi_env` before running
`python experiments/confidence_loss_2026-12/score.py` to reproduce evaluation
with existing HPC artifacts. Training refuses to overwrite the frozen protocol.
Large arrays remain under ignored `artifacts/`. No core package or earlier
experiment source/prediction files were changed.
