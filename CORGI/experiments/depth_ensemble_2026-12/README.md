# Frozen depth 0/1/2 ensembles

## Fixed protocol

The user authorized mean-rank and 2-of-3 voting ensembles on both datasets,
without retraining or gold-based tuning. Members are the frozen three-seed
mean predictions for depths 0, 1 and 2. All existing predictions remain unchanged.

Each depth selects the same number of directed TF-target pairs: the original
voting graph edge count (**626 E. coli; 756 simulated**). Selection uses all
eligible candidates, before labels are loaded. This budget is fixed by the
input graph, not optimized from evaluation. The three lists may yield a
different output count after majority voting.

- Average rank: mean percentile midrank across depths, larger is better.
- Strict majority: keep an edge iff at least two depths select it. Three votes
  rank above two, with mean percentile rank breaking ties.
- For full-ranking AUPR/AUROC and fixed labelled budgets, one-/zero-vote edges
  follow the majority edges in that order. This **full vote ranking is distinct
  from the strict selected network**; it does not pretend excluded edges passed
  the majority rule. Candidate index breaks any remaining selection ties.

Freeze both datasets' outputs and all rules before a separate external scorer
reads gold. Score directed, explicitly labelled pairs only. Report top
100/500/1000/2000 labelled pairs versus raw ACAT and depths 0/1/2/3. For the
strict subset, report actual candidate count, label coverage, TP/FP/FN, precision
and recall. Compare references at its exact all-candidate budget and separately
at its labelled count. A smaller selected network alone is not a precision win.

Record input/non-input and directed path counts, gains/losses versus references,
and all prediction/protocol/result hashes. Both benchmarks have been examined
before: this is a diagnostic comparison, not fresh held-out confirmation. No
package defaults or other experiments are changed.

## Results

Job **2339272** completed on 2026-12-05, exit 0, wall time **1m47s**.
No models were trained. Full package suite: **137 passed, 1 skipped**; focused
ensemble tests: **2 passed**. Both datasets' new rankings, voting membership
and protocol were frozen before external scoring. All reference metrics
reproduce (floating comparison tolerance 1e-14); table hashes, count totals,
exact member budgets and vote histograms were independently verified.

### Full rankings

TP/FP below use the top **1,000 labelled directed pairs**. AUPR is average
precision over all labelled eligible pairs. The vote ranking includes 1- and
0-vote candidates below the strict majority network. It is not a claim that
1,000 labelled edges passed the 2-of-3 rule.

| Dataset | Method | AUPR | TP | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: |
| E. coli | Raw ACAT | 0.107332 | 272 | 728 | 1794 |
| E. coli | Depth 0 | 0.051415 | 138 | 862 | 1928 |
| E. coli | Depth 1 | 0.056784 | 145 | 855 | 1921 |
| E. coli | Depth 2 | 0.063359 | 153 | 847 | 1913 |
| E. coli | Depth 3 (reference) | 0.070106 | 147 | 853 | 1919 |
| E. coli | Mean ranks 0/1/2 | 0.060045 | 149 | 851 | 1917 |
| E. coli | Vote ranking 0/1/2 | 0.060755 | 150 | 850 | 1916 |
| Simulated | Raw ACAT | 0.275334 | 667 | 333 | 3345 |
| Simulated | Depth 0 | 0.121613 | 556 | 444 | 3456 |
| Simulated | Depth 1 | 0.110654 | 557 | 443 | 3455 |
| Simulated | Depth 2 | 0.108842 | 545 | 455 | 3467 |
| Simulated | Depth 3 (reference) | 0.091061 | 463 | 537 | 3549 |
| Simulated | Mean ranks 0/1/2 | 0.122742 | 564 | 436 | 3448 |
| Simulated | Vote ranking 0/1/2 | 0.123010 | 566 | 434 | 3446 |

On E. coli, neither ensemble beats depth 2 in AUPR or TP at 1,000. Both remain
far below raw ACAT. The vote gains one TP over rank averaging at this budget.
On simulated, the ensembles modestly improve model-only AUPR and TP at 1,000:
mean ranks gives 564 TP, the vote 566, versus the highest individual-depth count
of 557. The vote remains 101 TP behind raw ACAT, and its AUPR is 0.123010 versus
0.275334. It also has only 52 TP at top 100, versus 64 for depth 0 and 80 for raw
ACAT; the modest model improvement is not uniform across budgets.

### Strict 2-of-3 selection

Equal budgets are applied to the three member lists, not assumed for the output.
The majority set can be larger or smaller than an individual list.

| Dataset | Each member's budget | Strict majority edges | Labelled | TP | FP | Unlabelled | Labelled precision | Labelled recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E. coli | 626 | 658 | 188 | 110 | 78 | 470 | 58.51% | 5.32% |
| Simulated | 756 | 792 | 792 | 502 | 290 | 0 | 63.38% | 12.51% |

The 470 unlabelled E. coli predictions are neither TP nor FP; the table does not
estimate precision for that entire 658-edge network. The strict majority contains
546 original voting-input edges and 112 proposals outside that graph on E. coli,
and 686 input edges plus 106 outside-input proposals on simulated. Outside-input
does not mean absent from every raw algorithm.

For a comparison with the **same measured denominator**, rank every method within
the labelled pairs and select exactly the strict subset's labelled count:

| Dataset | Labelled budget | Method | TP | FP |
| --- | ---: | --- | ---: | ---: |
| E. coli | 188 | Raw ACAT | 111 | 77 |
| E. coli | 188 | Depth 0 | 106 | 82 |
| E. coli | 188 | Depth 1 | 107 | 81 |
| E. coli | 188 | Depth 2 | 111 | 77 |
| E. coli | 188 | Depth 3 (reference) | 110 | 78 |
| E. coli | 188 | Mean ranks 0/1/2 | 113 | 75 |
| E. coli | 188 | Vote ranking 0/1/2 | 110 | 78 |
| Simulated | 792 | Raw ACAT | 558 | 234 |
| Simulated | 792 | Depth 0 | 532 | 260 |
| Simulated | 792 | Depth 1 | 485 | 307 |
| Simulated | 792 | Depth 2 | 463 | 329 |
| Simulated | 792 | Depth 3 (reference) | 367 | 425 |
| Simulated | 792 | Mean ranks 0/1/2 | 513 | 279 |
| Simulated | 792 | Vote ranking 0/1/2 | 502 | 290 |

At the strict subset's labelled budget, E. coli majority voting is essentially
tied with raw ACAT (110 versus 111 TP) and slightly below rank averaging (113).
On simulated, it is worse than raw ACAT (502 versus 558 TP), depth 0 (532), and
rank averaging (513). Thus the strict agreement requirement does not improve
precision over those references at matched labelled selection sizes.

`matched_budgets.csv` also provides the separate **same all-candidate budget**
comparison, selecting 658/792 candidates per method before examining labels.
Those selections have different label coverage: on E. coli raw ACAT's 658
candidates include 107 labelled pairs (68 TP/39 FP), versus the vote's 188
(110/78); on simulated raw ACAT's 792 candidates include 784 labelled pairs
(553/231), versus the vote's 792 (502/290). Do not treat differences in label
coverage as proof of differences in total true-edge yield. The labelled-budget
table above instead fixes the TP+FP denominator and is retrospective evaluation,
not the deployed selection rule or a tuning decision.

### Input retention and new proposals

At top 1,000 labelled pairs, both ensembles retain the same labelled input
edges: E. coli 91 TP/58 FP; simulated 533 TP/223 FP. Outside-input predictions:

| Dataset | Mean rank TP / FP | Vote ranking TP / FP |
| --- | --- | --- |
| E. coli | 58 / 793 | 59 / 792 |
| Simulated | 31 / 213 | 33 / 211 |

The simulated vote has 10 more outside-input truths than depth 0 (23), 3 more
than depth 1 (30), and 2 more than depth 2 (31). This is a small useful effect,
not evidence that most new proposals are correct. On E. coli, depth 2 already
has 62 outside-input truths, above either ensemble.

### Verdict

Combining frozen depths modestly improves the simulated model-only ranking at
some budgets. It does not close the gap to raw ACAT, and the strict 2-of-3 rule
does not outperform the strongest references at its actual selection budget.
These models share their inputs and objective, so consensus does not provide
independent confirmation of biological truth. No budget, member, threshold or
model default was changed after seeing these results; no further sweep was run.

## Files and reproduction

- `experiment.py`: verified frozen inputs, deterministic rank/vote calculation,
  fixed protocol and both-dataset prediction freeze. No model fitting.
- `score.py`: separate post-freeze gold access, full-ranking and strict-subset
  scoring, matched candidate/labelled budgets and reference consistency checks.
- `test_ensemble.py`: exact member budgets, majority size, tie handling,
  monotone rank invariance and strict vote-tier priority.
- `run.sbatch`, `execution.json`: environment activation, tests and job record.
- `protocol.json`, `records/`, `FROZEN_ALL.json`: settings, provenance, vote counts,
  membership overlaps and prediction hashes.
- `results.csv`: AUPR/AUROC and TP/FP/FN/precision/recall at 100/500/1000/2000.
- `strict_majority.csv`, `matched_budgets.csv`, `vote_tiers.csv`: actual selections,
  fair-budget reference comparisons, and label coverage at every vote tier.
- `path_counts.csv`, `changes_vs_references.csv`: input/path counts and TP/FP
  gained/lost against raw ACAT and each individual depth.
- `RESULTS_FROZEN.json`: table hashes linked to the prediction seal.

From CORGI, after activating `/usr/local/usrapps/maize/ntanduk/corgi_env`, run
`python experiments/depth_ensemble_2026-12/score.py` to re-verify and reproduce
scoring with the existing HPC artifacts. `run.sbatch` performs the complete
workflow but refuses to overwrite an existing protocol. Large arrays remain in
ignored `artifacts/` and referenced older experiment folders on HPC. No core
package files or prior frozen source files were modified.
