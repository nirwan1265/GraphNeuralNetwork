# Two-layer GCN: consensus across 100 random seeds

## Fixed protocol

User requested 50%, 60%, 70%, 80% and 90% common edges across 100 independently
seeded two-layer GCN fits. Run both DREAM5 E. coli and simulated, with original
0.4/30% algorithm-voting input graphs, all raw outputs frozen, and no change to
the reconstruction objective. This experiment is separate from the proposed
confidence-aware negative-loss design, which is not implemented here.

- Same existing two-layer encoder (bypass conv2, retain BN/dropout/residual),
  identity features, directed bilinear decoder, 300 epochs and all other settings.
- Exactly seeds **2026–2125** on each dataset; no seed selection. This changes
  initialization, dropout and sampled negatives, not the input graph or raw methods.
- First reproduce the frozen seed-2 control and its initializer/negative hashes.
- Every run selects its top **626 E. coli / 756 simulated** directed TF-target
  pairs over all candidates. These budgets equal input graph edge counts and
  are fixed without gold. Resolve score ties by candidate index.
- Count selection frequency; select an edge at thresholds >=50/60/70/80/90 of
  100 runs. These are nested subsets of one frequency ranking, not five distinct
  full-ranking models. The strict subsets can have different output edge counts.
- Compare with arithmetic mean100 scores, raw ACAT and frozen three-seed mean
  of the two-layer control. The full frequency ranking breaks count ties by
  mean100 score; plain frequency with tied scores is also reported.
- Freeze every seed on both datasets and all outputs before separate gold access.
  Score explicitly labelled directed pairs only. Report AUPR/AUROC and fixed
  labelled budgets 100/500/1000/2000; report each strict subset's coverage,
  TP/FP/FN, precision/recall, and input/outside-input counts. Compare references
  at the same all-candidate budget and separately the same labelled budget.
- Report every threshold; no best-threshold tuning or defaults change. These
  datasets have been examined before, so this is diagnostic evidence.

The earlier `gcn_repeats_2026-12` experiment used per-algorithm three-layer
models and two DREAM4 networks; it found little benefit from 100 runs. This
experiment evaluates a different fixed input/architecture on DREAM5. Stability
across seeds is not evidence that an edge is biologically true.

## Execution

Activate the CORGI conda environment outside Python, then from CORGI run
`python experiments/seed_consensus_2026-12/submit.py`. Tests and preflight run
first; eight 25-fit shards run with at most four concurrent one-CPU tasks;
aggregation/scoring depends on successful completion of all shards. Large
arrays remain under ignored `artifacts/`. Existing predictions are not overwritten.

## Results

Completed the fixed 100-seed experiment on both datasets. The full package
suite passed **137 tests, with 1 skipped**, and both new consensus tests passed.
The preflight reproduced the historical two-layer seed-2 output **bit-for-bit**
on both datasets, including initial states and negative-sampling sequences.
All 200 new fits, the two means, selection frequencies and all ten requested
strict subsets were frozen before the external scorer accessed biological labels.

Every dataset has 100 distinct initial encoder states, decoder states and
negative-sampling streams. All seeds are retained. Result/manifest hashes,
exact per-run budgets, nested threshold counts and TP/FP/FN totals were checked.

### Full ranked predictions

TP and FP are measured at top **1,000 explicitly labelled directed pairs**.
The full frequency ranking includes low-frequency edges after the strict
subsets; it is not the same as selecting only edges above any one threshold.

| Dataset | Method | AUPR | TP | FP | Outside-input TP / FP |
| --- | --- | ---: | ---: | ---: | --- |
| E. coli | Raw ACAT | 0.107332 | 272 | 728 | 181 / 670 |
| E. coli | Frozen 3-seed depth-2 mean | 0.063359 | 153 | 847 | 62 / 789 |
| E. coli | 100-seed score mean | 0.061576 | 150 | 850 | 59 / 792 |
| E. coli | Frequency, mean-score tie-break | 0.062748 | 147 | 853 | 56 / 798 |
| E. coli | Plain frequency (ties retained) | 0.059963 | 144 | 856 | 56 / 802 |
| Simulated | Raw ACAT | 0.275334 | 667 | 333 | 160 / 154 |
| Simulated | Frozen 3-seed depth-2 mean | 0.108842 | 545 | 455 | 31 / 239 |
| Simulated | 100-seed score mean | 0.111651 | 566 | 434 | 33 / 212 |
| Simulated | Frequency, mean-score tie-break | 0.106656 | 554 | 446 | 33 / 241 |
| Simulated | Plain frequency (ties retained) | 0.099341 | 554 | 446 | 33 / 241 |

AUPR is average precision, with equal scores treated as ties. Plain frequency
has many ties, while the frequency ranking uses mean100 scores to break them.
Budgeted counts for any remaining ties use the deterministic candidate index.
The frozen three-seed mean uses seeds 0/1/2, while the new mean uses 2026–2125;
that comparison changes both seed count and seed set, not seed count alone.

### Every requested strict threshold

The member budgets are 626 edges per E. coli run and 756 per simulated run.
Output budgets vary with agreement threshold. Precision applies only to labelled
selected pairs. Unlabelled pairs are not classified as negatives.

| Dataset | Agreement | All selected | Labelled | TP | FP | Unlabelled | Precision | Recall | Outside-input TP / FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E. coli | 50% | 293 | 117 | 77 | 40 | 176 | 65.81% | 3.73% | 49 / 26 |
| E. coli | 60% | 203 | 98 | 65 | 33 | 105 | 66.33% | 3.15% | 45 / 25 |
| E. coli | 70% | 148 | 66 | 43 | 23 | 82 | 65.15% | 2.08% | 29 / 17 |
| E. coli | 80% | 49 | 31 | 27 | 4 | 18 | 87.10% | 1.31% | 14 / 2 |
| E. coli | 90% | 2 | 2 | 2 | 0 | 0 | 100.00% | 0.10% | 0 / 0 |
| Simulated | 50% | 738 | 738 | 446 | 292 | 0 | 60.43% | 11.12% | 25 / 121 |
| Simulated | 60% | 620 | 620 | 383 | 237 | 0 | 61.77% | 9.55% | 20 / 85 |
| Simulated | 70% | 445 | 445 | 274 | 171 | 0 | 61.57% | 6.83% | 12 / 48 |
| Simulated | 80% | 185 | 185 | 97 | 88 | 0 | 52.43% | 2.42% | 4 / 8 |
| Simulated | 90% | 100 | 100 | 53 | 47 | 0 | 53.00% | 1.32% | 1 / 0 |

### Same labelled budget: does consensus actually remove more false positives?

For each subset, rank the comparison methods within the labelled pairs and
select the exact same number of labelled pairs. This fixes TP+FP. It is an
external evaluation comparison, not a label-derived deployed threshold.

| Dataset | Agreement | Labelled budget | Consensus TP / FP | Mean100 TP / FP | Raw ACAT TP / FP | Frozen 3-seed TP / FP |
| --- | ---: | ---: | --- | --- | --- | --- |
| E. coli | 50% | 117 | 77 / 40 | 69 / 48 | 75 / 42 | 75 / 42 |
| E. coli | 60% | 98 | 65 / 33 | 59 / 39 | 62 / 36 | 64 / 34 |
| E. coli | 70% | 66 | 43 / 23 | 42 / 24 | 47 / 19 | 44 / 22 |
| E. coli | 80% | 31 | 27 / 4 | 25 / 6 | 24 / 7 | 22 / 9 |
| E. coli | 90% | 2 | 2 / 0 | 2 / 0 | 2 / 0 | 1 / 1 |
| Simulated | 50% | 738 | 446 / 292 | 476 / 262 | 528 / 210 | 432 / 306 |
| Simulated | 60% | 620 | 383 / 237 | 400 / 220 | 456 / 164 | 368 / 252 |
| Simulated | 70% | 445 | 274 / 171 | 283 / 162 | 339 / 106 | 249 / 196 |
| Simulated | 80% | 185 | 97 / 88 | 92 / 93 | 145 / 40 | 98 / 87 |
| Simulated | 90% | 100 | 53 / 47 | 52 / 48 | 80 / 20 | 58 / 42 |

The separate `same_all_candidate_budget` rows in `matched_budgets.csv` select
identical numbers of candidates before looking up labels. Label coverage may
then differ between methods, so their labelled precision and true-edge counts
must not be generalized to the whole selected network without further evidence.
Neither comparison fills up a strict subset with below-threshold edges.

### Seed variation

Individual-run AUPRs below describe the 100 fixed seeds; no seed was selected
from biological scores. Standard deviations are descriptive across random
training runs, not confidence intervals for biological validity.

| Dataset | Mean seed AUPR | Standard deviation | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: |
| E. coli | 0.048753 | 0.006131 | 0.031693 | 0.061698 |
| Simulated | 0.102023 | 0.007929 | 0.077145 | 0.117166 |

## Interpretation

**There is a small E. coli high-precision signal, but no consistent improvement
across datasets or the full ranking.** At 80% agreement, E. coli selects 49
candidate edges, of which 31 have explicit labels: 27 TP / 4 FP (87.10%). The
other 18 are unlabelled. At the same 31-label budget, mean100 finds 25 TP / 6 FP
and raw ACAT finds 24 TP / 7 FP. This is only +2/+3 truths and 1.31% recall;
it is a small descriptive subset result, not established precision for all
49 candidates or evidence of a general winner. Fourteen of its true labelled
edges are outside the voting input, together with two outside-input false edges.

On E. coli, 50% and 60% also gain 2 and 3 TP over raw ACAT at their respective
labelled budgets; 70% loses 4 TP, and 90% selects only two labelled edges and
ties raw ACAT. Thus the five thresholds do not support a smooth rule that
higher seed agreement means better biological ranking. None is promoted to a
default after inspecting these outcomes.

On simulated, **every requested threshold loses to raw ACAT at matched labelled
budgets**. At 80%, consensus gives 97 TP / 88 FP versus raw ACAT 145 / 40. At
90%, it gives 53 / 47 versus raw ACAT 80 / 20. Precision decreases from 61.57%
at 70% to 52.43% at 80%; repeated agreement can preserve incorrect predictions.
Compared with mean100, consensus loses TP at 50/60/70%, gains five at 80% and
one at 90%, while all remain below raw ACAT.

For the full network ranking, E. coli frequency-with-tie-break AUPR is 0.062748
versus raw ACAT 0.107332; simulated is 0.106656 versus raw ACAT 0.275334. The
mean100 gives 0.061576 and 0.111651 respectively. Neither seed consensus nor
averaging closes the gap to raw ACAT. At top 1,000 labelled pairs, the simulated
mean100 has 566 TP versus 545 for the frozen three-seed two-layer reference,
but raw ACAT has 667. E. coli mean100 has 150 versus 153 for that reference and
272 for raw ACAT. The seed sets differ, so those changes cannot be attributed
solely to increasing the number of runs.

The individual fits consumed approximately **520.1 seconds on E. coli and
225.2 seconds on simulated** (12.42 minutes summed across single-CPU fits,
parallelized four at a time). Scheduler waits dominated elapsed wall time.
Preparation job 2344066, eight-array job 2344067 and final freeze/scoring job
2344068 all completed successfully; final aggregation/scoring took 1m59s.

All five thresholds were fixed before fitting, and all are reported. There was
no gold-based training, tuning, threshold selection or defaults change. These
are repeatedly examined benchmarks, so this is diagnostic evidence. Agreement
across seeds measures sensitivity to training randomness; it cannot independently
validate regulatory biology or eliminate errors common to the shared input and
reconstruction objective. The proposed confidence-aware loss was not used.

## Files and reproduction

- `experiment.py`: fixed protocol, two-layer preflight, all fits, aggregation and
  prediction hashes. Existing core and older experiment source remain unchanged.
- `submit.py`, `stage.sbatch`, `execution.json`: gated Slurm job chain and resources.
- `test_consensus.py`: exact budgets/ties, inclusive threshold boundaries,
  frequency-tier priority and nested subsets.
- `protocol.json`, `PREFLIGHT.json`, `fits/`, `shards/`, `records/`, `FROZEN_ALL.json`:
  inputs, random-state audits, timing, seed outputs and all frozen selections.
- `score.py`: separate post-freeze labelled evaluation only.
- `results.csv`: full-ranking metrics and input/non-input counts at all budgets.
- `strict_subsets.csv`: all five actual threshold networks on both datasets.
- `matched_budgets.csv`: same candidate-count and labelled-count comparisons.
- `per_seed.csv`: all 200 individual fits, without seed selection.
- `changes_vs_references.csv`: gained/lost truths and false edges versus raw ACAT
  and frozen three-seed control at each fixed labelled budget.
- `RESULTS_FROZEN.json`: result checksums linked to prediction freeze.

From CORGI, activate `/usr/local/usrapps/maize/ntanduk/corgi_env` before running
`python experiments/seed_consensus_2026-12/score.py` to reproduce scoring with
existing HPC arrays. Large arrays remain on HPC under ignored `artifacts/`.
Submission and training refuse existing manifests/predictions instead of
silently overwriting the frozen run.
