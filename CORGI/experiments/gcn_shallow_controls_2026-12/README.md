# Matched one-layer and no-message-passing controls

## Fixed design

The user authorized two new controls on E. coli and DREAM5 simulated, compared
with the frozen two-/three-layer results. No gold in training or tuning.
All four depths use the same 0.4/30% voting graphs, 28 algorithm members,
ordered positive edges, eligible TF-target pseudo-negative pools, identity
features, embedding dimension 16, bilinear decoder, 300 epochs, optimizer,
dropout .01, weight decay 1e-8 and seeds 0/1/2 averaged. Fusion remains equal-
weight ACAT over 28 raw methods plus one averaged model member.

Depth here counts graph-neighbour aggregation steps, not learned affine maps:

| Control | First block | Middle block | Final block |
| --- | --- | --- | --- |
| Frozen 3 | GCNConv | GCNConv | GCNConv |
| Frozen 2 | GCNConv | bypass | GCNConv |
| New 1 | GCNConv | bypass | node-wise linear |
| New 0 | node-wise linear | bypass | node-wise linear |

A removed first/final aggregation is replaced by that convolution's own learned
channel transform and bias, without graph adjacency or degree scaling. This
retains the 32 -> 16 widths and active parameter count of the two-layer control.
BatchNorm/ReLU/dropout/hidden residual are unchanged. The middle block is
allocated but inactive as in the earlier two-layer experiment, preserving RNG
consumption and shared initialization. All new initial encoder/decoder hashes
and all 300 sampled negative batches must match each frozen two-layer seed's
audit exactly. The two-/three-layer arms are reused, not retrained.

The zero control is a node-wise identity-feature encoder, not a free-vector
model with a different parameter count. Its forward pass does not use graph
edges or degrees; edges still supervise reconstruction loss, and batch
normalization still shares global batch statistics. It tests the contribution
of graph-neighbour message passing specifically.

## Evaluation

Freeze both new controls, all seeds and both datasets before external scoring.
Verify frozen references and original directed candidate masks. Score only
explicitly labelled pairs, keeping unlabelled pairs out of TP/FP counts.
Primary: TP/FP/FN at top 1,000 labelled pairs for model-only and raw+model,
compared with both existing depths. Also report AUPR/AUROC, budgets 100/500/2,000,
per-seed scores, input/non-input TP/FP, shortest-path classes and edge gains/losses.
The normalized output threshold 0.5 is reported with its selection budget and
is not a calibrated biological probability.

No threshold, seed or depth is selected from these biological results. Both
datasets have already been examined; this is a fixed diagnostic experiment,
not pristine held-out validation. No package defaults change. Core source and
all previous predictions remain untouched. Encoder replacement exists only
inside each experiment-local fit and is restored afterwards.

## Execution

The Slurm job runs the full package suite, focused aggregation/pairing tests,
new training and freezing on both datasets, then a separate external scorer.
Large prediction files stay on HPC under ignored artifacts/. Protocol, hashes,
pairing audits, small tables and this report are committed.

## Results

Completed job **2339160**, exit 0, on 2026-12-05. Wall time including tests,
training, verification and scoring was 2m39s. Package tests: **137 passed,
1 skipped**. Focused aggregation/pairing tests: **2 passed**. All 12 new fits
matched their frozen two-layer initialization, decoder, active parameter count
and all 300 negative-sampling batches. All reused two-/three-layer metrics
reproduce exactly. Prediction/result hashes and every path-category count sum
were independently checked after retrieval.

### Model-only comparison

Three-seed mean predictions. TP, FP and FN use the top **1,000 labelled ordered
pairs**, not the top 1,000 across all candidate pairs. E. coli has 2,066 labelled
positives and simulated has 4,012. AUPR is average precision over all labelled
pairs; its ordering can differ from TP at a single budget.

| Dataset | Message-passing steps | AUPR | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| E. coli | 3 | 0.070106 | 147 | 853 | 1919 |
| E. coli | 2 | 0.063359 | 153 | 847 | 1913 |
| E. coli | 1 | 0.056784 | 145 | 855 | 1921 |
| E. coli | 0 | 0.051415 | 138 | 862 | 1928 |
| Simulated | 3 | 0.091061 | 463 | 537 | 3549 |
| Simulated | 2 | 0.108842 | 545 | 455 | 3467 |
| Simulated | 1 | 0.110654 | 557 | 443 | 3455 |
| Simulated | 0 | 0.121613 | 556 | 444 | 3456 |

### Final raw + model combination

| Dataset | Added model | AUPR | TP at 1,000 | FP at 1,000 |
| --- | --- | ---: | ---: | ---: |
| E. coli | None (raw ACAT) | 0.107332 | 272 | 728 |
| E. coli | 3 steps | 0.111683 | 271 | 729 |
| E. coli | 2 steps | 0.109596 | 272 | 728 |
| E. coli | 1 steps | 0.106730 | 271 | 729 |
| E. coli | 0 steps | 0.106933 | 272 | 728 |
| Simulated | None (raw ACAT) | 0.275334 | 667 | 333 |
| Simulated | 3 steps | 0.273297 | 662 | 338 |
| Simulated | 2 steps | 0.273726 | 663 | 337 |
| Simulated | 1 steps | 0.274684 | 665 | 335 |
| Simulated | 0 steps | 0.275554 | 665 | 335 |

### Retention versus new proposals

Counts below are within the model-only top 1,000 labelled pairs. An edge outside
the voting input is a new proposal relative to that graph; it need not be absent
from every individual algorithm. These counts do not estimate precision among
unlabelled pairs.

| Dataset | Steps | Input TP / FP | Outside-input TP / FP |
| --- | ---: | --- | --- |
| E. coli | 3 | 91 / 58 | 56 / 795 |
| E. coli | 2 | 91 / 58 | 62 / 789 |
| E. coli | 1 | 91 / 58 | 54 / 797 |
| E. coli | 0 | 91 / 58 | 47 / 804 |
| Simulated | 3 | 435 / 195 | 28 / 342 |
| Simulated | 2 | 514 / 216 | 31 / 239 |
| Simulated | 1 | 527 / 220 | 30 / 223 |
| Simulated | 0 | 533 / 223 | 23 / 221 |

On simulated data, one layer gains 94 TP over three layers: **92 are additional
retained input truths**, while outside-input truths increase by only 2. Against
two layers it gains 12 TP, consisting of +13 input truths and -1 outside-input
truth. Zero message passing gains 93 TP over three layers, with +98 input truths
and **5 fewer** outside-input truths. Thus the large improvement primarily fixes
input-edge retention, rather than discovering hidden regulatory edges.

On E. coli, every depth retains the same 91 labelled input truths and 58 input
false edges. Outside-input truths number 56, 62, 54 and 47 for depths 3, 2, 1
and 0. Removing aggregation entirely therefore loses useful ranking information
at this budget. However, most outside-input selections remain false for every
model.

### Path-length diagnosis

Outside-input FP at top 1,000, using shortest directed paths in the unchanged
voting graph:

| Dataset | Steps | 2-hop FP | 3-hop FP | No-path FP |
| --- | ---: | ---: | ---: | ---: |
| E. coli | 3 | 32 | 12 | 751 |
| E. coli | 2 | 32 | 12 | 745 |
| E. coli | 1 | 32 | 12 | 753 |
| E. coli | 0 | 32 | 8 | 764 |
| Simulated | 3 | 256 | 24 | 62 |
| Simulated | 2 | 230 | 7 | 2 |
| Simulated | 1 | 206 | 11 | 6 |
| Simulated | 0 | 173 | 1 | 47 |

There are no selected outside-input 4+-hop pairs at this budget. Simulated
short-path false positives persist even without neighbour aggregation: the
zero-layer reconstruction still selects 173 two-hop false edges. This shows
that such errors do not require explicit multi-hop message passing. The graph
still supplies training targets to every control, including zero layers.
Path categories describe input topology, not a causal explanation of the
model's score or a measurement of how many neural layers produced an edge.

### Interpretation and limits

- **No universal depth fix.** One/zero layers reduce model-only FP on simulated,
  but increase FP and reduce AUPR on E. coli relative to the frozen two-layer
  control. Three layers have the best model-only ensemble AUPR on E. coli;
  two layers have the most TP at 1,000 there.
- **Fusion barely changes.** On simulated, zero-layer fusion reaches 0.275554
  versus raw ACAT 0.275334 (+0.000220), while retaining two fewer truths at 1,000
  (665 versus 667). This tiny difference is not evidence of a reliable win.
  One-layer fusion remains below raw ACAT. On E. coli, both new fusions fall
  slightly below raw ACAT in AUPR; the frozen three-layer fusion remains higher.
- **Ensembling matters.** Simulated zero-layer mean prediction has higher AUPR
  than the one-/two-layer means, but zero-layer AUPR is lower than both in each
  matched individual seed. Do not interpret its ensemble ranking as a stable
  per-run architectural advantage. E. coli also shows different rankings for
  seed scores versus averaged predictions. All seeds were fixed and retained.
- **The shared reconstruction setup still limits the goal.** In this experiment,
  depth changes mainly affect preservation and ranking of the training graph;
  they do not produce a substantial improvement in true outside-input edges.
  The controls do not isolate loss, decoder, identity features or capacity from
  one another, and cannot establish which one should change next.
- No new training, cutoff search, post-result model selection or package default
  change followed these results. These are repeatedly examined benchmarks, so
  this is diagnostic evidence rather than a fresh confirmatory benchmark win.

## Files and reproducibility

- `experiment.py`: local encoder controls, paired-fit audits and prediction freeze.
- `score.py`: external, post-freeze labelled scoring only.
- `test_shallow.py`: aggregation counts, graph invariance of zero-layer forward,
  active gradients and matched initialization/negative streams.
- `run.sbatch`, `execution.json`: activation, resources and execution record.
- `protocol.json`, `records/`, `FROZEN_ALL.json`: inputs, config, pairing and hashes.
- `results.csv`: all 42 prediction vectors, all budgets, FN, precision/recall,
  AUROC/AUPR and the separately budgeted normalized-score >=0.5 operating point.
- `depth_matrix.csv`, `comparisons.csv`: ensemble depth comparisons and deltas.
- `input_vs_noninput.csv`, `path_counts.csv`: retention and directed-path counts.
- `changes_vs_frozen.csv`: gained/lost TP and FP against each frozen reference,
  separately by input membership and path category.
- `RESULTS_FROZEN.json`: result-table checksums linked to the prediction seal.

Run the batch from CORGI with `sbatch experiments/gcn_shallow_controls_2026-12/run.sbatch`
only for a fresh, deliberately prepared experiment directory: training refuses
an existing protocol rather than overwriting frozen artifacts. With existing
HPC artifacts, `python experiments/gcn_shallow_controls_2026-12/score.py`
re-verifies all seals and reproduces the external evaluation. Activate the
configured CORGI conda environment before invoking Python. Large prediction
arrays remain under ignored HPC `artifacts/` and the referenced earlier
experiment folders; the small report alone cannot recreate their provenance.
