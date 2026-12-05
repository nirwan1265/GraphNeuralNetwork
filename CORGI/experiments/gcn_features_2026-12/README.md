# WP2: expression features and weighted propagation (December 2026)

Question: does information from expression and retained algorithm scores improve
GCN reconstruction, when configuration selection sees no regulatory labels?

## Protocol fixed before new biological scoring

- Datasets: DREAM4 multifactorial 100-gene networks 1–5, DREAM4 time-series
  10-gene networks 1–5, DREAM5 networks 1, 3 and 4. DREAM4 ts100 is excluded:
  it was the original hyperparameter tuning set. These remaining datasets were
  designated held-out in the plan but several were inspected previously; these
  results are development evidence, not an untouched confirmatory test.
- Freeze copies of raw lists, cached per-algorithm GCN outputs, expression and
  TF lists. Use the raw/cached-GCN intersection for every comparison. Record
  file hashes and members before training. No gold files enter this snapshot.
- Exact 48-way grid: features {identity, expression, expression+identity},
  weights {off,on}, density {.02,.05,.10,.20}, normalization {symmetric,
  random-walk}. Other settings: 300 epochs, hidden=16, embedding=16, dropout=.01.
  For >1000 genes use degree {.4,1,2,4}, preserving the four density multipliers
  around the existing degree=2 reference. This is the plan's large-network
  degree mode, not literal percentages of millions of pairs.
- WP1 selection uses three masks of one fixed reference algorithm and one
  leave-one-algorithm-out panel per algorithm. Targets stay at top .10 (degree
  2 on large networks); positives must be absent from all candidate contexts.
  Validation panels are fixed across all 48 configurations. Five sampled
  negatives per positive; validation pairs are excluded from training.
- At ten genes, top_x=.02 keeps one edge. If a within-algorithm mask
  removes that sole edge, record a constant-score diagnostic (AP=1/6 for
  its 5:1 panel) with `constant_fallback=true`; do not train an undefined
  empty-positive loss. This case was detected in an input-only check before
  any WP2 model scores or biological scores. All three diagnostic masks remain.
  Cross-recovery training graphs are nonempty and selection is unchanged.
- Select maximum mean cross AP, with the preregistered .005 simplicity tie
  rule. Also report held-out algorithm-edge AP. These are surrogate scores.
- Identity and identity+expression inputs in the experiment are stored as
  sparse matrices, preserving the same model while avoiding dense one-hot
  multiplication on DREAM5. Dense/sparse numerical equivalence is tested.
- Fit each algorithm with the chosen configuration, averaging seeds 0,1,2.
  Also fit a matched identity/unweighted GAE control with the same seeds,
  positive-target and negative-sampling protocol. Both use the WP1 fit helper.
  The cached current GCN is a separate historical reference (including its
  original seed ensemble and input-direction handling): HPC independent
  reconstructions use single-relation R-GCNs, which differ from this GAE.
  Thus selected-vs-cached differences cannot all be attributed to features.
- Report each raw algorithm, cached current GCN, matched GAE control, selected
  GAE; ACAT over each set; and raw+reconstruction ACAT for the three GCN sets.
  Every combination has exactly the same algorithm members.
- Freeze and hash ALL planned predictions before a separate scoring invocation
  opens biological labels. Preserve DREAM5 TF→target direction and score only
  explicitly labelled off-diagonal pairs. DREAM4 uses unordered pairs as in
  the existing benchmark scorer. Report AUPR, AUROC, TP/FP/FN at fixed budgets.
- Report paired dataset changes and five-network family means. No second grid
  after seeing biological scores. No default change or WP3 run at this stop.

`experiment.py` performs snapshot/preparation, array tuning, final fitting and
prediction freezing, without reading gold. `score.py` is the separate scorer.
Large snapshots, prepared data and predictions stay on the HPC under `artifacts/`
and are excluded from Git. Small manifests, selections and CSVs are committed.

Resource policy: one CPU thread per task, at most eight concurrent tasks per
array; 4 GB for DREAM4 and 32 GB for DREAM5. Check a large-network preparation
and task before launching the full large-network arrays. Failed or incomplete
grids cannot select a winner; report failures explicitly rather than cherry-pick
completed configurations. Slurm waiting is separate from execution runtime.

## Results (all 13 datasets completed)

All 624 grid reports were collected, all 862 final algorithm/mode fits averaged
seeds 0, 1 and 2, and all 13 prediction manifests were frozen and sealed before
biological scoring. Evaluation job 2325406 exited zero in 2m36s. The scorer
verified the complete seal, selected configurations and prediction hashes before
opening the first gold standard. No biological labels were used for training,
configuration selection or a follow-up sweep.

AUPR (average precision); DREAM4 rows are means over five networks:

| Dataset/family | Raw ACAT | Raw + cached current GCN | Raw + matched GAE control | Raw + selected GAE |
|---|---:|---:|---:|---:|
| dream4_mf100 | 0.3124 | 0.2863 | 0.2841 | 0.2893 |
| dream4_ts10 | 0.6201 | 0.6216 | 0.6110 | 0.5967 |
| dream5_net1_insilico | 0.2751 | 0.2635 | 0.2442 | 0.2485 |
| dream5_net3_ecoli | 0.1073 | 0.0961 | 0.0914 | 0.0836 |
| dream5_net4_yeast | 0.0253 | 0.0242 | 0.0241 | 0.0233 |

The selected combination beats raw ACAT on **2/13** datasets (mf100_2 and
 ts10_1), and the matched control combination on **6/13**. Both DREAM4 family
means decrease; all three DREAM5 networks decrease. The WP5 numerical primary
criterion is therefore **not met by this WP2 variant**. This is an interim check:
WP3/WP4 were not run, and defaults remain unchanged at the requested WP2 stop.
These previously examined benchmarks provide development evidence, not a new
confirmatory test or a statistical significance claim.

Across the **431 matched algorithm/dataset cases**, the selected reconstruction
beats its raw algorithm in **57/431** and the matched reconstruction control in
**190/431**. The combined raw evidence remains stronger. Per-algorithm rows,
AUROC and TP/FP/FN are in `results.csv`; paired differences are in
`paired_algorithms.csv` and `paired_combined.csv`. All comparisons keep identical
algorithm members within each dataset (member count varies across datasets).

For E. coli, among the top 1,000 explicitly labelled TF→target pairs:

| Ranking | TP | FP | FN |
|---|---:|---:|---:|
| Raw ACAT | 272 | 728 | 1,794 |
| Raw + cached current GCN | 271 | 729 | 1,795 |
| Raw + matched GAE control | 250 | 750 | 1,816 |
| Raw + selected GAE | 239 | 761 | 1,827 |
| Selected GAE only, ACAT | 164 | 836 | 1,902 |

These counts describe the labelled evaluation subset, not precision over all
unlabelled predicted pairs. E. coli uses 28 matched algorithms in this experiment;
older 18-algorithm experiments are not a controlled comparison with these rows.

### What this supports

Adding expression features and usable edge weights, with the planned selection
rule, did **not** fix the loss from rebuilding algorithm networks. This does not
prove expression or weights are individually harmful: density, normalization and
features were selected together. Nor does it establish that every GCN design
fails. The historical current-GCN reference differs in architecture from the
matched GAE control; causal feature comparisons must not use that reference alone.

The selected settings use expression in 11/13 datasets and weights in 8/13.
E. coli selected expression PCs, weighted symmetric propagation and degree 4.
Its algorithm-recovery cross AP is 0.4941 and within-algorithm AP is 0.9417, while
its biological reconstruction-only AUPR is 0.0473 and raw+reconstruction AUPR is
0.0836 (raw ACAT: 0.1073). Those proxy APs use different targets and sampled
negatives and cannot be compared numerically with biological AUPR. They show
that successful algorithm-edge recovery is not sufficient evidence of improved
regulatory-edge recovery in this experiment. Do not choose another configuration
using the biological table.

`selected_configs.csv` records all 13 chosen configurations and proxy scores.
The grid took 14.20 aggregate task-hours and final fits took 2.07 aggregate
task-hours, with one CPU thread per task. These are sums of measured task wall
times, not end-to-end elapsed time or billed CPU-hours; scheduler waiting,
preparation, freezing and scoring are excluded. `selected_proxy_scores.csv` is
the earlier DREAM4-only checkpoint; use `selected_configs.csv` for all datasets.

Validation before the WP2 commit: **136 passed, 1 skipped**. New options remain
opt-in. Reproduce summary tables with `python experiments/gcn_features_2026-12/summarize.py`
after scoring. This only summarizes frozen results; it neither trains nor selects.



## Stage commands

Run from `CORGI/`, after activating the configured environment. Preparation
freezes a dataset once; it refuses to overwrite an existing snapshot.

```bash
python experiments/gcn_features_2026-12/experiment.py prepare dream4_mf100_1
# Array task i=0..47, normally through run.sbatch:
python experiments/gcn_features_2026-12/experiment.py grid dream4_mf100_1 --index 0
python experiments/gcn_features_2026-12/experiment.py select dream4_mf100_1
# Fit task i=0..(2*member_count-1): control members, then selected members.
python experiments/gcn_features_2026-12/experiment.py fit dream4_mf100_1 --index 0
python experiments/gcn_features_2026-12/experiment.py freeze dream4_mf100_1
# Only after all 13 dataset freeze stages:
python experiments/gcn_features_2026-12/experiment.py seal
python experiments/gcn_features_2026-12/score.py
```

The implementation and prepared-input cache are hashed. A code change after
preparation makes task execution fail rather than mixing implementations.
The scorer verifies every prediction hash and selected-configuration manifest
before it opens the first gold standard.

Preparation was refreshed against the same hashed input snapshots after this
small-graph diagnostic fix, before any grid training. `experiment.py refresh`
refuses to operate once tuning reports exist.

Slurm rejected further submissions at its per-user job-count limit. Pending
per-algorithm final-fit arrays were replaced by one sequential fit job per
DREAM4 dataset and eight fit batches per DREAM5 dataset. `fit_batch.py` invokes
the identical `fit_task` function for every algorithm, mode and seed. This
changes scheduling only; tuning remains one configuration per array task.

## Scheduler cleanup audit

Twenty-three DREAM4 grid tasks were marked TIMEOUT by Slurm after writing
complete reports and recording a zero script exit code; the job logs show
cleanup/task-epilog timeouts. This canceled nine downstream selection chains.
The full reports were collected with identical-input and complete-grid checks.
`grid_completion_audit.csv` records both scheduler state and script exit status.
Downstream jobs now use `afterany` plus `validate_ready.py`: selection requires
every grid script to have exited zero and all reports to pass validation; fits
require the exact selected configuration; freezing requires every final-fit
file to match its saved hash and seed ensemble. Actual missing or failed model
outputs still stop the pipeline. No model settings or labels enter this repair.

## Subsequent numerical-test correction

The [consensus pilot's numerical audit](../consensus_acat_pilot_2026-12/README.md#pre-run-numerical-audit)
found that sparse/dense feature storage can yield different Adam trajectories on
a compute node, despite equivalent fixed-weight outputs and gradients. The test
now checks those mathematical invariants and same-seed sparse repeatability,
rather than asserting that separate training trajectories match. No WP2 model
code, frozen prediction or biological result was changed. Earlier passing tests
did not establish hardware-independent sparse/dense training equivalence.
