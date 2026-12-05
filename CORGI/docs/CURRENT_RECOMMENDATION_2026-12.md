# Current recommendation and saved experiment index — 2026-12-05


## Filtered raw ACAT follow-up

The fixed data-type filter has now been evaluated on all 13 development
benchmarks. AUPR improves on 8/13 and decreases on 5/13; the rank sum using the
unchanged original reference set improves from 54 to 51. Filtered raw ACAT ranks
first in the separate eligible-method leaderboard. These are modest mixed gains,
not a win on every dataset or an untouched validation set.

[Full results](FILTERED_ACAT_RESULTS_2026-12.md) and
[frozen protocol](../experiments/filtered_acat_2026-12/README.md) are saved.
The historical GCN configurations below were not retrained or substituted into
this comparison. Package model defaults are unchanged.

## Decision

For a general expression-only pipeline, keep **raw equal-weight ACAT** as the
comparison baseline and recommended starting point. The GCN remains an optional
research component. No package defaults were changed by these experiments.

For the strongest observed GCN result on E. coli, retain the original **three-layer
GCN, 0.4 normalized-score cutoff, 30% algorithm agreement (9 of 28), original
reconstruction loss, seeds 0/1/2 averaged, then 28 raw algorithms plus that one
GCN mean through equal-weight ACAT**. AUPR is 0.111683. The 100-run two-layer
frequency member reaches 0.110741 after ACAT, so it does not justify its additional
fits as an improvement over that E. coli result.

This three-layer setting was the exploratory maximum of the E. coli grid, not a
label-free selected universal winner. Its fixed transfer to simulated DREAM5
lost to raw ACAT. Do not select different variants for each dataset using its
biological gold and then claim general held-out performance.

Our current method is competitive with many individual algorithms, especially
on E. coli, but has not demonstrated superiority to the strongest individual
algorithms or consistent biological improvement from the GCN. Continued blind
architecture/seed/threshold/loss sweeps on these same gold scores are not a
credible route to proving that contribution.

## Comparable results against individual algorithms

AUPR is average precision. TP is at top 1,000 explicitly labelled directed
TF-target pairs; FP equals 1,000 minus TP. Unlabelled pairs are excluded.
Raw algorithm comparisons below use the same 28-member candidate/evaluation
setup as the recent experiments.

| Dataset | Method | AUPR | TP at 1,000 |
| --- | --- | ---: | ---: |
| E. coli | PORTIA | 0.121926 | 317 |
| E. coli | ELASTICNET | 0.117281 | 291 |
| E. coli | CORGI raw + original three-layer GCN | 0.111683 | 271 |
| E. coli | CORGI raw + 100-run two-layer frequency | 0.110741 | 272 |
| E. coli | CORGI raw ACAT | 0.107332 | 272 |
| E. coli | GRNBOOST2 | 0.104880 | 258 |
| E. coli | GENIE3_RF | 0.099162 | 224 |
| Simulated | PORTIA | 0.371558 | 816 |
| Simulated | GRNBOOST2 | 0.328880 | 745 |
| Simulated | TIGRESS_LITE | 0.297973 | 735 |
| Simulated | GENIE3_RF | 0.290149 | 681 |
| Simulated | ELASTICNET | 0.277148 | 719 |
| Simulated | CORGI raw ACAT | 0.275334 | 667 |
| Simulated | CORGI raw + 100-run two-layer frequency | 0.274591 | 665 |
| Simulated | CORGI raw + original three-layer GCN | 0.273297 | 662 |
| Simulated | INFERELATOR | 0.266190 | 713 |

The E. coli exploratory three-layer combination exceeds 26 of the 28 single
algorithms in AUPR, falling below PORTIA and ELASTICNET. It finds fewer truths
at top 1,000 than either of those two. On simulated, raw ACAT is below the five
leading single methods above, though above many other inputs. Comparable does
not mean universally best, and AUPR ranking need not match TP at one budget.

Earlier agreement-weighted ACAT reached 0.278317 on simulated using 29 members
(including GLASSO), versus its matched 29-member raw baseline 0.275083. That is
a separate member set from the 28-member table and is not a general-default
result: the rule lost on E. coli and yeast. On the five DREAM4 multifactorial
networks, weighted ACAT averaged 0.318287 versus raw 0.312446; adding the fixed
consensus GCN averaged 0.312048, giving no mean improvement over raw ACAT.

Sources: [E. coli individual comparisons](../experiments/ecoli_voting_gcn_2026-12/README.md),
[simulated individual comparisons](../experiments/voting_gcn_transfer_2026-12/README.md),
[100-run ACAT](../experiments/seed_acat_fusion_2026-12/README.md),
[agreement-weighted DREAM5](../experiments/agreement_acat_dream5_2026-12/README.md),
[multifactorial pilot](../experiments/consensus_acat_pilot_2026-12/README.md).

## What the recent experiments established

- Two layers reduce model-only simulated false positives relative to three,
  mainly by retaining true input edges. E. coli AUPR declines. The one-/zero-layer
  controls do not provide a consistent fix. Zero layers can still make indirect
  false predictions because it learns the same reconstruction targets.
- Combining depths 0/1/2 modestly improves simulated model-only ranking at some
  budgets, but does not close the gap to raw ACAT. Raw+depth-average and
  raw+depth-vote combinations do not improve consistently across datasets.
- Across 100 two-layer seeds, the E. coli 80% subset has 27 TP / 4 FP among
  31 labelled pairs (49 selected total, 18 unlabelled), versus raw ACAT 24 / 7
  at the same labelled budget. It has only 1.31% labelled recall. This small
  descriptive gain does not establish precision across all 49 edges. Every
  tested simulated threshold loses to raw ACAT at matched labelled budgets.
- Adding the 100-seed frequency ranking to raw ACAT improves E. coli AUPR to
  0.110741 but leaves TP at 1,000 at 272. Simulated AUPR is 0.274591, below raw 0.275334.
- Confidence-aware loss (full negative weight through ACAT percentile 90,
  decreasing linearly to 0.1 at percentile 100) lowers model-only AUPR on both.
  Simulated TP at 1,000 drops463 → 384: 83 fewer true input edges, only 4 extra true
  outside-input edges, and 95 extra outside-input false edges. A matched uniform
  penalty-reduction control does better there. This fixed rule is not a fix.
- TF information already restricts eligible training/output pairs to TF->gene.
  Current consensus GCN node features are identities. Some raw algorithms can
  use TF restrictions during inference; the provenance of cached runs should
  be audited before assuming every applicable method used this rather than
  post-hoc filtering. Algorithm compatibility should follow data requirements,
  not gold-score member selection or the assumption that disagreement is error.

## Saved experiment index

Every row links to its protocol/results report. Commit IDs identify the completed
experiment changes on HPC main. Later documentation commits do not replace the
frozen prediction manifests.

| Experiment | Commit | Saved report |
| --- | --- | --- |
| Consensus/weighted ACAT pilot | `cc7753f` | [consensus_acat_pilot_2026-12](../experiments/consensus_acat_pilot_2026-12/README.md) |
| Agreement-weighted ACAT on DREAM5 | `dc0d11e` | [agreement_acat_dream5_2026-12](../experiments/agreement_acat_dream5_2026-12/README.md) |
| E. coli cutoff audit | `88ec8a9` | [ecoli_cutoff05_audit_2026-12](../experiments/ecoli_cutoff05_audit_2026-12/README.md) |
| E. coli voting grid | `cb040a3` | [ecoli_voting_grid_2026-12](../experiments/ecoli_voting_grid_2026-12/README.md) |
| E. coli voting-graph GCN grid | `12668b9` | [ecoli_voting_gcn_2026-12](../experiments/ecoli_voting_gcn_2026-12/README.md) |
| Fixed voting GCN transfer | `b799415` | [voting_gcn_transfer_2026-12](../experiments/voting_gcn_transfer_2026-12/README.md) |
| Frozen path diagnostics | `fb5a3d1` | [frozen_path_diagnostics_2026-12](../experiments/frozen_path_diagnostics_2026-12/README.md) |
| Two-/three-layer matched control | `a9f59e1` | [gcn_depth_control_2026-12](../experiments/gcn_depth_control_2026-12/README.md) |
| One-/zero-layer matched controls | `b3362d5` | [gcn_shallow_controls_2026-12](../experiments/gcn_shallow_controls_2026-12/README.md) |
| Depth mean/vote ensembles | `7cc7bad` | [depth_ensemble_2026-12](../experiments/depth_ensemble_2026-12/README.md) |
| Depth ensembles plus raw ACAT | `cba7002` | [depth_acat_fusion_2026-12](../experiments/depth_acat_fusion_2026-12/README.md) |
| 100-seed two-layer consensus | `52877a3` | [seed_consensus_2026-12](../experiments/seed_consensus_2026-12/README.md) |
| 100-seed ensembles plus raw ACAT | `e7784ca` | [seed_acat_fusion_2026-12](../experiments/seed_acat_fusion_2026-12/README.md) |
| Confidence-aware loss controls | `3b5d8f2` | [confidence_loss_2026-12](../experiments/confidence_loss_2026-12/README.md) |

Earlier WP0/WP1/WP2 evidence remains in `matched_members_2026-12`,
`heldout_tuning_2026-12`, and `gcn_features_2026-12`. Historical masked-edge,
expression-prediction, adaptive ElasticNet, architecture and repeat-run evidence
remains in [REJECTED.md](REJECTED.md) and its linked experiment folders.

## Storage, reproducibility and next action

- Authoritative repo: `/share/maize/ntanduk/GraphNeuralNetwork`, branch `main`.
- Package and experiments: `CORGI/`; conda environment:
  `/usr/local/usrapps/maize/ntanduk/corgi_env`, activated before Python.
- Scripts, fixed protocols, small result tables, audits, reports and prediction
  hashes are committed. Large prediction arrays remain on HPC under ignored
  experiment `artifacts/`; they are **not in Git**. Keep those directories to
  reproduce evaluations. Logs remain in ignored `logs/` directories.
- A local copy of scripts, reports and small result files is under
  `/Users/nirwantandukar/Documents/papers/GRN/corgi_wp2_review`.
- `CORGI_WP_STATUS.json` in the local workspace records jobs, commits and state.
  The existing `publish_corgi_from_hpc.sh` helper supports user-controlled transfer
  and publication. No new pushes were performed by this work.
- `SAVED_STATE_2026-12.json` records the final frozen-artifact verification and
  package test result for this documentation update.

No new model experiment is scheduled. Preserve the original three-layer candidate
for future independent validation, use raw ACAT as the main baseline, and do not
present the current GCN as a general improvement. Any future scientific claim
needs a fixed design and independent evaluation, with raw evidence preserved.
