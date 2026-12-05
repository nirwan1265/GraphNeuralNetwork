# Matched two-layer versus three-layer voting GCN

## Fixed protocol

The user requested a two-layer control on both E. coli and DREAM5 simulated,
with everything else unchanged and no biological labels in training or tuning.
Use the frozen 0.4-score / 30%-agreement graphs (626 and 756 ordered edges),
the same 28 algorithm members, all selected positives and the same eligible
TF-target negative pools. No new thresholds or algorithms are selected.

Three layers: the original encoder, 32 -> 32 -> 16.
Two active propagation layers: bypass only the middle GCNConv, retaining
BatchNorm, ReLU, dropout and the hidden residual connection before the final
32 -> 16 convolution. This is a controlled removal of one aggregation step,
not a search over alternative two-layer/residual designs.

Both arms allocate the original constructor, including the unused middle
convolution, to preserve initialization RNG consumption. The unused block has
no gradients or updates in the two-layer arm. It contributes no propagation
or predictions and removes 1,056 active encoder parameters. This allows exact
matching of the other initial weights, decoder initialization, dropout RNG
schedule and per-epoch negative samples. Initial state hashes and all negative
sample indices are checked per paired seed. No package source is edited; the
encoder substitution is temporary inside each experiment-local fit and restored
on exit, including failures.

Unchanged: identity node features, directed graph, symmetric normalization,
asymmetric bilinear decoder, BCE reconstruction objective, 300 epochs,
learning rate .01, dropout .01, weight decay 1e-8, embedding dimension 16,
seeds 0/1/2 averaged, and equal-weight ACAT over 28 raw methods plus the one
averaged model member. No early stopping or best-seed selection.

Fresh three-layer controls must reproduce the historical frozen per-seed
outputs within preregistered rtol=1e-5 / atol=1e-6 before scoring; report exact
agreement and maximum discrepancies. Both depths and both datasets must freeze
before the separate scorer reads gold. All original predictions remain intact.

## Evaluation

Primary comparison: FP at the top 1,000 labelled pairs, separately for GCN-only
and raw+GCN on each dataset. At fixed K, one fewer FP equals one more TP.
Also report AUPR/AUROC; TP/FP/FN, precision and recall at 100/500/2,000; per-seed
scores; and fixed >=0.5 selected-edge operating points with their differing
selection budgets. The normalized GCN threshold is not a calibrated probability.

Reuse the frozen diagnostic path classes and input-edge flags. Count non-input
false positives with two-hop, three-hop, four-plus or absent directed paths;
report true/false edges gained and lost versus the three-layer control. Path
length is not a causal attribution of a prediction to a neural layer.

Score only explicitly labelled ordered TF-target pairs. No unlabelled pair is
counted as a biological negative. Both datasets have previously been evaluated;
this is a fixed ablation, not pristine held-out validation. No defaults change
or follow-up sweep is authorized by this protocol.

## Execution

From CORGI, use the configured environment activation in run.sbatch. The job
runs the full package suite, focused depth/pairing tests, both paired training
arms on both datasets, complete prediction sealing and external scoring.
Large arrays stay on HPC under ignored artifacts/. Small protocols, records,
checks and result tables are committed.

## Results

**Two layers reduce FP@1,000 on both datasets, but the effect is strongly
dataset- and stage-dependent.** The largest gain is GCN-only on DREAM5
simulated (82 fewer false positives). After ACAT fusion, each dataset gains
only one true edge at the same budget. Overall AUPR improves on simulated
data but declines on E. coli. No default is changed.

All values below use the fixed mean over seeds 0/1/2. K is a budget of
explicitly labelled ordered pairs; it is not a count over unlabelled pairs.

| Dataset | Stage | FP@1,000: 3 layers | FP@1,000: 2 layers | Difference | AUPR: 3 layers | AUPR: 2 layers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E. coli | GCN only | 853 | 847 | -6 | 0.070106 | 0.063359 |
| E. coli | Raw + GCN | 729 | 728 | -1 | 0.111683 | 0.109596 |
| DREAM5 simulated | GCN only | 537 | 455 | -82 | 0.091061 | 0.108842 |
| DREAM5 simulated | Raw + GCN | 338 | 337 | -1 | 0.273297 | 0.273726 |

Matched raw ACAT remains 0.107332 on E. coli (272 TP / 728 FP at top 1,000)
and 0.275334 on simulated data (667 TP / 333 FP). Two-layer fusion remains
above raw ACAT in E. coli AUPR (0.109596), but below raw ACAT on simulated
data (0.273726). It matches raw E. coli TP@1,000 and trails raw simulated by
four true edges. The earlier E. coli graph setting was chosen post-hoc;
these are previously examined benchmarks, not independent confirmation.

### Where the false positives changed

For GCN-only top 1,000, count proposals outside the input graph:

| Dataset | Path | FP: 3 layers | FP: 2 layers | TP: 3 layers | TP: 2 layers |
| --- | --- | ---: | ---: | ---: | ---: |
| E. coli | 2_hops | 32 | 32 | 35 | 35 |
| E. coli | 3_hops | 12 | 12 | 17 | 17 |
| E. coli | 4plus | 0 | 0 | 0 | 0 |
| E. coli | no_path | 751 | 745 | 4 | 10 |
| DREAM5 simulated | 2_hops | 256 | 230 | 24 | 28 |
| DREAM5 simulated | 3_hops | 24 | 7 | 2 | 0 |
| DREAM5 simulated | 4plus | 0 | 0 | 0 | 0 |
| DREAM5 simulated | no_path | 62 | 2 | 2 | 3 |

On simulated data, non-input false positives fall by 103 (342 -> 239).
Input-edge false positives rise by 21 (195 -> 216), giving the net reduction
of 82. **Most additional true edges were already in the training input:**
input-edge TP rises 435 -> 514 (+79), while non-input TP rises 28 -> 31 (+3).
Thus the main improvement is preserving useful algorithm-selected edges,
rather than discovering many additional hidden true connections.

On E. coli, both depths retain the same input edges and the same labelled
two-/three-hop proposals at top 1,000. The six extra true edges come from
reordering no-path pairs. The two-layer model still scores three-hop pairs;
message-passing depth is not a hard cutoff on predicted pair path lengths.

E. coli GCN-only TP@100 falls 75 -> 65, even though TP@1,000 rises 147 -> 153.
A better count at one budget therefore does not imply improved AUPR across
the ranking. Simulated GCN-only improves AUPR for each of the three matched
seeds; E. coli improves for two seeds but the fixed ensemble AUPR falls.

### Complete matched ranking metrics

| Dataset | Ranking | AUPR | AUROC | TP@100 | TP@500 | TP@1,000 | TP@2,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E. coli | raw_acat | 0.107332 | 0.663974 | 63 | 211 | 272 | 331 |
| E. coli | gcn3 | 0.070106 | 0.585232 | 75 | 146 | 147 | 157 |
| E. coli | gcn2 | 0.063359 | 0.559470 | 65 | 145 | 153 | 175 |
| E. coli | combined3 | 0.111683 | 0.666749 | 69 | 213 | 271 | 331 |
| E. coli | combined2 | 0.109596 | 0.666425 | 69 | 214 | 272 | 332 |
| DREAM5 simulated | raw_acat | 0.275334 | 0.808863 | 80 | 378 | 667 | 1002 |
| DREAM5 simulated | gcn3 | 0.091061 | 0.631389 | 50 | 227 | 463 | 592 |
| DREAM5 simulated | gcn2 | 0.108842 | 0.664385 | 58 | 295 | 545 | 597 |
| DREAM5 simulated | combined3 | 0.273297 | 0.810812 | 80 | 374 | 662 | 989 |
| DREAM5 simulated | combined2 | 0.273726 | 0.812210 | 80 | 369 | 663 | 994 |

### Per-seed GCN-only results

| Dataset | Seed | AUPR: 3 layers | AUPR: 2 layers | TP@1,000: 3 layers | TP@1,000: 2 layers |
| --- | ---: | ---: | ---: | ---: | ---: |
| E. coli | 0 | 0.043993 | 0.057264 | 147 | 154 |
| E. coli | 1 | 0.043679 | 0.058326 | 146 | 173 |
| E. coli | 2 | 0.052836 | 0.052410 | 148 | 146 |
| DREAM5 simulated | 0 | 0.073331 | 0.095722 | 309 | 466 |
| DREAM5 simulated | 1 | 0.081389 | 0.101006 | 392 | 484 |
| DREAM5 simulated | 2 | 0.081172 | 0.113475 | 352 | 510 |

### Fixed normalized-score threshold 0.5

These are different selection budgets; do not interpret their FP reductions
alone as equal-budget accuracy gains or compare 0.5 with a biological probability.
Counts below are for the labelled subset only.

| Dataset | Depth | Selected labelled | TP | FP |
| --- | ---: | ---: | ---: | ---: |
| E. coli | 3 | 1176 | 147 | 1029 |
| E. coli | 2 | 300 | 143 | 157 |
| DREAM5 simulated | 3 | 2439 | 596 | 1843 |
| DREAM5 simulated | 2 | 1520 | 587 | 933 |

### Validation and interpretation

Job **2338923** exited zero. Full package tests: **137 passed, one skipped**.
Focused tests: **two passed**. All six fresh three-layer seed predictions
were **bit-identical** to their historical frozen predictions (maximum error
zero). All six two-/three-layer seed pairs had identical initial encoder and
decoder hashes and identical sampled negative indices for all 300 epochs.
The middle block received no gradient and remained unchanged in every
two-layer run; shared initialization was preserved without using that block
for message passing. Active encoder parameters decrease by exactly 1,056.

Both depths, all seeds and both datasets froze before any biological gold
access by the separate scorer. All path/budget table totals were checked.
Core package files, previous predictions and defaults are unchanged. Large
arrays remain on HPC; small manifests and all comparison tables are saved.

The two-layer ablation helps the simulated GCN-only ranking, so the extra
propagation step was contributing to errors in that setup. It is not a
universal improvement: E. coli ensemble AUPR falls and final-fusion gains are
small. This test changes propagation depth and active parameter count together;
it does not uniquely prove oversmoothing or establish that all two-layer
architectures behave the same. No more layers, seeds or thresholds were tried.
No gold was used for training or tuning in this experiment.
