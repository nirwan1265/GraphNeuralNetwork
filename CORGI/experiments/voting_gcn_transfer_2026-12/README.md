# Fixed 0.4/30% voting-GCN transfer to DREAM5 simulated

## Preregistered comparison

The user authorized testing the best observed E. coli setting unchanged on
another dataset. Use DREAM5 network 1 simulated and exactly the same 28 raw
methods as the E. coli experiment. GLASSO is cached on this dataset but was not
in the E. coli ensemble, so it is excluded from every matched combination and
from voting. Its individual score and the existing 29-method raw ACAT are
reported separately as references, never substituted for the matched baseline.

Per-method float64 min-max scaling over eligible ordered TF-target pairs;
score >=0.4 casts one vote. At least nine of 28 votes are required (ceil(30%)).
All selected graph edges enter training and propagation; no additional degree
cutoff, member filtering, graph-density tuning or biological-label selection.

The unchanged GCN uses identity features, directed adjacency, symmetric degree
normalization, an asymmetric bilinear decoder, 300 epochs, hidden/embedding 16,
dropout .01, lr .01, weight decay 1e-8 and seeds 0/1/2 averaged. The exact config
and implementation come from the frozen E. coli experiment and are hash-checked.
Uniform sampled non-input pairs are pseudo-negatives, not known biological
negatives. Empty input means no training and no threshold adjustment.

**Primary pass rule:** raw 28 methods + one three-seed GCN member must have
higher AUPR than both matched raw ACAT and raw + the untrained binary graph.
Also report whether it beats the original 29-method ACAT. A single-network
pass does not establish statistical significance. No grid, seed selection,
early stopping, hyperparameter changes, or follow-up sweep after scoring.

## Evaluation and provenance

Build/freeze all baselines and graph before fitting. Freeze every prediction,
then run the separate external scorer. Biological gold is used only after
complete hash verification, on explicitly labelled ordered TF-target pairs.
Report AUPR, AUROC, TP/FP/FN at 100/500/1,000/2,000 labelled pairs, selected-edge
operating points and true-edge gains/losses versus matched raw ACAT. Descending
sort casts unsigned vote/binary vectors to float before negation. GCN threshold
0.5 is a normalized-score operating point, not a calibrated probability.

0.4/30% was chosen after E. coli gold-based evaluation. DREAM5 simulated has
also been examined in earlier experiments. This is a fixed-setting transfer
test, not a pristine held-out benchmark or a label-free choice of the cutoff.
No gold edges enter fitting or tuning during this transfer. Defaults unchanged.

Run from CORGI after activating the configured environment:

```bash
mkdir -p experiments/voting_gcn_transfer_2026-12/logs
sbatch --output=experiments/voting_gcn_transfer_2026-12/logs/run_%j.log experiments/voting_gcn_transfer_2026-12/run.sbatch
```

The job runs package tests and focused protocol tests, generates and freezes
predictions, and then scores them in a separate process. Large predictions stay
on HPC under ignored artifacts/. Do not overwrite an existing protocol.

## Results

**The fixed transfer failed the predeclared pass rule.** Raw + GCN AUPR is
0.273297 versus matched raw ACAT 0.275334 and raw + binary graph 0.275411.
The difference from matched raw ACAT is -0.002037 (-0.74% relative). It also
falls below the original 29-method raw ACAT (0.275083). No thresholds, seeds,
members or hyperparameters were adjusted after scoring.

The input graph has 756 ordered edges, nine votes required, 641 incident genes
and 135 TFs with outgoing edges. The candidate universe contains 1,643 genes,
195 TFs and 320,190 ordered eligible pairs. Evaluation uses only 278,392
explicitly labelled pairs, including 4,012 positives.

| Ranking | AUPR | AUROC | TP@100 | TP@500 | TP@1,000 | TP@2,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw ACAT, matched 28 | 0.275334 | 0.808863 | 80 | 378 | 667 | 1002 |
| Raw + binary graph, matched 28 | 0.275411 | 0.808863 | 81 | 377 | 668 | 1002 |
| Raw + GCN, matched 28 | 0.273297 | 0.810812 | 80 | 374 | 662 | 989 |
| Vote + raw tie-break | 0.267650 | 0.791333 | 90 | 389 | 665 | 990 |
| Plain vote count | 0.227083 | 0.755238 | 90 | 383 | 663 | 944 |
| Binary graph | 0.106161 | 0.566019 | 58 | 368 | 534 | 542 |
| GCN alone, three-seed mean | 0.091061 | 0.631389 | 50 | 227 | 463 | 592 |
| Original raw ACAT, 29-method reference | 0.275083 | 0.808870 | 81 | 378 | 666 | 996 |

At top 1,000 labelled pairs, raw + GCN gains six true edges and loses eleven
versus matched raw ACAT (667 → 662). At top 2,000 it gains one and loses
fourteen (1,002 → 989). GCN alone at top 1,000 gains 46 and loses 250
(667 → 463). The combined AUROC rises slightly, but AUPR and these fixed
budgets do not improve.

The literal input graph selects 533 TP / 223 FP (70.50% precision, 13.29%
recall); all 756 selected edges have labels here. Thresholding the normalized
GCN output at 0.5 selects 596 TP / 1,843 FP (24.44% precision, 14.86%
recall). These operating points have different budgets; 0.5 is not a calibrated
probability. Binary top-K rows additionally include arbitrary candidate-index
tie-breaking, so actual selected-edge counts are the relevant graph precision.

GCN individual-seed AUPRs are 0.073331, 0.081389 and 0.081172; the fixed
three-seed mean reaches 0.091061. No best seed was chosen.

### Transfer compared with the exploratory E. coli result

| Dataset | Matched raw ACAT | Raw + GCN, 0.4/30% | Difference | Status |
| --- | ---: | ---: | ---: | --- |
| E. coli | 0.107332 | 0.111683 | +0.004351 | Best observed after full grid scoring |
| DREAM5 simulated | 0.275334 | 0.273297 | -0.002037 | One fixed-setting transfer |

The E. coli improvement did not transfer. This does not establish that every
GCN design is ineffective; it limits the evidence for this voting-graph
reconstruction and fusion rule. Retain raw ACAT as the working baseline,
leave package defaults unchanged, and do not perform another gold-guided
threshold sweep on this dataset.

### Individual algorithm comparison

All cached algorithms use the same labelled evaluation mask. GLASSO is a
reference only and is not in the matched 28-member ensemble. Five individual
algorithms exceed the combined AUPR: PORTIA, GRNBOOST2, TIGRESS_LITE, GENIE3_RF
and ELASTICNET.

| Algorithm | In matched ensemble? | AUPR | AUROC | TP@1,000 |
| --- | --- | ---: | ---: | ---: |
| PORTIA | Yes | 0.371558 | 0.810198 | 816 |
| GRNBOOST2 | Yes | 0.328880 | 0.830086 | 745 |
| TIGRESS_LITE | Yes | 0.297973 | 0.773884 | 735 |
| GENIE3_RF | Yes | 0.290149 | 0.830710 | 681 |
| ELASTICNET | Yes | 0.277148 | 0.763497 | 719 |
| INFERELATOR | Yes | 0.266190 | 0.724220 | 713 |
| GENIE3_ET | Yes | 0.255307 | 0.827335 | 620 |
| PLSNET | Yes | 0.243618 | 0.826275 | 610 |
| CLR | Yes | 0.222058 | 0.740209 | 616 |
| PUC | Yes | 0.207845 | 0.768232 | 523 |
| MRNET | Yes | 0.204171 | 0.740429 | 568 |
| PIDC | Yes | 0.203564 | 0.759432 | 560 |
| MRNETB | Yes | 0.198727 | 0.742130 | 525 |
| NARROMI | Yes | 0.189516 | 0.757144 | 522 |
| PEARSON | Yes | 0.189338 | 0.764636 | 494 |
| PCACMI | Yes | 0.185193 | 0.762992 | 493 |
| CMI2NI | Yes | 0.181635 | 0.763446 | 497 |
| ANOVA | Yes | 0.181383 | 0.771727 | 455 |
| WGCNA | Yes | 0.164074 | 0.801335 | 414 |
| GLASSO | No (reference) | 0.155779 | 0.609973 | 567 |
| LEAP | Yes | 0.152771 | 0.711043 | 470 |
| BC3NET | Yes | 0.123057 | 0.570272 | 540 |
| ARACNE | Yes | 0.095704 | 0.553833 | 409 |
| RTPSTAR | Yes | 0.082072 | 0.577290 | 405 |
| GENENET | Yes | 0.081776 | 0.622377 | 323 |
| C3NET | Yes | 0.081104 | 0.539294 | 320 |
| KBOOST | Yes | 0.054301 | 0.446410 | 319 |
| NONLINEARODES | Yes | 0.024758 | 0.617306 | 15 |
| PPCOR | Yes | 0.018219 | 0.544207 | 38 |

### Execution and validation

Slurm job **2330588** exited zero. Full package tests: **137 passed, one
skipped**. Focused protocol tests: **three passed**, covering exact cutoff,
vote requirement, constant scores, unsigned sorting and directed label masks.
All **40 predictions** were frozen before the separate scorer opened gold.
The original E. coli protocol/source check passed; model settings and seeds
were unchanged. The existing 29-method ACAT vector was preserved bit-for-bit.
Preparation plus three fits and sealing took about 12 seconds, excluding
tests, scheduler wait and scoring. Small reports/manifests are committed;
large arrays remain on HPC under artifacts/.

AUPR is average precision. Neither dataset is a pristine held-out benchmark.
This run is a fixed transfer check, not a significance test or a new tuning
round. No predictions were retrained after evaluation.
