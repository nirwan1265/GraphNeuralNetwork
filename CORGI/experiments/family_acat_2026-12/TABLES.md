# Family-weighted ACAT: DREAM4 and DREAM5

One fixed family map; identical eligible members and frozen input scores. No gold used for weights or tuning. All 13 predictions sealed before scoring. All unchanged AUPR/AUROC values reproduce the previous filtered-ACAT evaluation.

**AUPR is average precision over the full ranking.** DREAM4 retains the existing undirected evaluation; DREAM5 retains directed eligible pairs and scores only explicit labels. These datasets have been examined in earlier experiments; this is a development comparison, not an untouched validation set.

| Dataset | Filtered raw ACAT AUPR | Family ACAT AUPR | Difference | Raw AUROC | Family AUROC | Best individual AUPR |
|---|---:|---:|---:|---:|---:|---|
| dream4_mf100_1 | 0.229615 | 0.233592 | +0.003977 | 0.743634 | 0.741077 | GENIE3_RF (0.254064) |
| dream4_mf100_2 | 0.266745 | 0.263657 | -0.003087 | 0.707267 | 0.701244 | KBOOST (0.363803) |
| dream4_mf100_3 | 0.381696 | 0.375963 | -0.005733 | 0.755524 | 0.751759 | GENIE3_RF (0.385774) |
| dream4_mf100_4 | 0.348358 | 0.346289 | -0.002069 | 0.747175 | 0.746789 | TIGRESS (0.353585) |
| dream4_mf100_5 | 0.336122 | 0.323705 | -0.012417 | 0.762704 | 0.757571 | KBOOST (0.383277) |
| dream4_ts10_1 | 0.658139 | 0.654706 | -0.003433 | 0.760101 | 0.775253 | SCANBMA (0.753782) |
| dream4_ts10_2 | 0.524184 | 0.524131 | -0.000053 | 0.729947 | 0.708556 | NARROMI (0.652038) |
| dream4_ts10_3 | 0.576856 | 0.574172 | -0.002684 | 0.769585 | 0.741935 | SCANBMA (0.782721) |
| dream4_ts10_4 | 0.522398 | 0.539668 | +0.017270 | 0.772727 | 0.782828 | SCANBMA (0.706300) |
| dream4_ts10_5 | 0.836772 | 0.779258 | -0.057514 | 0.890374 | 0.882353 | SWING (0.880770) |
| dream5_net1_insilico | 0.277488 | 0.268812 | -0.008676 | 0.809264 | 0.812591 | PORTIA (0.371558) |
| dream5_net3_ecoli | 0.107628 | 0.112874 | +0.005246 | 0.663178 | 0.667560 | PORTIA (0.121926) |
| dream5_net4_yeast | 0.025222 | 0.024972 | -0.000250 | 0.564615 | 0.563214 | PORTIA (0.029382) |

## AUPR rank sums

The same 25 individual methods plus both ACAT variants compete in each of all 13 datasets (27 entries). Exact ties use average ranks. Lower rank sum is better. These sums cannot be compared directly with earlier tables that contained different competitors. The separate fixed-reference CSV inserts each ACAT variant alone against the same 25 individuals.

| Position | Method | Datasets | Rank sum |
|---:|---|---:|---:|
| 1 | Filtered raw ACAT | 13 | 51 |
| 2 | Family-weighted ACAT | 13 | 61 |
| 3 | GENIE3_RF | 13 | 64 |
| 4 | GRNBOOST2 | 13 | 77 |
| 5 | GENIE3_ET | 13 | 98 |
| 6 | TIGRESS_LITE | 13 | 117 |
| 7 | INFERELATOR | 13 | 152 |
| 8 | ANOVA | 13 | 153 |
| 9 | KBOOST | 13 | 157 |
| 10 | PEARSON | 13 | 169 |
| 11 | GENENET | 13 | 171 |
| 12 | PCACMI | 13 | 177 |
| 13 | MRNET | 13 | 181 |
| 14 | MRNETB | 13 | 183 |
| 15 | CMI2NI | 13 | 185 |
| 16 | NARROMI | 13 | 186 |
| 16 | PORTIA | 13 | 186 |
| 18 | CLR | 13 | 187 |
| 19 | WGCNA | 13 | 202 |
| 20 | ELASTICNET | 13 | 205 |
| 21 | PLSNET | 13 | 243 |
| 22 | ARACNE | 13 | 265.5 |
| 23 | PPCOR | 13 | 271 |
| 24 | BC3NET | 13 | 273 |
| 25 | RTPSTAR | 13 | 290 |
| 26 | C3NET | 13 | 293.5 |
| 27 | NONLINEARODES | 13 | 316 |

## Top-100 labelled pairs

TP/FP use identical budgets. If fewer than 100 pairs exist, all are selected. All four budgets and FN counts are in results.csv; true edges gained/lost are in edge_changes.csv.

| Dataset | Raw TP / FP | Family TP / FP | TP change |
|---|---:|---:|---:|
| dream4_mf100_1 | 36 / 64 | 35 / 65 | -1 |
| dream4_mf100_2 | 50 / 50 | 49 / 51 | -1 |
| dream4_mf100_3 | 60 / 40 | 57 / 43 | -3 |
| dream4_mf100_4 | 56 / 44 | 59 / 41 | +3 |
| dream4_mf100_5 | 55 / 45 | 54 / 46 | -1 |
| dream4_ts10_1 | 12 / 33 | 12 / 33 | +0 |
| dream4_ts10_2 | 11 / 34 | 11 / 34 | +0 |
| dream4_ts10_3 | 14 / 31 | 14 / 31 | +0 |
| dream4_ts10_4 | 12 / 33 | 12 / 33 | +0 |
| dream4_ts10_5 | 11 / 34 | 11 / 34 | +0 |
| dream5_net1_insilico | 80 / 20 | 75 / 25 | -5 |
| dream5_net3_ecoli | 64 / 36 | 69 / 31 | +5 |
| dream5_net4_yeast | 11 / 89 | 12 / 88 | +1 |
