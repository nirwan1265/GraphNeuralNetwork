## Filtered per-algorithm GCN + ACAT — 13 datasets

Matched comparison using the exact retained members from filtered raw ACAT. Each retained algorithm uses its original frozen, independently fitted GCN reconstruction: all model settings and seeds are unchanged. Equal-weight ACAT combines K raw and K reconstructed vectors. This is not the separate voting-graph GCN.

GCN + ACAT increased AUPR on **3/13** datasets, decreased it on **10/13**, and tied on **0/13**. All predictions were frozen before gold scoring; no training or tuning used gold standards. These are previously examined development datasets.

| Dataset | Algorithms | Filtered raw AUPR | Filtered GCN + ACAT AUPR | Change | GCN + ACAT rank |
|---|---:|---:|---:|---:|---:|
| dream4_mf100_1 | 30 | 0.2296 | 0.2168 | -0.012817 | 7/31 |
| dream4_mf100_2 | 30 | 0.2667 | 0.2472 | -0.019587 | 9/31 |
| dream4_mf100_3 | 30 | 0.3817 | 0.3373 | -0.044351 | 11/31 |
| dream4_mf100_4 | 30 | 0.3484 | 0.3319 | -0.016496 | 9/31 |
| dream4_mf100_5 | 30 | 0.3361 | 0.3023 | -0.033773 | 12/31 |
| dream4_ts10_1 | 38 | 0.6581 | 0.6962 | +0.038019 | 4/39 |
| dream4_ts10_2 | 38 | 0.5242 | 0.5249 | +0.000678 | 11/39 |
| dream4_ts10_3 | 37 | 0.5769 | 0.5859 | +0.009083 | 9/38 |
| dream4_ts10_4 | 37 | 0.5224 | 0.4744 | -0.048027 | 20/38 |
| dream4_ts10_5 | 38 | 0.8368 | 0.8184 | -0.018338 | 3/39 |
| dream5_net1_insilico | 28 | 0.2775 | 0.2654 | -0.012088 | 7/29 |
| dream5_net3_ecoli | 27 | 0.1076 | 0.0962 | -0.011403 | 6/28 |
| dream5_net4_yeast | 25 | 0.0252 | 0.0243 | -0.000949 | 4/26 |

Per-dataset GCN + ACAT ranks compare against retained individual algorithms only. DREAM5 preserves directed TF→target pairs and scores labelled pairs only; DREAM4 retains its original undirected evaluation.

### Fixed-reference rank sums

Insert one filtered candidate at a time into the same 27 references: 25 eligible common individual algorithms and the two historical ensembles. This holds the denominator at 28 and reproduces the previous filtered raw-ACAT sum of 56. Lower is better.

| Method | Datasets | Competitors | Rank sum |
|---|---:|---:|---:|
| Filtered raw ACAT | 13 | 28 | 56 |
| Filtered per-algorithm GCN + ACAT | 13 | 28 | 95 |

### All-method rank sums

All 29 entries compete simultaneously on each of the 13 datasets. This denominator differs from the fixed-reference comparison above; do not compare sums across those tables. There is no mean-rank column.

| Position | Method | Datasets | Rank sum |
|---:|---|---:|---:|
| 1 | Filtered raw ACAT | 13 | 59 |
| 2 | Original raw ACAT | 13 | 64 |
| 3 | GENIE3_RF | 13 | 75 |
| 4 | GRNBOOST2 | 13 | 87 |
| 5 | Filtered per-algorithm GCN + ACAT | 13 | 105 |
| 6 | GENIE3_ET | 13 | 110 |
| 7 | GCN + ACAT (historical) | 13 | 116 |
| 8 | TIGRESS_LITE | 13 | 133 |
| 9 | INFERELATOR | 13 | 170 |
| 10 | ANOVA | 13 | 173 |
| 10 | KBOOST | 13 | 173 |
| 12 | PEARSON | 13 | 189 |
| 13 | GENENET | 13 | 192 |
| 14 | MRNET | 13 | 199 |
| 15 | PCACMI | 13 | 202 |
| 15 | PORTIA | 13 | 202 |
| 17 | NARROMI | 13 | 205 |
| 18 | CMI2NI | 13 | 209 |
| 18 | MRNETB | 13 | 209 |
| 20 | CLR | 13 | 211 |
| 21 | WGCNA | 13 | 224 |
| 22 | ELASTICNET | 13 | 225 |
| 23 | PLSNET | 13 | 265 |
| 24 | ARACNE | 13 | 288.5 |
| 25 | PPCOR | 13 | 295 |
| 26 | BC3NET | 13 | 297 |
| 27 | RTPSTAR | 13 | 316 |
| 28 | C3NET | 13 | 319.5 |
| 29 | NONLINEARODES | 13 | 342 |

[Protocol, hashes, member lists, TP/FP/FN and edge changes](./README.md). Historical results remain preserved below.
