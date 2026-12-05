# Filtered raw ACAT results

## Filtered raw ACAT — all 13 datasets

Raw ACAT was recomputed using the fixed data-type filter on the original frozen algorithm predictions. No algorithms or GCNs were retrained, and no gold standards were used to select members or tune ACAT. All 13 new predictions were frozen before a separate scoring stage.

LEAP was excluded from steady-state datasets because it requires ordered data, and from time-series datasets because the frozen legacy LEAP outputs predate the corrected trajectory input contract. All other original matched members were retained.

AUPR increased on **8/13** datasets, decreased on **5/13**, and was unchanged on **0/13**. These are previously examined development benchmarks.

| Dataset | Members: old → filtered | Original AUPR | Filtered AUPR | Change | Best eligible individual (AUPR) | Filtered rank |
|---|---:|---:|---:|---:|---|---:|
| DREAM4 multifactorial 100 — 1 | 31 → 30 | 0.2297 | 0.2296 | -0.000075 | GENIE3_RF: 0.2541 | 5/31 |
| DREAM4 multifactorial 100 — 2 | 31 → 30 | 0.2663 | 0.2667 | +0.000401 | KBOOST: 0.3638 | 7/31 |
| DREAM4 multifactorial 100 — 3 | 31 → 30 | 0.3816 | 0.3817 | +0.000078 | GENIE3_RF: 0.3858 | 3/31 |
| DREAM4 multifactorial 100 — 4 | 31 → 30 | 0.3481 | 0.3484 | +0.000241 | TIGRESS: 0.3536 | 2/31 |
| DREAM4 multifactorial 100 — 5 | 31 → 30 | 0.3365 | 0.3361 | -0.000339 | KBOOST: 0.3833 | 5/31 |
| DREAM4 time series 10 — 1 | 39 → 38 | 0.6544 | 0.6581 | +0.003702 | SCANBMA: 0.7538 | 7/39 |
| DREAM4 time series 10 — 2 | 39 → 38 | 0.5262 | 0.5242 | -0.002042 | NARROMI: 0.6520 | 11/39 |
| DREAM4 time series 10 — 3 | 38 → 37 | 0.5658 | 0.5769 | +0.011057 | SCANBMA: 0.7827 | 10/38 |
| DREAM4 time series 10 — 4 | 38 → 37 | 0.5118 | 0.5224 | +0.010554 | SCANBMA: 0.7063 | 8/38 |
| DREAM4 time series 10 — 5 | 39 → 38 | 0.8424 | 0.8368 | -0.005629 | SWING: 0.8808 | 2/39 |
| DREAM5 simulated | 29 → 28 | 0.2751 | 0.2775 | +0.002405 | PORTIA: 0.3716 | 5/29 |
| DREAM5 E. coli | 28 → 27 | 0.1073 | 0.1076 | +0.000296 | PORTIA: 0.1219 | 3/28 |
| DREAM5 yeast | 26 → 25 | 0.0253 | 0.0252 | -0.000073 | PORTIA: 0.0294 | 3/26 |

AUPR is average precision. The filtered rank compares filtered ACAT against the retained individual methods on that dataset, with no other ensembles in that per-dataset rank. DREAM4 uses the original undirected pairs; DREAM5 preserves TF→target direction and scores only explicitly labelled pairs. The original baseline predictions reproduced bit-for-bit, and every unchanged individual/ensemble AUPR and AUROC matched the published scores.

### Rank sums with the original comparison set held fixed

These sums use exactly the original 26 individual references plus the historical GCN + ACAT and **one ACAT version at a time** (28 competitors per dataset). This preserves direct comparability with the previously published raw-ACAT rank sum of 54. Legacy LEAP remains a reference here only; it is not an input to filtered ACAT.

| ACAT version | Datasets | Competitors per dataset | Rank sum |
|---|---:|---:|---:|
| Original raw ACAT | 13 | 28 | 54 |
| Filtered raw ACAT | 13 | 28 | 51 |

### Rank sums against the eligible individual algorithms

This leaderboard includes the **25 individual algorithms with eligible frozen results on all 13 datasets**, filtered raw ACAT, original raw ACAT and historical GCN + ACAT: 28 entries. All entries compete together on each dataset. It is a different comparison set from the fixed-reference table above, so its sums should not be compared directly with the old sum of 54.

**Lower summed rank is better.** Each dataset contributes once; exact AUPR ties share their occupied ranks and tied sums share an integer position. There is no mean-rank column. The two historical ensembles retain their original inputs and serve only as references.

| Position | Method | Datasets | Rank sum |
|---:|---|---:|---:|
| 1 | Filtered raw ACAT | 13 | 56 |
| 2 | Original raw ACAT | 13 | 62 |
| 3 | GENIE3_RF | 13 | 70 |
| 4 | GRNBOOST2 | 13 | 82 |
| 5 | GENIE3_ET | 13 | 104 |
| 6 | GCN + ACAT (historical) | 13 | 105 |
| 7 | TIGRESS_LITE | 13 | 125 |
| 8 | INFERELATOR | 13 | 161 |
| 9 | ANOVA | 13 | 163 |
| 10 | KBOOST | 13 | 165 |
| 11 | PEARSON | 13 | 179 |
| 12 | GENENET | 13 | 181 |
| 13 | PCACMI | 13 | 189 |
| 14 | MRNET | 13 | 190 |
| 15 | PORTIA | 13 | 194 |
| 16 | NARROMI | 13 | 195 |
| 17 | MRNETB | 13 | 196 |
| 18 | CMI2NI | 13 | 197 |
| 19 | CLR | 13 | 199 |
| 20 | WGCNA | 13 | 213 |
| 21 | ELASTICNET | 13 | 215 |
| 22 | PLSNET | 13 | 254 |
| 23 | ARACNE | 13 | 276.5 |
| 24 | PPCOR | 13 | 283 |
| 25 | BC3NET | 13 | 285 |
| 26 | RTPSTAR | 13 | 303 |
| 27 | C3NET | 13 | 306.5 |
| 28 | NONLINEARODES | 13 | 329 |

[Protocol, member lists, hashes, full scores and per-dataset ranks](../experiments/filtered_acat_2026-12/README.md). No GCN results or earlier benchmark scores were overwritten.

[Historical benchmark tables](BENCHMARK_RESULTS_2026-12.md) are retained separately.
