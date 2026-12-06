# CORGI

Gene regulatory network inference by combining multiple algorithms. **Our best overall result is filtered raw ACAT**, which combines algorithm rankings after filtering methods for the input data type. GCN reconstruction remains an optional comparison.

## Results

**Each cell is AUPR / AUROC. Higher is better for both.** Bold marks the best shown value for each metric in that dataset, including ties, using unrounded scores. All 13 datasets are shown individually; no dataset averages.

| Dataset | Filtered raw ACAT (ours) | Filtered GCN + ACAT (ours) | GENIE3-RF | GRNBoost2 | PORTIA | CLR | ARACNE | Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DREAM4 MF100 · 1 | 0.2296 / 0.7436 | 0.2168 / 0.7431 | **0.2541** / **0.7545** | 0.2455 / 0.7345 | 0.2039 / 0.7065 | 0.2149 / 0.6865 | 0.1752 / 0.6119 | 0.1961 / 0.7379 |
| DREAM4 MF100 · 2 | 0.2667 / **0.7073** | 0.2472 / 0.6581 | 0.2709 / 0.6909 | 0.2398 / 0.6738 | 0.2136 / 0.6737 | 0.1987 / 0.6898 | 0.1553 / 0.5724 | **0.2724** / 0.7007 |
| DREAM4 MF100 · 3 | 0.3817 / **0.7555** | 0.3373 / 0.7459 | **0.3858** / 0.7505 | 0.3818 / 0.7544 | 0.3381 / 0.7474 | 0.3327 / 0.7322 | 0.3363 / 0.6672 | 0.3420 / 0.7494 |
| DREAM4 MF100 · 4 | **0.3484** / 0.7472 | 0.3319 / 0.7445 | 0.3428 / **0.7597** | 0.3460 / 0.7569 | 0.3380 / 0.7497 | 0.3311 / 0.7153 | 0.2796 / 0.6439 | 0.3045 / 0.7408 |
| DREAM4 MF100 · 5 | 0.3361 / **0.7627** | 0.3023 / 0.7434 | **0.3392** / 0.7580 | 0.3209 / 0.7515 | 0.2288 / 0.7008 | 0.3221 / 0.7311 | 0.3055 / 0.6537 | 0.2155 / 0.7475 |
| DREAM4 TS10 · 1 | 0.6581 / 0.7601 | **0.6962** / **0.8182** | 0.6543 / **0.8182** | 0.6370 / 0.8157 | 0.3782 / 0.5934 | 0.5320 / 0.6035 | 0.4944 / 0.5934 | 0.5358 / 0.6313 |
| DREAM4 TS10 · 2 | 0.5242 / **0.7299** | 0.5249 / 0.7193 | 0.4891 / 0.6872 | 0.4568 / 0.6791 | 0.3518 / 0.4947 | 0.4035 / 0.6136 | 0.3414 / 0.5053 | **0.5393** / 0.7273 |
| DREAM4 TS10 · 3 | 0.5769 / **0.7696** | 0.5859 / 0.7488 | 0.5625 / 0.6959 | **0.5947** / 0.6982 | 0.4828 / 0.5622 | 0.4773 / 0.6463 | 0.4817 / 0.5933 | 0.5381 / 0.6889 |
| DREAM4 TS10 · 4 | **0.5224** / 0.7727 | 0.4744 / 0.7323 | 0.4994 / **0.7904** | 0.4902 / **0.7904** | 0.4161 / 0.6288 | 0.4104 / 0.6818 | 0.4334 / 0.6566 | 0.4525 / 0.6540 |
| DREAM4 TS10 · 5 | **0.8368** / 0.8904 | 0.8184 / 0.8824 | 0.7964 / **0.9144** | 0.7683 / 0.8984 | 0.3586 / 0.6524 | 0.6827 / 0.7674 | 0.5412 / 0.7246 | 0.6945 / 0.8102 |
| DREAM5 simulated | 0.2775 / 0.8093 | 0.2654 / **0.8348** | 0.2901 / 0.8307 | 0.3289 / 0.8301 | **0.3716** / 0.8102 | 0.2221 / 0.7402 | 0.0957 / 0.5538 | 0.1893 / 0.7646 |
| DREAM5 E. coli | 0.1076 / 0.6632 | 0.0962 / 0.6514 | 0.0992 / **0.6900** | 0.1049 / 0.6809 | **0.1219** / 0.6463 | 0.0603 / 0.5892 | 0.0283 / 0.5131 | 0.0671 / 0.6134 |
| DREAM5 yeast | 0.0252 / **0.5646** | 0.0243 / 0.5442 | 0.0225 / 0.5442 | 0.0224 / 0.5460 | **0.0294** / 0.5561 | 0.0211 / 0.5211 | 0.0175 / 0.5005 | 0.0204 / 0.5315 |

MF100 = DREAM4 multifactorial, 100 genes; TS10 = DREAM4 time series, 10 genes. AUPR is average precision. Both CORGI variants use the same eligible algorithms on each dataset.

## Overall ranks — lower is better

![AUPR rank sums across 13 datasets, lower is better: filtered raw ACAT 59, GENIE3-RF 75, GRNBoost2 87, filtered GCN + ACAT 105, Pearson 189, PORTIA 202, CLR 211, ARACNE 288.5.](CORGI/docs/figures/benchmark_rank_sums.png)

Ranks are calculated against all **29 methods** in the published comparison on each of the same 13 datasets, then summed. The chart shows the eight methods above. **Filtered raw ACAT ranks first overall**, though it does not win every dataset.

No known regulatory edges were used for training, algorithm selection or tuning. These are previously examined development benchmarks: DREAM4 uses undirected pairs; DREAM5 uses directed TF→target pairs and scores only explicitly labelled pairs. ACAT outputs are rank-based scores, not calibrated significance probabilities.

[Full benchmark results](CORGI/docs/BENCHMARK_RESULTS_2026-12.md) · [Evaluation protocol and saved results](CORGI/experiments/filtered_gcn_acat_2026-12/README.md)

<!-- COVID_RESULTS_START -->
## COVID-positive network

Filtered raw ACAT combines **21 algorithms** on **1,682 genes** from COVID-positive day 0/3/7 samples. After study QC and averaging duplicate patient/day samples, this run uses **590 observations from 297 patients**. dynGENIE3 uses the 205 patients with repeated visits; the other methods use pooled expression. No GCN or known regulatory edges were used in this run.

![Top 50 ranked COVID network predictions: 42 genes and 50 directed edges. Orange marks the top 10; gray marks ranks 11–50.](CORGI/experiments/covid_positive_longitudinal_2026-12/published/top50_cytoscape.png)

**Top 50 predictions, involving 42 genes.** Orange arrows are the top 10; gray arrows are ranks 11–50. Arrows show predicted orientation, not confirmed regulation.

### Top 10 edges and algorithm support

**Support means the edge is in an algorithm’s top 10 ordered non-self pairs with a positive score. All ties at the tenth position are included, so a tied list can contain more than 10 edges.** Ranks are calculated within each algorithm, not from ACAT. A range such as 1–2 gives the exact positions occupied by equal scores; no arbitrary ordering is imposed within ties. Undirected methods contribute the same association in both directions, so their support does not establish direction. Counts are out of all 21 methods, including correlated methods.

| ACAT rank | Predicted edge | ACAT score | Algorithms with this edge in their top 10 (rank) | Total |
|---:|---|---:|---|---:|
| 1 | IGLL5 → IGLC1 | 6.0470 | ARACNE (1–2), C3NET (1–2), CLR (3–4), CMI2NI (9–10), DYNGENIE3 (7), ELASTICNET (1), GENIE3_ET (2), GENIE3_RF (2), GRNBOOST2 (10), INFERELATOR (1), MRNET (1–2), MRNETB (1–2), NARROMI (2), PCACMI (7–8), PEARSON (3–4), PORTIA (1) | **16/21** |
| 2 | IGLC1 → IGLL5 | 5.8518 | ARACNE (1–2), C3NET (1–2), CLR (3–4), CMI2NI (9–10), DYNGENIE3 (6), ELASTICNET (5), GENIE3_ET (7), INFERELATOR (3), MRNET (1–2), MRNETB (1–2), NARROMI (3), PCACMI (7–8), PEARSON (3–4), PORTIA (2) | **14/21** |
| 3 | C1QC → C1QB | 5.7391 | CLR (1–2), DYNGENIE3 (1), GENIE3_ET (1), GENIE3_RF (4), GRNBOOST2 (1) | **5/21** |
| 4 | C1QB → C1QC | 5.6429 | CLR (1–2), DYNGENIE3 (5), ELASTICNET (6), GENIE3_ET (3), GENIE3_RF (1), GRNBOOST2 (2), INFERELATOR (6), TIGRESS_LITE (5) | **8/21** |
| 5 | OAS3 → OAS2 | 5.6114 | ANOVA (2), ARACNE (5–6), C3NET (5–6), CMI2NI (3–4), MRNET (5–6), MRNETB (5–6), PCACMI (1–2), PEARSON (1–2) | **8/21** |
| 6 | OAS2 → OAS3 | 5.5450 | ANOVA (7), ARACNE (5–6), C3NET (5–6), CMI2NI (3–4), MRNET (5–6), MRNETB (5–6), PCACMI (1–2), PEARSON (1–2) | **8/21** |
| 7 | IFIT3 → RSAD2 | 5.5395 | ANOVA (6), ARACNE (3–4), C3NET (3–4), CMI2NI (1–2), INFERELATOR (10), MRNET (3–4), MRNETB (3–4), PCACMI (3–4) | **8/21** |
| 8 | RSAD2 → CMPK2 | 5.5319 | ANOVA (1), ARACNE (7–8), C3NET (7–8), INFERELATOR (2), MRNET (7–8), MRNETB (7–8), PEARSON (5–6) | **7/21** |
| 9 | RSAD2 → IFIT3 | 5.5148 | ARACNE (3–4), C3NET (3–4), CMI2NI (1–2), INFERELATOR (9), MRNET (3–4), MRNETB (3–4), PCACMI (3–4) | **7/21** |
| 10 | AC136475.9 → AC136475.5 | 5.3936 | DYNGENIE3 (9), ELASTICNET (2), GENIE3_ET (5), GENIE3_RF (5), INFERELATOR (4), NARROMI (6), PPCOR (3–4) | **7/21** |

### Exact ranks in every algorithm

Columns refer to the ACAT edge numbers above. Lower ranks are better. Bold marks top-10 support, including boundary ties. A tied range is the first through last position for that score; average ranks are also saved in the CSV.

| Algorithm | Edge 1 | Edge 2 | Edge 3 | Edge 4 | Edge 5 | Edge 6 | Edge 7 | Edge 8 | Edge 9 | Edge 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANOVA | 392 | 87 | 4961 | 4137 | **2** | **7** | **6** | **1** | 16 | 608 |
| ARACNE | **1–2** | **1–2** | 467–468 | 467–468 | **5–6** | **5–6** | **3–4** | **7–8** | **3–4** | 95–96 |
| C3NET | **1–2** | **1–2** | 339–340 | 339–340 | **5–6** | **5–6** | **3–4** | **7–8** | **3–4** | 81–82 |
| CLR | **3–4** | **3–4** | **1–2** | **1–2** | 923–924 | 923–924 | 1067–1068 | 885–886 | 1067–1068 | 115–116 |
| CMI2NI | **9–10** | **9–10** | 7003–7004 | 7003–7004 | **3–4** | **3–4** | **1–2** | 19–20 | **1–2** | 605–606 |
| DYNGENIE3 | **7** | **6** | **1** | **5** | 2646 | 9543 | 838 | 16 | 2267 | **9** |
| ELASTICNET | **1** | **5** | 20 | **6** | 801 | 798 | 239 | 228 | 259 | **2** |
| GENIE3_ET | **2** | **7** | **1** | **3** | 1069 | 565 | 3132 | 300 | 351 | **5** |
| GENIE3_RF | **2** | 14 | **4** | **1** | 81 | 444 | 990 | 196 | 3129 | **5** |
| GRNBOOST2 | **10** | 52 | **1** | **2** | 6693 | 405 | 103 | 4041 | 750 | 68 |
| INFERELATOR | **1** | **3** | 24 | **6** | 13 | 1137 | **10** | **2** | **9** | **4** |
| KBOOST | 5501 | 4265 | 4568 | 5743 | 758–766 | 1427–1432 | 2413–2416 | 3186–3188 | 1887–1890 | 5894 |
| MRNET | **1–2** | **1–2** | 339–340 | 339–340 | **5–6** | **5–6** | **3–4** | **7–8** | **3–4** | 81–82 |
| MRNETB | **1–2** | **1–2** | 1529–1530 | 1529–1530 | **5–6** | **5–6** | **3–4** | **7–8** | **3–4** | 147–148 |
| NARROMI | **2** | **3** | 39 | 60 | 14 | 12 | 11 | 13 | 22 | **6** |
| PCACMI | **7–8** | **7–8** | 4511–4512 | 4511–4512 | **1–2** | **1–2** | **3–4** | 11–12 | **3–4** | 419–420 |
| PEARSON | **3–4** | **3–4** | 3045–3046 | 3045–3046 | **1–2** | **1–2** | 11–12 | **5–6** | 11–12 | 277–278 |
| PORTIA | **1** | **2** | 751 | 290 | 62 | 65 | 116 | 68 | 81 | 23 |
| PPCOR | 2004199–2004200 | 2004199–2004200 | 1185–1186 | 1185–1186 | 1206123–1206124 | 1206123–1206124 | 965593–965594 | 1553493–1553494 | 965593–965594 | **3–4** |
| TIGRESS_LITE | 22 | 59 | 37–38 | **5** | 2425–2623 | 3814–4112 | 9514–10291 | 3062–3296 | 4129–4424 | 148–150 |
| WGCNA | 131–132 | 131–132 | 10797–10798 | 10797–10798 | 153–154 | 153–154 | 159–160 | 181–182 | 159–160 | 276701–276702 |

ACAT scores are uncalibrated rank-based scores. These networks are exploratory predictions within the preselected upregulated gene set; no COVID regulatory gold standard was used, and no COVID AUPR/AUROC or validated-edge claim is made.

[Top-10 support table](CORGI/experiments/covid_positive_longitudinal_2026-12/published/top10_algorithm_support.csv) · [Per-algorithm ranks and scores](CORGI/experiments/covid_positive_longitudinal_2026-12/published/top10_algorithm_ranks.csv) · [Top-50 edge list](CORGI/experiments/covid_positive_longitudinal_2026-12/published/top50_edges.csv) · [Run protocol](CORGI/experiments/covid_positive_longitudinal_2026-12/README.md)
<!-- COVID_RESULTS_END -->
[Installation and usage](CORGI/README.md#installation) · [Data-type filtering](CORGI/docs/DATA_TYPE_SELECTION.md)
