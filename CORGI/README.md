# CORGI

**CORGI — Cauchy-cOmbined Relational Graph Inference** — is a framework for inferring gene regulatory networks from gene-expression data. It brings together multiple inference approaches, including correlation, mutual information, regression and tree ensembles, to produce one ranked list of candidate gene connections. The registry contains **48 methods and variants**; each analysis uses a selected subset based on the available data, runtime requirements and supported implementations.

**Our recommended workflow is filtered raw ACAT.** Each eligible algorithm independently scores candidate gene pairs. CORGI converts those scores into within-algorithm ranks and combines the rank-derived values using **ACAT, a Cauchy-based combination**, with equal weight for each selected algorithm. The resulting network prioritizes edges using evidence from multiple methods. ACAT scores express relative support; they are not calibrated probabilities of regulation, and agreement among related algorithms is not independent biological confirmation.

Across the **13 DREAM4 and DREAM5 datasets** below, filtered raw ACAT has the lowest overall AUPR rank sum among the methods in this comparison, although it does not win every dataset. Known regulatory edges are reserved for benchmark evaluation, not algorithm selection or combination weights. **GCN reconstruction remains an optional comparison.** We also apply filtered raw ACAT to COVID-positive longitudinal expression data and Arabidopsis nitrogen-response data, analysing roots and shoots separately.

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

![AUPR rank sums across 13 datasets, lower is better: filtered raw ACAT 59, GENIE3-RF 75, GRNBoost2 87, filtered GCN + ACAT 105, Pearson 189, PORTIA 202, CLR 211, ARACNE 288.5.](docs/figures/benchmark_rank_sums.png)

Ranks are calculated against all **29 methods** in the published comparison on each of the same 13 datasets, then summed. The chart shows the eight methods above. **Filtered raw ACAT ranks first overall**, though it does not win every dataset.

**Combination choice:** retain equal-weight filtered raw ACAT. Giving algorithm families equal total weight reduced AUPR on 10 of the same 13 datasets; the eligible algorithms were identical in both versions. [Family-weighting comparison](experiments/family_acat_2026-12/TABLES.md)

The chart sums each method’s AUPR ranks across datasets; it does not combine edge ranks. A simple raw rank-sum/rank-average ensemble is implemented and was explored earlier, but is **not yet included in this matched, filtered 13-dataset table**.

No known regulatory edges were used for training, algorithm selection or tuning. These are previously examined development benchmarks: DREAM4 uses undirected pairs; DREAM5 uses directed TF→target pairs and scores only explicitly labelled pairs. ACAT outputs are rank-based scores, not calibrated significance probabilities.

[Full benchmark results](docs/BENCHMARK_RESULTS_2026-12.md) · [Evaluation protocol and saved results](experiments/filtered_gcn_acat_2026-12/README.md)

<!-- COVID_RESULTS_START -->
## COVID-positive network

Filtered raw ACAT combines **21 algorithms** on **1,682 genes** from COVID-positive day 0/3/7 samples. After study QC and averaging duplicate patient/day samples, this run uses **590 observations from 297 patients**. dynGENIE3 uses the 205 patients with repeated visits; the other methods use pooled expression. No GCN or known regulatory edges were used in this run.

**Method selection:** these are 21 fast, available methods from the 48-entry registry, selected before inference using runtime, dependency and input-format constraints. This was not an exhaustive run of all potentially compatible methods. Each selected algorithm has equal weight in ACAT; no family weighting or GCN is applied. The top-10 support counts below describe the frozen ACAT edges and do not determine the network ranking.

![Top 50 ranked COVID network predictions: 42 genes and 50 directed edges. Orange marks the top 10; gray marks ranks 11–50.](experiments/covid_positive_longitudinal_2026-12/published/top50_cytoscape.png)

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

[Top-10 support table](experiments/covid_positive_longitudinal_2026-12/published/top10_algorithm_support.csv) · [Per-algorithm ranks and scores](experiments/covid_positive_longitudinal_2026-12/published/top10_algorithm_ranks.csv) · [Top-50 edge list](experiments/covid_positive_longitudinal_2026-12/published/top50_edges.csv) · [Run protocol](experiments/covid_positive_longitudinal_2026-12/README.md)
<!-- COVID_RESULTS_END -->
<!-- ARABIDOPSIS_RESULTS_START -->
## Arabidopsis roots and shoots

![Combined root and shoot nitrogen-associated modules: shoots above, five shared genes centrally, roots below.](experiments/arabidopsis_nitrogen_2018/published/combined_nitrogen_module.png)

**Shared centre, different organ networks.** PGD3, PGD1, NIR1, RFNR2 and FD3 are shown once in the central green band beside the schematic plant’s shoot–root junction. Additional genes in the selected shoot module are above; those in the selected root module are below. Orange edges occur in the shoot ranking, blue in the root ranking, and green in both, within each frozen top 100. Double-headed arrows represent two reciprocal predictions with the same organ membership. All 15 root and 26 shoot predictions are retained (35 distinct directed edges, six shared). Gene placement is schematic and does not establish organ-exclusive expression, biochemical flow or direct regulation.

[PNG](experiments/arabidopsis_nitrogen_2018/published/combined_nitrogen_module.png) · [Editable vector SVG](experiments/arabidopsis_nitrogen_2018/published/combined_nitrogen_module.svg) · [PDF](experiments/arabidopsis_nitrogen_2018/published/combined_nitrogen_module.pdf) · [Exact edges and organ ranks](experiments/arabidopsis_nitrogen_2018/published/combined_nitrogen_module_edges.csv)


Support means a positive-scoring edge in each algorithm’s **top 10 ordered pairs**, including all ties at tenth position. A rank range gives the exact positions tied at that score. Undirected algorithms contribute mirrored scores; their support does not establish regulation or direction. No regulatory gold standard was read. Names are from the supplied DEG workbook; missing names retain the AT locus identifier.

### Roots

[Module PNG](experiments/arabidopsis_nitrogen_2018/published/roots/nitrogen_module_cytoscape.png) · [Editable module](experiments/arabidopsis_nitrogen_2018/published/roots/nitrogen_module_cytoscape.cyjs) · [Full top-100 PNG](experiments/arabidopsis_nitrogen_2018/published/roots/top100_cytoscape.png) · [Editable Cytoscape network](experiments/arabidopsis_nitrogen_2018/published/roots/top100_cytoscape.cyjs) · [Top-100 edge list](experiments/arabidopsis_nitrogen_2018/published/roots/top100_edges.csv)

All 21 methods completed; 2,681 genes, 57 samples. Frozen top-1,000 ACAT scores were reproduced from the saved member outputs.

| ACAT rank | Edge | ACAT score | Algorithms also ranking it in their top 10 (exact rank) | Count |
|---:|---|---:|---|---:|
| 1 | AT3G60750 → AT5G41670 | 5.9853 | ARACNE (1–2); C3NET (1–2); MRNET (1–2); MRNETB (1–2) | 4/21 |
| 2 | AT5G41670 → AT3G60750 | 5.9814 | ARACNE (1–2); C3NET (1–2); MRNET (1–2); MRNETB (1–2) | 4/21 |
| 3 | AT5G41670 → AT1G64190 | 5.9596 | ARACNE (7–8); C3NET (7–8); CMI2NI (3–4); INFERELATOR (7); MRNET (7–8); MRNETB (7–8); NARROMI (3); PCACMI (1–2); PEARSON (1–2) | 9/21 |
| 4 | AT1G64190 → AT5G41670 | 5.8856 | ARACNE (7–8); C3NET (7–8); CMI2NI (3–4); MRNET (7–8); MRNETB (7–8); PCACMI (1–2); PEARSON (1–2) | 7/21 |
| 5 | AT5G39890 → AT4G10270 | 5.8256 | CLR (1–2); ELASTICNET (5); GENIE3_ET (2); NARROMI (2) | 4/21 |
| 6 | AT5G05010 → AT4G34450 | 5.7717 | INFERELATOR (1–2); NARROMI (1) | 2/21 |
| 7 | AT2G41090 → AT1G80130 | 5.7606 | ELASTICNET (3); GENIE3_ET (10); NARROMI (5); TIGRESS_LITE (1) | 4/21 |
| 8 | AT5G41670 → NIR1 | 5.7217 | ARACNE (9–10); C3NET (9–10); CMI2NI (1–2); MRNET (9–10); MRNETB (9–10); PCACMI (5–6) | 6/21 |
| 9 | NIR1 → AT5G41670 | 5.7063 | ARACNE (9–10); C3NET (9–10); CMI2NI (1–2); MRNET (9–10); MRNETB (9–10); PCACMI (5–6) | 6/21 |
| 10 | WR3 → TRA2 | 5.6051 | ARACNE (3–4); C3NET (3–4); MRNET (3–4); MRNETB (3–4) | 4/21 |

#### Exact ranks across all algorithms

Columns refer to the ACAT edge ranks above. Bold indicates top-10 membership.

| Algorithm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANOVA | 165 | 129 | 312 | 191 | 29150 | 1293 | 365471 | 284 | 341 | 168 |
| ARACNE | **1–2** | **1–2** | **7–8** | **7–8** | 2147–2154 | 217–222 | 7113–7114 | **9–10** | **9–10** | **3–4** |
| C3NET | **1–2** | **1–2** | **7–8** | **7–8** | 1401–1404 | 191–196 | 3939–3940 | **9–10** | **9–10** | **3–4** |
| CLR | 85–86 | 85–86 | 103–104 | 103–104 | **1–2** | 1711–1712 | 23–24 | 107–108 | 107–108 | 71–72 |
| CMI2NI | 15–16 | 15–16 | **3–4** | **3–4** | 34297–34298 | 335–336 | 1668237–1668238 | **1–2** | **1–2** | 427–428 |
| DYNGENIE3 | 5748877 | 5337906 | 5519259 | 6779577 | 3849349 | 4404478 | 98953 | 668219 | 5828508 | 6851578 |
| ELASTICNET | 18865 | 15343 | 2878 | 2396 | **5** | 2902 | **3** | 4522 | 1941 | 8809 |
| GENIE3_ET | 643 | 1155 | 18572 | 103 | **2** | 36238 | **10** | 799 | 7052 | 697 |
| GENIE3_RF | 26945 | 3088 | 2571 | 8976 | 176 | 35787 | 4386 | 123 | 1650 | 1394 |
| GRNBOOST2 | 44572 | 182382 | 43797 | 390380 | 15608 | 17190 | 6587 | 32872 | 10908 | 156474 |
| INFERELATOR | 92867–7185080 | 278 | **7** | 277 | 142 | **1–2** | 1018 | 15 | 92867–7185080 | 472 |
| KBOOST | 3024 | 7440 | 3274 | 3021 | 5699 | 3240 | 6614 | 13797 | 3022 | 1171 |
| MRNET | **1–2** | **1–2** | **7–8** | **7–8** | 1399–1402 | 191–196 | 3945–3946 | **9–10** | **9–10** | **3–4** |
| MRNETB | **1–2** | **1–2** | **7–8** | **7–8** | 1171–1172 | 367–368 | 41159–41160 | **9–10** | **9–10** | **3–4** |
| NARROMI | 32 | 3106621–7185080 | **3** | 23 | **2** | **1** | **5** | 31 | 21 | 3106621–7185080 |
| PCACMI | 45–46 | 45–46 | **1–2** | **1–2** | 20845–20846 | 177–178 | 1401407–1401408 | **5–6** | **5–6** | 505–506 |
| PEARSON | 53–54 | 53–54 | **1–2** | **1–2** | 27601–27602 | 31–32 | 253709–253710 | 21–22 | 21–22 | 253–254 |
| PORTIA | 471 | 337 | 87 | 85 | 36 | 1224 | 160 | 74 | 52 | 1337 |
| PPCOR | 1389029–1389030 | 1389029–1389030 | 5897–5898 | 5897–5898 | 11473–11474 | 8727–8728 | 87483–87484 | 587–588 | 587–588 | 38995–38996 |
| TIGRESS_LITE | 7156–8164 | 4934–5597 | 4934–5597 | 2551–2884 | 20–24 | 36426–41928 | **1** | 3285–3732 | 1373–1528 | 13728–15695 |
| WGCNA | 1857–1858 | 1857–1858 | 113–114 | 113–114 | 20867–20868 | 49473–49474 | 581871–581872 | 11–12 | 11–12 | 11873–11874 |

[Support CSV](experiments/arabidopsis_nitrogen_2018/published/roots/top10_algorithm_support.csv) · [All exact ranks](experiments/arabidopsis_nitrogen_2018/published/roots/top10_algorithm_ranks.csv) · [Top 1,000 annotated edges](experiments/arabidopsis_nitrogen_2018/published/roots/top1000_annotated.csv) · [Runtime](experiments/arabidopsis_nitrogen_2018/published/roots/runtime.csv)

#### Root module: nitrogen assimilation and NADPH supply

**The root network contains a biologically coherent group connecting pentose-phosphate metabolism, electron transfer and nitrite reduction.** Among the seven genes below, the frozen top-100 network contains 15 directed predictions, including six of the top 10. PGD3–TKL1 occupies ranks 1–2, PGD3–PGD1 ranks 3–4, and PGD3–NIR1 ranks 8–9 (the two directions are counted separately). [Exact module edges](experiments/arabidopsis_nitrogen_2018/published/roots/nitrogen_module_edges.csv).

This module is included in the combined figure above, where edge colour identifies organ membership. In the separately linked Cytoscape view, orange marks overall ACAT ranks 1–10 and gray marks ranks 11–100. In both views, arrows are expression-derived predictions, not biochemical reaction arrows.

| Gene / locus | Established function relevant to this group |
| --- | --- |
| **PGD3 — AT5G41670** | 6-phosphogluconate dehydrogenase; produces NADPH in the oxidative pentose phosphate pathway. [PGD study](https://academic.oup.com/plphys/article/171/1/192/6114929) |
| **PGD1 — AT1G64190** | Another 6-phosphogluconate dehydrogenase isoform, linking the same pathway to reductant supply. [PGD study](https://academic.oup.com/plphys/article/171/1/192/6114929) |
| **TKL1 — AT3G60750** | Transketolase; rearranges sugar phosphates in the nonoxidative pentose phosphate pathway. It does not itself produce NADPH. [Annotation](https://www.uniprot.org/uniprotkb/F4JBY2/entry) |
| **RFNR2 — AT1G30510** | Root-type ferredoxin–NADP reductase, connecting NADPH and ferredoxin electron transfer. [Annotation](https://www.ncbi.nlm.nih.gov/gene/839930) |
| **FD3 — AT2G27510** | Ferredoxin 3, an electron carrier. [Annotation](https://www.ncbi.nlm.nih.gov/gene/817297) |
| **NIR1 — AT2G15620** | Ferredoxin-dependent nitrite reductase, which reduces nitrite to ammonium. [Annotation](https://www.ncbi.nlm.nih.gov/nuccore/AY142685) |
| **AT4G25835** | Annotated AAA-type ATPase / P-loop NTPase-family protein. Its connection to nitrogen assimilation in this subnetwork remains unresolved. [Annotation](https://ncbi.nlm.nih.gov/geoprofiles/55557427) |

**Biochemical context.** In nonphotosynthetic root plastids, NADPH from the oxidative pentose phosphate pathway can supply electrons through root-type ferredoxin reductase and ferredoxin to nitrite reductase. This connects carbon metabolism to the reduction of nitrite into ammonium. [Wang et al., 2000](https://pmc.ncbi.nlm.nih.gov/articles/PMC149118/).

```mermaid
flowchart LR
    PPP["Oxidative pentose phosphate pathway<br/>PGD1 / PGD3"] -->|"produces"| NADPH["NADPH"]
    NADPH -->|"root FNR: RFNR2"| FD["Reduced ferredoxin<br/>FD3"]
    FD -->|"electron donation to NIR1"| NIR["Nitrite → ammonium"]
```

*This schematic summarizes known biochemical roles; it is not an inferred regulatory path. PGD1/PGD3 act on 6-phosphogluconate, not directly on glucose-6-phosphate. TKL1 participates in associated nonoxidative sugar-phosphate rearrangements. The displayed inferred network does not contain every step of the schematic: RFNR2 → FD3 and FD3 → NIR1 are absent from its top 100 edges.*

Earlier Arabidopsis experiments reported coordinated nitrate responses involving nitrite reductase, ferredoxin/reductase and pentose-phosphate enzymes, supporting this functional interpretation. Thus, CORGI brings together genes with a plausible shared role in the root nitrogen response. This is a qualitative biological observation, not a measured improvement in regulatory-edge accuracy. [Wang et al., 2003](https://pmc.ncbi.nlm.nih.gov/articles/PMC166997/).

### Shoots

[Module PNG](experiments/arabidopsis_nitrogen_2018/published/shoots/nitrogen_module_cytoscape.png) · [Editable module](experiments/arabidopsis_nitrogen_2018/published/shoots/nitrogen_module_cytoscape.cyjs) · [Full top-100 PNG](experiments/arabidopsis_nitrogen_2018/published/shoots/top100_cytoscape.png) · [Editable Cytoscape network](experiments/arabidopsis_nitrogen_2018/published/shoots/top100_cytoscape.cyjs) · [Top-100 edge list](experiments/arabidopsis_nitrogen_2018/published/shoots/top100_edges.csv)

All 21 methods completed; 2,166 genes, 56 samples. Frozen top-1,000 ACAT scores were reproduced from the saved member outputs.

| ACAT rank | Edge | ACAT score | Algorithms also ranking it in their top 10 (exact rank) | Count |
|---:|---|---:|---|---:|
| 1 | HSP81-2 → HSP81-3 | 6.1071 | ARACNE (1–2); C3NET (1–2); CLR (5–6); ELASTICNET (1); INFERELATOR (1–2); MRNET (1–2); MRNETB (1–2); NARROMI (2); PPCOR (1–2) | 9/21 |
| 2 | HSP81-3 → HSP81-2 | 6.0536 | ARACNE (1–2); C3NET (1–2); CLR (5–6); ELASTICNET (2); INFERELATOR (1–2); MRNET (1–2); MRNETB (1–2); NARROMI (3); PPCOR (1–2) | 9/21 |
| 3 | RACK1B_AT → RACK1C_AT | 5.5721 | ARACNE (9–10); C3NET (9–10); INFERELATOR (5); MRNET (9–10); NARROMI (1) | 5/21 |
| 4 | AT2G07698 → AT2G07725 | 5.5024 | ELASTICNET (10); GENIE3_ET (6); GENIE3_RF (1) | 3/21 |
| 5 | PGY2 → AT1G33120 | 5.4679 | PORTIA (1); PPCOR (5–6) | 2/21 |
| 6 | AT5G41670 → UPM1 | 5.4569 | CMI2NI (1–2); PCACMI (3–4); PEARSON (3–4) | 3/21 |
| 7 | UPM1 → AT5G41670 | 5.4563 | CMI2NI (1–2); PCACMI (3–4); PEARSON (3–4) | 3/21 |
| 8 | AT1G70600 → AT3G49910 | 5.4514 | ARACNE (3–4); C3NET (3–4); MRNET (3–4); MRNETB (3–4) | 4/21 |
| 9 | AT5G41670 → MDH | 5.4487 | CMI2NI (3–4); PCACMI (1–2); PEARSON (5–6) | 3/21 |
| 10 | MDH → AT5G41670 | 5.4422 | CMI2NI (3–4); PCACMI (1–2); PEARSON (5–6) | 3/21 |

#### Exact ranks across all algorithms

Columns refer to the ACAT edge ranks above. Bold indicates top-10 membership.

| Algorithm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANOVA | 70749 | 151874 | 194932 | 71112 | 403736 | 3276 | 1702 | 178957 | 3171 | 1185 |
| ARACNE | **1–2** | **1–2** | **9–10** | 1281–1284 | 229–232 | 10065–4689390 | 10065–4689390 | **3–4** | 111–112 | 111–112 |
| C3NET | **1–2** | **1–2** | **9–10** | 815–816 | 201–202 | 3903–4689390 | 3903–4689390 | **3–4** | 103–104 | 103–104 |
| CLR | **5–6** | **5–6** | 135–136 | 17–18 | 645–646 | 10305–10306 | 10305–10306 | 397–398 | 3063–3064 | 3063–3064 |
| CMI2NI | 49–50 | 49–50 | 89–90 | 936277–936278 | 493–494 | **1–2** | **1–2** | 833–834 | **3–4** | **3–4** |
| DYNGENIE3 | 1163716 | 1404052 | 1151689 | 608933 | 4283356 | 3208010 | 4325007 | 3807784 | 4602627–4602628 | 4570734 |
| ELASTICNET | **1** | **2** | 7779 | **10** | 122 | 21893 | 34404 | 8432 | 12147 | 14709 |
| GENIE3_ET | 1105 | 2911 | 16554 | **6** | 14200 | 197 | 238 | 28187 | 4047 | 2950 |
| GENIE3_RF | 647 | 10282 | 34921 | **1** | 18285 | 22383 | 15404 | 3577 | 49349 | 24353 |
| GRNBOOST2 | 22293 | 64530 | 77673 | 1016 | 5914 | 485412 | 67800 | 36419 | 445156 | 3981 |
| INFERELATOR | **1–2** | **1–2** | **5** | 18 | 28 | 94 | 532 | 131 | 30 | 531 |
| KBOOST | 4976 | 2375 | 1622 | 5605 | 2941 | 13282 | 11228 | 3624 | 2981 | 1528 |
| MRNET | **1–2** | **1–2** | **9–10** | 801–802 | 199–200 | 26303–26304 | 26303–26304 | **3–4** | 101–102 | 101–102 |
| MRNETB | **1–2** | **1–2** | 11–12 | 473–474 | 131–132 | 1443–1444 | 1443–1444 | **3–4** | 141–142 | 141–142 |
| NARROMI | **2** | **3** | **1** | 1133 | 18 | 417509–4689390 | 417509–4689390 | 173 | 32 | 19 |
| PCACMI | 99–100 | 99–100 | 49–50 | 455525–455526 | 313–314 | **3–4** | **3–4** | 461–462 | **1–2** | **1–2** |
| PEARSON | 75–76 | 75–76 | 35–36 | 215951–215952 | 387–388 | **3–4** | **3–4** | 239–240 | **5–6** | **5–6** |
| PORTIA | 1027 | 897 | 977 | 128 | **1** | 37 | 29 | 13 | 44 | 80 |
| PPCOR | **1–2** | **1–2** | 3123–3124 | 74627–74628 | **5–6** | 169655–169656 | 169655–169656 | 45–46 | 102417–102418 | 102417–102418 |
| TIGRESS_LITE | 426–457 | 160–175 | 70445–82961 | 33–35 | 466–508 | 5120–6002 | 3777–4413 | 3240–3776 | 9975–11654 | 2151–2443 |
| WGCNA | 1831939–1831940 | 1831939–1831940 | 80689–80690 | 4325779–4325780 | 1852459–1852460 | 310775–310776 | 310775–310776 | 1345977–1345978 | 337469–337470 | 337469–337470 |

[Support CSV](experiments/arabidopsis_nitrogen_2018/published/shoots/top10_algorithm_support.csv) · [All exact ranks](experiments/arabidopsis_nitrogen_2018/published/shoots/top10_algorithm_ranks.csv) · [Top 1,000 annotated edges](experiments/arabidopsis_nitrogen_2018/published/shoots/top1000_annotated.csv) · [Runtime](experiments/arabidopsis_nitrogen_2018/published/shoots/runtime.csv)

#### Shoot module: nitrogen assimilation, cofactor synthesis and redox metabolism

**The selected shoot module contains 12 genes and 26 of the frozen top-100 predictions.** Four edges are in the overall top 10: PGD3 → UPM1 and its reverse (ranks 6 and 7), and PGD3 → MDH and its reverse (ranks 9 and 10). The shared nitrogen-associated genes are joined by proteins involved in cofactor synthesis and redox metabolism. [Exact module edges](experiments/arabidopsis_nitrogen_2018/published/shoots/nitrogen_module_edges.csv).

| Additional gene in the selected shoot module | Supported functional interpretation |
| --- | --- |
| **UPM1 — AT5G40850** | Uroporphyrinogen III methyltransferase, participating in siroheme biosynthesis. Siroheme is a cofactor for nitrite and sulfite reductases. UPM1 catalyses part of this pathway, rather than producing siroheme alone. [Experimental study](https://doi.org/10.1007/s12298-016-0363-1) |
| **MDH — AT3G47520** | Plastidial **NAD-dependent** malate dehydrogenase, implicated in plastid metabolism and chloroplast development. It is distinct from the NADP-dependent enzyme AT5G58330 associated with the light-regulated malate valve. [Experimental study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6139691/) |
| **G6PD3 — AT1G24280** | Plastidic glucose-6-phosphate dehydrogenase, contributing to NADPH production earlier in the oxidative pentose phosphate pathway than PGD1/PGD3; a lactonase step separates their reactions. [Annotation](https://www.ncbi.nlm.nih.gov/gene/839044) |
| **MDAR6 — AT1G63940** | Monodehydroascorbate reductase involved in ascorbate recycling, with chloroplast and mitochondrial localization evidence. This supports a redox-related interpretation, but the network does not measure antioxidant activity. [Protein annotation](https://www.ncbi.nlm.nih.gov/protein/NP_849840.1), [localization evidence](https://suba.live/factsheet/AT1G63940.1.html) |
| **ASR3 — AT2G33550** | Trihelix transcriptional repressor with an experimentally established role in immune-gene regulation. Its presence is a candidate link to transcriptional regulation, not evidence that it controls this nitrogen module. [Li et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4558661/) |
| **AT5G40470** | RNI-like superfamily protein; the biological meaning of its association with UPM1 remains unresolved. [Annotation](https://ncbi.nlm.nih.gov/geoprofiles/72645759) |
| **AT3G02910** | AIG2-like family protein; its association with UPM1 does not establish a specific stress or nitrogen-metabolism function. [Annotation](https://www.ncbi.nlm.nih.gov/gene/821189) |

The UPM1–PGD3 association is consistent with coordinated expression of cofactor-supply and reductant-supply machinery relevant to nitrite assimilation. MDH, G6PD3 and MDAR6 extend this functional context to plastid metabolism and redox processes. These are interpretations of gene functions and expression-derived associations; chlorophyll competition, metabolic flux, oxidative damage and growth–defense resource allocation were not measured by this analysis.

The source experiment followed a short nitrogen-supply response (KNO3 plus NH4NO3 versus KCl control). Consequently, these figures should not be described as demonstrating nitrogen-deficiency chlorosis or low-N photoprotection. [Varala et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6016767/).

#### What roots and shoots share

**Both selected modules contain PGD3, PGD1, NIR1, RFNR2 and FD3, but their wiring is not identical.** Three gene pairs are present in both directions in both top-100 networks:

| Predicted pair (both directions) | Root ACAT ranks | Shoot ACAT ranks |
| --- | --- | --- |
| PGD3 → PGD1 / PGD1 → PGD3 | 3 / 4 | 78 / 87 |
| PGD3 → NIR1 / NIR1 → PGD3 | 8 / 9 | 26 / 27 |
| PGD3 → FD3 / FD3 → PGD3 | 21 / 22 | 52 / 91 |

RFNR2 connects directly to PGD3 and NIR1 in the root top 100; in the selected shoot module it instead connects through G6PD3 and MDAR6. The shoot prediction involving ASR3 is **RFNR2 → ASR3 (rank 83)**, not ASR3 → RFNR2. It therefore does not identify ASR3 as an upstream driver of this module.

UPM1 and ASR3 also occur elsewhere in the full root top-100 network, so the extra nodes in the selected shoot module are **not necessarily shoot-specific genes**. The shared functional theme is coordinated nitrogen-assimilation and reductant-supply biology, with different highly ranked associations in the two organs. Different DEG candidate sets and post hoc selection of these modules prevent this comparison from establishing tissue-specific regulation or relative inference accuracy.

#### Why show these modules rather than every edge?

The combined main figure displays **selected modules within each organ’s frozen top 100**, retaining every edge between the listed module genes at that budget. It places the five shared genes centrally, shoot-module additions above and root-module additions below; the separate Cytoscape views remain downloadable. They were chosen after inspecting the networks and recognizing biological themes; they are illustrative examples, not an unbiased summary of the full rankings. The complete top-100 figures, editable networks and top-1,000 ranked edge tables remain linked for inspection.

| Display budget (ordered edges) | Root genes represented | Shoot genes represented |
| --- | --- | --- |
| Top 50 | 58 | 54 |
| Top 100 | 107 | 91 |
| Top 500 | 428 | 358 |

A larger display includes more predictions but does not establish more true interactions. Published studies use different rules: for example, EpiNet retained the top 10% and queried biological subnetworks, while an angiosperm GRN study examined subnetworks of increasing edge density. These are study-specific choices, not a universal 0.2 threshold. [EpiNet study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7918732/), [angiosperm GRN study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10321489/).

For CORGI, the exported ACAT scores are uncalibrated rank aggregates, not probabilities or correlations; a cutoff of 0.2 has no established biological interpretation. We retain the top-100 parent graphs for these illustrations. Top-50/top-100/top-500 comparisons can assess sensitivity to the display budget, but should not be used to choose whichever graph best matches a desired biological story.

### Interpretation limits

The two top-1,000 lists share 43 ordered edges. They have different DEG candidate universes; this is descriptive overlap, not a matched accuracy comparison.

ACAT scores are uncalibrated rank aggregates. These results measure agreement and expression-derived associations, not recovery of validated regulatory edges. AUPR/AUROC and claims of biological accuracy require separate independent evaluation.

**Agreement is not independent evidence.** ARACNE, C3NET, MRNET and MRNETB are related mutual-information methods. In this frozen run, ARACNE, MRNET and MRNETB use the same `minet` estimator (`spearman`, `disc="none"`) with different network-selection rules; C3NET uses its own mutual-information-based selection. Four agreeing methods therefore do not establish four independent confirmations. Repeated support from related methods can give a shared signal more influence in equal-weight ACAT; the support counts measure algorithm membership, not independent votes or biological confidence. The matching 1–2 ranks for the leading root pair reflect equal scores for its two mirrored directions. [Estimator documentation](https://bioconductor.org/packages/release/bioc/manuals/minet/man/minet.pdf)

**Co-expression can explain these connections.** Genes can respond together to nitrogen treatment, shared upstream regulators or other common influences without directly regulating one another. Symmetric association methods also contribute mirrored edges, so reciprocal arrows do not establish reciprocal regulation. This network does not demonstrate that NLP7 binds or controls these particular genes.

**Regulators were not restricted to transcription factors.** The root and shoot runs considered ordered pairs among their selected DEGs. A metabolic enzyme can therefore become a network hub without being a transcriptional regulator. TF annotation or TF-restricted inference would be a separate analysis; neither has been applied here.

**These are descriptive, selected examples.** The genes were already selected for differential expression, and this module was identified after viewing the network. Functional coherence is encouraging but is not an independent validation or a formal enrichment test. AT4G25835 cannot yet be assigned a nitrogen-metabolism role or dismissed as a stress bystander from these edges alone.
<!-- ARABIDOPSIS_RESULTS_END -->

## Use the raw ACAT combination

The API's GCN option is still enabled by default. Set `gcn=False` explicitly for raw ACAT:

```python
from corgi import run_algorithms, combine

networks = run_algorithms(
    "expression.csv", methods="steadystate", output_dir="inference"
)
edges = combine(networks, method="acat", gcn=False)
```

## Installation

CORGI runs 48 algorithms: 24 in Python, 19 in R, 5 MATLAB tools in containers
(optional). One conda environment holds Python and R together. Install on a
machine with internet; on a cluster, use a login node.

Replace the two placeholder paths with your own:

| Placeholder | What it is | Example |
|---|---|---|
| `/path/to/apps` | where the environment goes (~5 GB; not a small home directory) | `/usr/local/usrapps/<group>/<user>` |
| `/path/to/work` | where you clone the code and run jobs | `/share/<group>/<user>` |

```bash
# 1. Get the code
cd /path/to/work
git clone https://github.com/nirwan1265/GraphNeuralNetwork.git
cd GraphNeuralNetwork/CORGI

# 2. Conda, with downloads kept out of your home directory (home quotas are small)
module load conda                       # on a cluster; skip if conda is already on PATH
mkdir -p /path/to/apps/conda_pkgs /path/to/apps/pip_cache /path/to/work/tmp
conda config --add pkgs_dirs /path/to/apps/conda_pkgs
export PIP_CACHE_DIR=/path/to/apps/pip_cache
export TMPDIR=/path/to/work/tmp

# 3. The environment: Python 3.11, PyTorch (CPU), R 4.2 and the R packages on conda (~15-30 min)
conda env create -p /path/to/apps/corgi_env -f hpc/environment.yml
conda activate /path/to/apps/corgi_env

# 4. CORGI itself, the R packages that are not on conda, and two tools from GitHub
pip install -e ".[inference]"
Rscript hpc/install_r_extras.R          # ends with a table: every R package "ok" or "MISSING"
mkdir -p /path/to/apps/corgi_ext
git clone --depth 1 https://github.com/vahuynh/dynGENIE3 /path/to/apps/corgi_ext/dynGENIE3
git clone --depth 1 https://github.com/bagherilab/SWING   /path/to/apps/corgi_ext/SWING

# 5. Check
python -c "import corgi, torch, torch_geometric; print('ok', torch.__version__)"
corgi list | tail -3
```

**Every new session**, before using CORGI:

```bash
module load conda
conda activate /path/to/apps/corgi_env
export DYNGENIE3_PATH=/path/to/apps/corgi_ext/dynGENIE3/dynGENIE3_python   # time-series tools
export SWING_PATH=/path/to/apps/corgi_ext/SWING
```

**For the Slurm scripts** (`hpc/`), put the same paths in `hpc/config.sh` once:
`CORGI_ENV=/path/to/apps/corgi_env`, `CORGI_EXT=/path/to/apps/corgi_ext`, and
`CORGI_SIF_DIR` (only for the container tools). The jobs activate the
environment and set the two paths themselves. Then see [`hpc/README.md`](hpc/README.md).

Steps 3-4 are also what `bash hpc/setup.sh` does in one go, using the paths in
`hpc/config.sh`.

### Quick install (Python algorithms only)

No conda or R. The 24 Python algorithms and the R-GCN + ACAT combination work;
R algorithms are skipped with a note.

```bash
pip install -e ".[inference]"
```

`torch-geometric` must match your torch/CUDA build; see the
[official install guide](https://pytorch-geometric.readthedocs.io/en/latest/install/).

### What runs where

| Runtime | Count | Needs |
|---|---|---|
| Python | 24 | the conda env (or `pip install`) |
| R | 19 | the conda env + `hpc/install_r_extras.R` |
| Container (MATLAB) | 5 | Docker, or Apptainer on a cluster; optional (`--containers`) |

`corgi plan --all` reports which algorithms are runnable on the current machine.

### Troubleshooting

- **`post-link script failed for package bioconda::bioconductor-...`**: a
  bioconda data package could not download its data file (it is fetched from
  Bioconductor at install time). Remove the half-made environment
  (`rm -rf /path/to/apps/corgi_env`), take that package out of
  `hpc/environment.yml`, add it to `hpc/install_r_extras.R`, and create the
  environment again. (`grndata` is handled this way already.)
- **`MISSING` in the R table**: rerun `Rscript hpc/install_r_extras.R`. That
  algorithm is skipped until its package installs; everything else works.
- **Container tools without internet on the cluster**: see
  [`hpc/README.md`](hpc/README.md) (`save_docker_images.sh`).

## The model: a joint multi-relational graph autoencoder

The core of CORGI is a **graph autoencoder (GAE)**: it compresses every gene
into a short vector that summarises its position in the network, then rebuilds
the network from those vectors. Pairs of genes that the rebuilt network scores
highly but the input lacked are the model's predicted new edges.

**One model, many graphs.** Every inference algorithm gives its own graph over
the same genes. CORGI does not train one model per graph. It puts them all
into a single graph with one *edge type per algorithm* and trains one model on
it. Each gene gets **one** vector that has to explain every algorithm's graph at
once, so the model is forced to keep the structure the algorithms share - which
is where the new edges come from.

**Input graphs.** Each node is a gene. For each algorithm, edges are its own
strongest gene-gene pairs (top 10% of pairs, ranked within that algorithm, so
algorithms on different score scales get graphs of the same size). Every gene
starts with a one-hot identity vector as its feature, so the model learns from
network structure alone.

**Encoder.** Two relational graph convolution layers (R-GCN). In each one,
every gene updates its vector from its neighbours, with separate weights for
each edge type. Those weights are built from 8 shared *bases*, so the edge
types share parameters instead of each learning in isolation.

| Layer | Size | Extras |
|---|---|---|
| RGCNConv 1 | n genes -> 32 | ReLU, dropout |
| RGCNConv 2 | 32 -> 16 | - |

**Embeddings.** The encoder's output is a 16-number vector `z` for every gene.

**Decoder.** One DistMult decoder per algorithm scores every gene pair:
`s_r(i, j) = sigma(sum_k z_ik * R_rk * z_jk)`, where `R_r` is a learned 16-number
vector for algorithm `r`. The gene vectors are shared; `R_r` captures how
algorithm `r` reads them.

**Training.** For every algorithm, its edges are positives and an equal number
of randomly drawn gene pairs (redrawn each epoch) are negatives; binary
cross-entropy, averaged over algorithms. Adam, learning rate 0.01, 300 epochs,
3 random seeds averaged. Do not train longer or widen the embedding: both lower
the training loss and lower accuracy, because a model that can rebuild every
graph exactly has memorised them instead of keeping what they share.

**Output (default, `combine="acat"`).** Every algorithm contributes two
members: its raw scores and the model's reconstruction of it. Each member's
scores are turned into rank p-values and combined with ACAT (the Cauchy
combination test, Liu & Xie 2020), equal weights, no gold standard. The output
is -log10 of the combined p-value for every gene pair (rank-based, not a
calibrated test); a cutoff is applied only if a binary network is needed.

Why this default: of 12 combinations tested (raw / reconstruction / both /
merged x vote / rank-average / ACAT) none was best on every benchmark. This
one was never below 92% of the best:

| AUPR | DREAM4 ts100 (tuning set; mean of 5) | DREAM5 *E. coli* | DREAM5 network 1 |
|---|---|---|---|
| **raw + reconstruction, ACAT (default)** | 0.161 | 0.108 | 0.290 |
| previous default (`combine="blend"`) | 0.172 | 0.088 | 0.269 |
| best of the 12 on that benchmark | 0.172 | 0.117 | 0.309 |
| PORTIA alone | 0.102 | 0.122 | 0.372 |

`combine="blend"` (the previous default: agreement-weighted reconstructions
blended 50/50 by rank with the raw rank-average) is still best on small
networks such as DREAM4.

**On DREAM4 ts100 (tuning set)** (5 networks of 100 genes, 23 algorithms):

| | AUPR | AUROC |
|---|---|---|
| Rank-average of raw scores, no model | 0.149 | 0.719 |
| One GCN autoencoder per algorithm (previous model) | 0.158 | 0.701 |
| **Joint model (default)** | **0.171** | **0.722** |

The joint model beat the per-algorithm model on all five networks. The December
2026 protocol treats this entire family as the tuning set; these results are
not independent validation. The previous model is still available as
`model="separate"`; its 3-layer GCN encoder and bilinear + distance decoders
are documented in `corgi/models/`.

```python
CORGI()                                   # joint model, ACAT combination
CORGI(combine="blend")                    # previous default, best on DREAM4
CORGI(model="separate", combine="blend", fusion_weights="flat", input_blend=0)   # original
```

See [`docs/REJECTED.md`](docs/REJECTED.md) for every alternative that was
tested and did worse.

---

## Python: one call, or three steps

```python
import corgi

# X: n genes x m samples (numpy array, or DataFrame with gene ids as the index)
edges = corgi.infer_grn(X, genes=gene_ids, regulators=tf_ids)   # everything in one call

# ... or step by step
nets  = corgi.run_algorithms(X, genes=gene_ids, regulators=tf_ids, methods="all")
#       {algorithm: genes x genes DataFrame}; methods="GENIE3_ET,CLR" for some
recs  = corgi.reconstruct(nets, regulators=tf_ids)       # the R-GCN: {algorithm: reconstructed matrix}
final = corgi.combine(nets, gcn=True, regulators=tf_ids) # ACAT over raw + R-GCN matrices
```

`combine()` takes any networks: CORGI's, a cluster run's (`corgi.combine("results/x/lists")`,
a folder of `GRN_<name>.csv`), or other tools' matrices or edge lists.

| `combine(...)` | Members combined |
|---|---|
| `gcn=True` (default) | each network's raw scores **and** its R-GCN reconstruction (trains the R-GCN) |
| `gcn=False` | the given matrices only - any matrices work, no model |
| `reconstructions=recs` | raw + reconstructions you already have from `reconstruct()` |

`method="acat"` (default), `"rank_average"` or `"vote"`. Returns a ranked edge
list (regulator, target, score, rank), or a genes x genes matrix with
`as_matrix=True`.

**Reproducibility.** The R-GCN starts from random weights, so it is trained
`iterations` times (seeds 0, 1, 2, ...) and averaged. With the same seed the
result repeats exactly, and the order the algorithms are listed in does not
matter. Default 3 trainings; `iterations=10` is steadier (AUPR spread across
seed sets 0.007 vs 0.011 on a DREAM4 network) and is what the HPC scripts use.

## Choosing algorithms (command line)

```bash
corgi run expr.csv --all                  # every algorithm that fits the data (default)
corgi run expr.csv --steady-state         # the 33 expression-only algorithms
corgi run expr.csv --timeseries-only --time-series ts.csv    # the 9 time-series ones
corgi run expr.csv -a GENIE3_ET,CLR,PCACMI                   # individual algorithms
corgi run expr.csv --steady-state -a SWING --time-series ts.csv   # mix groups and names
corgi run expr.csv --all --skip-slow      # leave out slow ones (TIGRESS, BNLEARN, ...)
corgi run expr.csv --all --containers     # add the 5 MATLAB container tools
corgi list                                # every algorithm, its group and parameters
```

## Run every algorithm on a Slurm cluster

[`hpc/`](hpc/README.md) runs each algorithm as its own Slurm job, then the
R-GCN + ACAT combination, then scoring. It includes a tested conda
environment (Python + R) and DREAM4 / DREAM5 benchmark preparation.

```bash
bash hpc/setup.sh                       # once, login node
                                        # 18 DREAM4/DREAM5 datasets are in benchmarks/
sbatch hpc/check.sh                     # smoke test on DREAM4 network 1
bash hpc/submit_all.sh                  # one job per algorithm per dataset (+ its GCN)
bash hpc/combine_all.sh                 # afterwards: ACAT + AUPR table
cat results/summary.csv
```

## Usage

```python
model = CORGI(
    methods=["GENIE3_RF", "GENIE3_ET", "CLR", "ARACNE", "MRNET", "PPCOR"],
    top_x=0.10,
    epochs=300,
)

print(model.plan())          # what will run, and whether it can

model.infer("expression.csv", skip_failures=True)
scores = model.fit_predict()

model.save()                 # fused network
model.save_matrices()        # per-algorithm weight matrices
# Score frozen outputs separately; biological labels never enter corgi/.
```

Everything at once:

```python
model = CORGI(all_methods=True)
```

Already have inferred networks? Skip inference entirely:

```python
model.load("path/to/lists", expression_file="expression.csv")
model.fit_predict()
```

CLI:

```bash
corgi list                    # the algorithm catalogue
corgi plan --all              # what can run here
corgi run expression.csv --all -c config.yaml
```

Two ways to combine the algorithms:

| `--model` | What it does | Where it has been best |
|---|---|---|
| `joint` (default) | one relational GCN over every algorithm's top edges; raw scores and reconstructions combined by ACAT (`--combine acat`, default) or the previous 50/50 blend (`--combine blend`) | ACAT: never below 92% of the best combination on DREAM4, *E. coli*, DREAM5 network 1. Blend: DREAM4 ts100 tuning set 0.172 AUPR |
| `vote` | each algorithm votes for its top `--vote-depth` x #genes pairs; no training | DREAM5 E. coli: 0.105 AUPR (joint model 0.087) |

Both are label-free: no known regulatory edges are used.

### Parameters

Algorithm parameters are flat and namespaced by the originating **package**:

```python
CORGI(
    methods=["GENIE3_ET", "ARACNE", "BNLEARN"],
    genie3_ntrees=1000,          # -> tree ensemble size
    minet_estimator="pearson",   # -> shared by ARACNE/CLR/MRNET/MRNETB
    bnlearn_algorithm="tabu",
    top_x=0.10,                  # unprefixed -> pipeline config
)
```

Everything is validated before any algorithm runs, so a typo or out-of-range
value fails immediately rather than being silently ignored.
`model.describe_params()` lists every tunable for your selection.

---

## Input formats

**Expression** — genes × samples CSV, gene ids in column 1, sample ids in the
header. Each algorithm declares the orientation its library expects and the
wrapper transposes as needed.

**Time series** — first column `time`, remaining columns genes. A time value
that does not increase marks the start of a new experiment. Required by
DYNGENIE3, NETWORKBMA, SCANBMA, G1DBN, TDARACNE, SWING, JUMP3 and GRNVBEM,
which model expression *change* and cannot run on steady-state data:

```python
model.infer("expression.csv", time_series="timeseries.csv")
```

DREAM4 users: `corgi.data.dream4.to_time_series()` converts the standard
`*_exp.csv` layout.

**Knockout experiments** — one row per single-gene knockout, genes as
columns; either DREAM layout (row k = knockout of gene k) or a first column
`knockout` naming the gene. Kept separate from the expression file so the
algorithms that use them know which gene was knocked out. Required by
KO_ZSCORE (null-mutant Z-score), used by PORTIA:

```python
model = CORGI(methods=["PORTIA", "KO_ZSCORE", ...])
model.infer("expression.csv", knockouts="knockouts.tsv")
```

DREAM4 users: `corgi.data.dream4.prepare_insilico(folder)` turns an
*In Silico Size 100* download into `expression.csv` (wild type, knockdowns,
time points), `timeseries.csv` and `knockouts.tsv`.

**Gold standard** — genes × genes matrix or 3-column edge list. Auto-detected.

**Edge lists** — headerless `source,target,confidence` with *continuous*
scores. The loader rejects files whose confidence column has ≤2 distinct
values, since a pre-binarised file silently invalidates any threshold work
downstream.

---

## Adding an algorithm

One entry in `corgi/registry.py`. Nothing else changes:

```python
register(AlgorithmSpec(
    name="MYMETHOD",
    runtime=Runtime.PYTHON,
    script="python/MYMETHOD.py",
    library="mypackage",
    install="pip install mypackage",
    orientation=Orientation.GENES_ROWS,
    family="regression",
    param_prefix="mymethod",
    params={"ntrees": ParamSpec("ntrees", 500, int, minimum=1)},
    vendored=False,
))
```

The wrapper must write `GRN_MYMETHOD.csv` — headerless, 3 columns, continuous
scores — into the output folder given as its second argument.

---

## Notes on results

CORGI is an *ensemble* method, and ensemble size is not monotonic: below
roughly eight algorithms the fusion degrades, because near-identical inputs
give the model nothing to triangulate. Running three related algorithms and
concluding the method underperforms is a common mistake. Use a spread of
families.

Report AUROC and AUPR on the continuous output, before any cutoff.

---

## Future work: transcription factor (TF) information

For datasets that come with a TF list — the DREAM5 networks do — every true
regulatory edge starts at a TF. In DREAM5 *E. coli* (network 3), 334 of 4,511
genes are TFs and all 141 regulators in the gold standard are on the list, which
shrinks the candidate pairs from ~20 million to ~1.5 million. That makes the TF
list a hard constraint worth using at two levels.

### Level 1 — in each algorithm

- **Natively supports a regulator list:** GENIE3 / GENIE3_ET / GRNBOOST2 (our
  code), DYNGENIE3, TIGRESS, INFERELATOR, plus our ELASTICNET, PLSNET and
  NONLINEARODES — easy, just restrict the predictors. KBOOST and SWING may
  support it; to be checked.
- **No concept of a regulator** (ARACNE, CLR, MRNET, PEARSON, WGCNA, PIDC,
  PUC): these are symmetric, so just keep the TF → gene rows afterwards.

### Level 2 — in the GCN

Three options, ranked by how easy they are to explain:

1. **Constrain training and output to TF → gene pairs.** Right now negative
   sampling draws random pairs, most of which are gene → gene pairs that are
   trivially false in DREAM5 — so the model learns from easy, uninformative
   negatives. Drawing negatives only from TF → gene pairs makes the training
   objective match the actual task. This is the most promising option, and it
   is a one-sentence explanation in a methods section.
2. **Directionality comes for free.** The GCN graph is undirected, which is a
   known weakness. With a TF list, any edge between a TF and a non-TF must point
   from the TF. Only TF ↔ TF pairs stay ambiguous.
3. **A TF flag as a node feature.** The model learns *something* about TFs, but
   it is hard to say what. Keep as an ablation only.

**Planned test:** a 2×2 ablation on DREAM5 — TF information at inference
(yes / no) × in the GCN (yes / no) — to show where the gain comes from. Planned
API: `CORGI(methods=[...], regulators="transcription_factors.tsv")`.
Use the TF *list* only; feeding known edges (e.g. from RegulonDB) into the model
would leak the answer into the evaluation.

---

## Attribution

Several R wrappers are adapted from
[GENECI](https://github.com/AdrianSeguraOrtiz/GENECI) (MIT, © 2022 Adrián
Segura Ortiz), and the Docker images for the MATLAB and Julia algorithms are
GENECI's. Algorithm implementations themselves are installed from their own
upstream sources under their own licenses and are **not** redistributed here.
See `THIRD_PARTY_NOTICES.md`, and cite the original algorithm papers for
whichever methods you use.

## License

MIT — see `LICENSE`.
