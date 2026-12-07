<!-- COVID_RESULTS_START -->
## COVID-positive network

Filtered raw ACAT combines **21 algorithms** on **1,682 genes** from COVID-positive day 0/3/7 samples. After study QC and averaging duplicate patient/day samples, this run uses **590 observations from 297 patients**. dynGENIE3 uses the 205 patients with repeated visits; the other methods use pooled expression. No GCN or known regulatory edges were used in this run.

**Method selection:** these are 21 fast, available methods from the 48-entry registry, selected before inference using runtime, dependency and input-format constraints. This was not an exhaustive run of all potentially compatible methods. Each selected algorithm has equal weight in ACAT; no family weighting or GCN is applied. The top-10 support counts below describe the frozen ACAT edges and do not determine the network ranking.

![Top 50 ranked COVID network predictions: 42 genes and 50 directed edges. Orange marks the top 10; gray marks ranks 11–50.](top50_cytoscape.png)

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

[Top-10 support table](top10_algorithm_support.csv) · [Per-algorithm ranks and scores](top10_algorithm_ranks.csv) · [Top-50 edge list](top50_edges.csv) · [Run protocol](../README.md)
<!-- COVID_RESULTS_END -->
