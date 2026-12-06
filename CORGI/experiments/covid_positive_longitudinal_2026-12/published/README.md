<!-- COVID_RESULTS_START -->
## COVID-positive network

Filtered raw ACAT combines **21 algorithms** on **1,682 genes** from COVID-positive day 0/3/7 samples. After study QC and averaging duplicate patient/day samples, this run uses **590 observations from 297 patients**. dynGENIE3 uses the 205 patients with repeated visits; the other methods use pooled expression. No GCN or known regulatory edges were used in this run.

![Top 50 ranked COVID network predictions: 42 genes and 50 directed edges. Orange marks the top 10; gray marks ranks 11–50.](top50_cytoscape.png)

**Top 50 predictions, involving 42 genes.** Orange arrows are the top 10; gray arrows are ranks 11–50. Arrows show predicted orientation, not confirmed regulation.

### Top 10 edges and algorithm support

**Support means a positive score ranked in an algorithm’s top 1% of all 2,827,442 ordered non-self pairs (descending average rank ≤ 28,275; ties share their average rank).** This is a descriptive rule applied to frozen outputs, not a significance cutoff or a new filter on ACAT. Undirected methods contribute the same association in both directions; their support does not establish direction. Counts are out of all 21 methods, including correlated methods.

| ACAT rank | Predicted edge | ACAT score | Supporting algorithms | Total |
|---:|---|---:|---|---:|
| 1 | IGLL5 → IGLC1 | 6.0470 | ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, TIGRESS_LITE, WGCNA | **20/21** |
| 2 | IGLC1 → IGLL5 | 5.8518 | ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, TIGRESS_LITE, WGCNA | **20/21** |
| 3 | C1QC → C1QB | 5.7391 | ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, PPCOR, TIGRESS_LITE, WGCNA | **21/21** |
| 4 | C1QB → C1QC | 5.6429 | ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, PPCOR, TIGRESS_LITE, WGCNA | **21/21** |
| 5 | OAS3 → OAS2 | 5.6114 | ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, TIGRESS_LITE, WGCNA | **20/21** |
| 6 | OAS2 → OAS3 | 5.5450 | ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, TIGRESS_LITE, WGCNA | **20/21** |
| 7 | IFIT3 → RSAD2 | 5.5395 | ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, TIGRESS_LITE, WGCNA | **20/21** |
| 8 | RSAD2 → CMPK2 | 5.5319 | ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, TIGRESS_LITE, WGCNA | **20/21** |
| 9 | RSAD2 → IFIT3 | 5.5148 | ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, TIGRESS_LITE, WGCNA | **20/21** |
| 10 | AC136475.9 → AC136475.5 | 5.3936 | ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, PPCOR, TIGRESS_LITE | **20/21** |

ACAT scores are uncalibrated rank-based scores. These networks are exploratory predictions within the preselected upregulated gene set; no COVID regulatory gold standard was used, and no COVID AUPR/AUROC or validated-edge claim is made.

[Top-10 support table](top10_algorithm_support.csv) · [Per-algorithm ranks and scores](top10_algorithm_ranks.csv) · [Top-50 edge list](top50_edges.csv) · [Run protocol](../README.md)
<!-- COVID_RESULTS_END -->
