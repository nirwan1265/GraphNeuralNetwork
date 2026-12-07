# Arabidopsis roots and shoots: frozen prediction analysis

Support means a positive-scoring edge in each algorithm’s **top 10 ordered pairs**, including all ties at tenth position. A rank range gives the exact positions tied at that score. Undirected algorithms contribute mirrored scores; their support does not establish regulation or direction. No regulatory gold standard was read. Names are from the supplied DEG workbook; missing names retain the AT locus identifier.

## Roots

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

### Exact ranks across all algorithms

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

[Support CSV](roots/top10_algorithm_support.csv) · [All exact ranks](roots/top10_algorithm_ranks.csv) · [Top 1,000 annotated edges](roots/top1000_annotated.csv) · [Runtime](roots/runtime.csv)

## Shoots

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

### Exact ranks across all algorithms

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

[Support CSV](shoots/top10_algorithm_support.csv) · [All exact ranks](shoots/top10_algorithm_ranks.csv) · [Top 1,000 annotated edges](shoots/top1000_annotated.csv) · [Runtime](shoots/runtime.csv)

## Interpretation limits

The two top-1,000 lists share 43 ordered edges. They have different DEG candidate universes; this is descriptive overlap, not a matched accuracy comparison.

ACAT scores are uncalibrated rank aggregates. These results measure agreement and expression-derived associations, not recovery of validated regulatory edges. AUPR/AUROC and claims of biological accuracy require separate independent evaluation.
