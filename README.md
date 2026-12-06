# GRN_GNN

> **The package is now [CORGI](CORGI/)** (Cauchy-cOmbined Relational Graph Inference,
> formerly MultiGCN). Installation, usage and the HPC scripts:
> [CORGI/README.md](CORGI/README.md#installation).

This github page outlines the pipeline, codes and results for the Graph Neural Network.

## Overview

CORGI uses graph convolutional networks (GCNs) to reconstruct algorithm-derived gene
networks and ACAT to combine the GCN and raw algorithm scores. GCN training uses
algorithm predictions, not known regulatory edges.

Algorithm selection now follows [data-type requirements](CORGI/docs/DATA_TYPE_SELECTION.md),
including cached inputs. Updated filtered raw-ACAT results appear first;
the original benchmark tables are retained separately below.

<!-- filtered-gcn-acat-results:start -->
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

[Protocol, hashes, member lists, TP/FP/FN and edge changes](CORGI/experiments/filtered_gcn_acat_2026-12/README.md). Historical results remain preserved below.

<!-- filtered-gcn-acat-results:end -->

<!-- filtered-acat-results:start -->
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

[Protocol, member lists, hashes, full scores and per-dataset ranks](CORGI/experiments/filtered_acat_2026-12/README.md). No GCN results or earlier benchmark scores were overwritten.

The sections below retain the historical, unfiltered benchmark results for reference.

<!-- filtered-acat-results:end -->

## Benchmark results

Updated December 5, 2026.

We used GCNs to reconstruct algorithm-derived gene networks and ACAT to combine the raw and reconstructed scores. GCN training used algorithm predictions, not known regulatory edges. These are saved results; no models were retrained for this summary.

## Per-algorithm GCN + ACAT — 13 datasets

This workflow was tested on **five DREAM4 multifactorial networks, five DREAM4 10-gene time-series networks, and all three DREAM5 networks**. Each algorithm has its own GCN reconstruction; ACAT combines the raw and reconstructed scores. These rows use the saved per-algorithm reference configuration throughout, including DREAM5.

AUPR is average precision (higher is better). **Our rank** compares this GCN + ACAT workflow against the individual algorithms available for that dataset. For example, 4/40 means fourth among 39 individual algorithms plus our model; it does not mean 40 input algorithms.

| Dataset | Individual algorithms | Raw ACAT | GCN + ACAT | Best individual (AUPR) | Our rank |
|---|---:|---:|---:|---|---:|
| DREAM4 multifactorial 100 — 1 | 31 | 0.2297 | 0.2156 | GENIE3_RF: 0.2541 | 8/32 |
| DREAM4 multifactorial 100 — 2 | 31 | 0.2663 | 0.2470 | KBOOST: 0.3638 | 9/32 |
| DREAM4 multifactorial 100 — 3 | 31 | 0.3816 | 0.3347 | GENIE3_RF: 0.3858 | 12/32 |
| DREAM4 multifactorial 100 — 4 | 31 | 0.3481 | 0.3314 | TIGRESS: 0.3536 | 9/32 |
| DREAM4 multifactorial 100 — 5 | 31 | 0.3365 | 0.3029 | KBOOST: 0.3833 | 12/32 |
| DREAM4 time series 10 — 1 | 39 | 0.6544 | 0.6917 | SCANBMA: 0.7538 | 4/40 |
| DREAM4 time series 10 — 2 | 39 | 0.5262 | 0.5214 | NARROMI: 0.6520 | 12/40 |
| DREAM4 time series 10 — 3 | 38 | 0.5658 | 0.5818 | SCANBMA: 0.7827 | 9/39 |
| DREAM4 time series 10 — 4 | 38 | 0.5118 | 0.4686 | SCANBMA: 0.7063 | 21/39 |
| DREAM4 time series 10 — 5 | 39 | 0.8424 | 0.8446 | SWING: 0.8808 | 2/40 |
| DREAM5 simulated | 29 | 0.2751 | 0.2635 | PORTIA: 0.3716 | 7/30 |
| DREAM5 E. coli | 28 | 0.1073 | 0.0961 | PORTIA: 0.1219 | 6/29 |
| DREAM5 yeast | 26 | 0.0253 | 0.0242 | PORTIA: 0.0294 | 4/27 |

DREAM4 uses undirected gene pairs. DREAM5 uses explicitly labelled directed TF→target pairs; unlabelled pairs are excluded. These benchmarks have been examined during development.

## Summed ranks — all 13 datasets

**Rank sum = rank on dataset 1 + rank on dataset 2 + … + rank on dataset 13. Lower is better.** This table includes GCN + ACAT, raw ACAT and the 26 individual algorithms with results on every one of the 13 datasets (28 competitors). Each dataset is ranked against that same set before summing, so these ranks can differ from the full per-dataset comparisons above. Time-series-only algorithms do not have results on all 13 and are excluded from this sum.

Every dataset contributes once. Exact AUPR ties split the occupied ranks; tied rank sums share the same integer position. No mean-rank column or per-dataset model switching is used.

| Position | Method | Datasets | Rank sum |
|---:|---|---:|---:|
| 1 | Raw ACAT | 13 | 54 |
| 2 | GENIE3_RF | 13 | 62 |
| 3 | GRNBOOST2 | 13 | 73 |
| 4 | GENIE3_ET | 13 | 94 |
| 5 | GCN + ACAT | 13 | 95 |
| 6 | TIGRESS_LITE | 13 | 115 |
| 7 | INFERELATOR | 13 | 151 |
| 8 | ANOVA | 13 | 153 |
| 9 | KBOOST | 13 | 159 |
| 10 | PEARSON | 13 | 169 |
| 11 | GENENET | 13 | 170 |
| 12 | PCACMI | 13 | 178 |
| 13 | MRNET | 13 | 180 |
| 14 | MRNETB | 13 | 184 |
| 15 | CMI2NI | 13 | 185 |
| 16 | NARROMI | 13 | 187 |
| 17 | CLR | 13 | 188 |
| 17 | PORTIA | 13 | 188 |
| 19 | WGCNA | 13 | 204 |
| 20 | ELASTICNET | 13 | 211 |
| 21 | PLSNET | 13 | 250 |
| 22 | ARACNE | 13 | 270.5 |
| 23 | LEAP | 13 | 272 |
| 24 | BC3NET | 13 | 277 |
| 25 | PPCOR | 13 | 279 |
| 26 | RTPSTAR | 13 | 300 |
| 27 | C3NET | 13 | 301.5 |
| 28 | NONLINEARODES | 13 | 328 |

[Per-dataset ranks behind these sums](CORGI/experiments/benchmark_summary_2026-12/gcn_acat_ranks_13.csv)

## Five additional DREAM4 100-gene networks — tuning set

These five time-series networks were used for historical GCN tuning. They use the historical joint GCN configuration and are shown separately from the 13-dataset comparison above. They are not an independent test.

| Dataset | Individual algorithms | Raw ACAT | GCN + ACAT | Best individual (AUPR) | Our rank |
|---|---:|---:|---:|---|---:|
| DREAM4 time series 100 (tuning set) — 1 | 37 | 0.1250 | 0.1446 | SWING: 0.2975 | 4/38 |
| DREAM4 time series 100 (tuning set) — 2 | 37 | 0.1156 | 0.1278 | SWING: 0.1688 | 3/38 |
| DREAM4 time series 100 (tuning set) — 3 | 37 | 0.2060 | 0.2219 | SWING: 0.2851 | 2/38 |
| DREAM4 time series 100 (tuning set) — 4 | 37 | 0.1463 | 0.1525 | SWING: 0.2708 | 4/38 |
| DREAM4 time series 100 (tuning set) — 5 | 37 | 0.1648 | 0.1880 | SWING: 0.2410 | 2/38 |

## Separate voting-graph GCN experiment

This is a different configuration: one voting graph from 28 algorithms, a 0.4 normalized-score cutoff, 30% agreement (9/28), three GCN layers and seeds 0/1/2. ACAT combines the 28 raw outputs and the one seed-averaged GCN output. It was tested on E. coli and simulated DREAM5 only; yeast has not been tested with this configuration. The E. coli setting was exploratory and transferred unchanged to simulated data. Its scores are not substituted into the 13-dataset rank sum.

| Dataset | Individual algorithms | Raw ACAT | GCN + ACAT | Best individual (AUPR) | Our rank |
|---|---:|---:|---:|---|---:|
| DREAM5 E. coli | 28 | 0.1073 | 0.1117 | PORTIA: 0.1219 | 3/29 |
| DREAM5 simulated | 28 | 0.2753 | 0.2733 | PORTIA: 0.3716 | 6/29 |

The matched simulated voting experiment excludes GLASSO, explaining its 28 members versus the 29 members in the per-algorithm experiment.

## Individual-algorithm rank sums — all 18 datasets

This separate table ranks the 26 individual algorithms with complete results on all 18 networks. It includes the five historical tuning networks; 15 of the 18 datasets are DREAM4. GCN configurations are not mixed to invent an 18-dataset model rank. Lower rank sum is better. This is a descriptive comparison, not a training or selection rule.

| Position | Method | Datasets | Rank sum |
|---:|---|---:|---:|
| 1 | GENIE3_RF | 18 | 74 |
| 2 | GRNBOOST2 | 18 | 93 |
| 3 | GENIE3_ET | 18 | 109 |
| 4 | ANOVA | 18 | 142 |
| 5 | TIGRESS_LITE | 18 | 149 |
| 6 | PEARSON | 18 | 171 |
| 7 | MRNETB | 18 | 189 |
| 8 | KBOOST | 18 | 193 |
| 9 | INFERELATOR | 18 | 195 |
| 10 | CLR | 18 | 199 |
| 11 | MRNET | 18 | 203 |
| 12 | WGCNA | 18 | 206 |
| 13 | PCACMI | 18 | 214 |
| 14 | CMI2NI | 18 | 219 |
| 15 | NARROMI | 18 | 236 |
| 16 | PORTIA | 18 | 250 |
| 17 | GENENET | 18 | 256 |
| 18 | ELASTICNET | 18 | 308 |
| 19 | PLSNET | 18 | 337 |
| 20 | BC3NET | 18 | 338 |
| 21 | ARACNE | 18 | 338.5 |
| 22 | LEAP | 18 | 340 |
| 23 | RTPSTAR | 18 | 370 |
| 24 | C3NET | 18 | 382.5 |
| 25 | PPCOR | 18 | 383 |
| 26 | NONLINEARODES | 18 | 423 |

[Per-dataset individual ranks](CORGI/experiments/benchmark_summary_2026-12/individual_ranks_18.csv)

## Reproduce the tables

[Saved scores and scripts](CORGI/experiments/benchmark_summary_2026-12/README.md) contain full-precision scores, source hashes and all ranks. These summaries read saved scores only, never gold standards or prediction arrays.

```bash
cd CORGI
python experiments/benchmark_summary_2026-12/summarize.py --from-snapshot
```

## COVID-19 results

We applied the model to a COVID-19 antiviral response dataset (blood samples from hospitalized COVID-19 patients). Compared to the raw network, the GCN-derived network picked out key immune-related gene interactions — including **OAS2, OAS3, DDX60, MX1**, and **DHX58–ISG15** — that line up well with known antiviral response pathways. These genes are established players in the interferon-induced host defense against coronaviruses, supporting the model's ability to recover biologically relevant interactions.

| Raw GRN | GCN GRN |
|:---:|:---:|
| ![Raw GRN](fig/COVID_raw.png) | ![GCN GRN](fig/COVID_GCN.png) |

*Figure: Comparison of the raw GRN (left) and GCN-derived GRN (right) for the COVID-19 dataset. The GCN network surfaces well-established antiviral genes that the raw network misses.*

### What these genes do

| Gene | Role in antiviral response | Reference |
|------|------|-----------|
| **OAS2 / OAS3** | Synthesize 2'-5' oligoadenylates that activate RNase L, which degrades viral RNA and blocks viral replication; part of the interferon-induced host defense against coronaviruses. | Schwartz & Conn, 2019 [1]; Hancks et al., 2015 [2] |
| **DDX60** | A DEAD/H-box RNA helicase that amplifies RIG-I-like receptor signaling, a key pathway for sensing viral RNA and triggering innate immune responses. | Tapescu & Cherry, 2024 [3] |
| **MX1** | A GTP-metabolizing, interferon-stimulated protein with a well-established role in cellular antiviral defense and cytokine signaling. | Ashley et al., 2019 [4] |
| **DHX58** | Involved in negative regulation of type I interferon production, helping balance a strong antiviral response against overactive immune signaling. | de Lang et al., 2020 [5] |
| **ISG15** | An interferon-stimulated gene with direct antiviral activity; forms a complex with DHX58 during viral infection that acts as a repressor of the response. | Sarkar, Liu & Gack, 2023 [6] |

These genes were cross-checked against the STRING functional-association database [7] and known coronavirus host-pathogen interferon-induction pathways, and consistently show up as central, well-supported players — reinforcing that the GCN model is picking up biologically meaningful signal rather than noise.

1. Schwartz, S.L. & Conn, G.L. (2019). RNA regulation of the antiviral protein 2-5-oligoadenylate synthetase. *Wiley Interdisciplinary Reviews: RNA*, 10(4):e1534.
2. Hancks, D.C. et al. (2015). Overlapping patterns of rapid evolution in the nucleic acid sensors cGAS and OAS1 suggest a common mechanism of pathogen antagonism and escape. *PLOS Genetics*, 11(5):e1005203.
3. Tapescu, I. & Cherry, S. (2024). DDX RNA helicases: key players in cellular homeostasis and innate antiviral immunity. *Journal of Virology*, 98(10):e00040-24.
4. Ashley, C.L. et al. (2019). Interferon-independent upregulation of interferon-stimulated genes during human cytomegalovirus infection is dependent on IRF3 expression. *Viruses*, 11(3):246.
5. de Lang, A., Osterhaus, A.D. & Haagmans, B.L. (2020). Interferon-γ and interleukin-4 downregulate expression of the SARS-CoV receptor ACE2 in Vero E6 cells. *SARS Pathogenesis: Host Factors*, 103.
6. Sarkar, L., Liu, G. & Gack, M.U. (2023). ISG15: its roles in SARS-CoV-2 and other viral infections. *Trends in Microbiology*.
7. von Mering, C. et al. (2003). STRING: a database of predicted functional associations between proteins. *Nucleic Acids Research*, 31(1):258-261.
