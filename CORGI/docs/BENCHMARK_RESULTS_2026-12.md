# GCN + ACAT benchmark results

Updated December 5, 2026.

We used graph convolutional networks (GCNs) to reconstruct algorithm-derived gene networks, then combined the GCN and raw algorithm scores with ACAT. Training used algorithm predictions, not known regulatory edges. The tables summarize saved benchmark scores; no models were retrained.

AUPR is average precision (higher is better). **Our rank** compares one GCN + ACAT model with the individual algorithms in that experiment, excluding other ensemble variants. Thus 3/29 means third among 28 individual algorithms plus our model. Counts vary with data type and available outputs; 40 competitors means 39 algorithms plus our model, not 40 input algorithms.

## Current voting-graph GCN + ACAT

Both runs use the same 28 algorithms, a 0.4 normalized-score cutoff, 30% algorithm agreement (9/28), three GCN layers, and averaged predictions from seeds 0/1/2. ACAT combines the 28 raw outputs and the one averaged GCN output. This setting was identified in the E. coli exploratory grid and transferred unchanged to simulated data; the E. coli result is not an independently validated configuration.

| Dataset | Individual algorithms | Raw ACAT | GCN + ACAT | Best individual (AUPR) | Our rank |
|---|---:|---:|---:|---|---:|
| DREAM5 E. coli | 28 | 0.1073 | 0.1117 | PORTIA: 0.1219 | 3/29 |
| DREAM5 simulated | 28 | 0.2753 | 0.2733 | PORTIA: 0.3716 | 6/29 |
| DREAM5 yeast | 26 (raw benchmark) | 0.0253 | Not tested | PORTIA: 0.0294 | — |

DREAM5 scores use explicitly labelled directed TF→target pairs; unlabelled pairs are excluded. GLASSO was only a simulated-data reference and is excluded from this matched 28-member comparison.

## Earlier per-algorithm GCN + ACAT

These are saved earlier configurations, not tests of the current voting-graph model. The later multifactorial consensus-GCN pilot is a separate experiment ([results](../experiments/consensus_acat_pilot_2026-12/README.md)).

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
| DREAM5 yeast | 26 | 0.0253 | 0.0242 | PORTIA: 0.0294 | 4/27 |

## Historical joint GCN + ACAT — tuning set

These five 100-gene time-series networks were used for historical GCN tuning. They are not an independent test. These rows retain their original benchmark member sets. DREAM4 scores use undirected gene pairs.

| Dataset | Individual algorithms | Raw ACAT | GCN + ACAT | Best individual (AUPR) | Our rank |
|---|---:|---:|---:|---|---:|
| DREAM4 time series 100 (tuning set) — 1 | 37 | 0.1250 | 0.1446 | SWING: 0.2975 | 4/38 |
| DREAM4 time series 100 (tuning set) — 2 | 37 | 0.1156 | 0.1278 | SWING: 0.1688 | 3/38 |
| DREAM4 time series 100 (tuning set) — 3 | 37 | 0.2060 | 0.2219 | SWING: 0.2851 | 2/38 |
| DREAM4 time series 100 (tuning set) — 4 | 37 | 0.1463 | 0.1525 | SWING: 0.2708 | 4/38 |
| DREAM4 time series 100 (tuning set) — 5 | 37 | 0.1648 | 0.1880 | SWING: 0.2410 | 2/38 |

## Ranking algorithms across datasets

Rank algorithms by unrounded AUPR within each dataset (1 is best), then sum those ranks. **Lower rank sum or mean rank is better.** Exact ties receive the average of the occupied ranks. Each dataset has equal weight. Each leaderboard uses one fixed comparison set with complete results; missing results are not assigned good ranks or averaged over fewer datasets.

### Individual algorithms: all 18 datasets (26 complete methods)

This descriptive summary includes the five historical tuning networks. It excludes all ensemble variants and is not a model-selection rule or an independent validation claim. Time-series-only methods are excluded because they do not have results on all 18 datasets.

| Position | Method | Datasets | Rank sum | Mean rank |
|---:|---|---:|---:|---:|
| 1 | GENIE3_RF | 18 | 74 | 4.11 |
| 2 | GRNBOOST2 | 18 | 93 | 5.17 |
| 3 | GENIE3_ET | 18 | 109 | 6.06 |
| 4 | ANOVA | 18 | 142 | 7.89 |
| 5 | TIGRESS_LITE | 18 | 149 | 8.28 |
| 6 | PEARSON | 18 | 171 | 9.50 |
| 7 | MRNETB | 18 | 189 | 10.50 |
| 8 | KBOOST | 18 | 193 | 10.72 |
| 9 | INFERELATOR | 18 | 195 | 10.83 |
| 10 | CLR | 18 | 199 | 11.06 |

[Full 26-method ranking](../experiments/benchmark_summary_2026-12/individual_rank_sum_18.csv) · [Per-dataset ranks](../experiments/benchmark_summary_2026-12/individual_ranks_18.csv)

Excluding the historical tuning set, the separate 13-dataset table contains 26 complete methods: [rank sums](../experiments/benchmark_summary_2026-12/individual_rank_sum_13.csv). These remaining datasets have also been inspected during development; they are not a new blind test.

### Current GCN + ACAT: two matched DREAM5 datasets

Here the comparison set contains 28 individual methods, raw ACAT and GCN + ACAT (30 entries). Because both ensembles appear together, these per-dataset ranks can differ from the 29-entry model-versus-individual ranks above. A two-dataset rank sum is descriptive, not evidence of universal superiority.

| Position | Method | Datasets | Rank sum | Mean rank |
|---:|---|---:|---:|---:|
| 1 | PORTIA | 2 | 2 | 1.00 |
| 2.5 | ELASTICNET | 2 | 7 | 3.50 |
| 2.5 | GRNBOOST2 | 2 | 7 | 3.50 |
| 5 | GCN + ACAT | 2 | 10 | 5.00 |
| 5 | GENIE3_RF | 2 | 10 | 5.00 |
| 5 | Raw ACAT | 2 | 10 | 5.00 |
| 7 | GENIE3_ET | 2 | 16 | 8.00 |
| 8 | TIGRESS_LITE | 2 | 20 | 10.00 |
| 9 | PUC | 2 | 21 | 10.50 |
| 10 | NARROMI | 2 | 27 | 13.50 |

[All 30 entries](../experiments/benchmark_summary_2026-12/current_rank_sum_2.csv) · [Per-dataset ranks](../experiments/benchmark_summary_2026-12/current_ranks_2.csv)

We do not assign the current GCN a rank across all 18 datasets: it has only been tested on two. Substituting older configurations or choosing the best model separately on each dataset would mix methods.

## Reproduce the summary

[Saved scores and scripts](../experiments/benchmark_summary_2026-12/README.md) contain full-precision results, source hashes, algorithm membership and all ranks. Rebuild from the committed score snapshot:

```bash
cd CORGI
python experiments/benchmark_summary_2026-12/summarize.py --from-snapshot
```
