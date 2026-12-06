# CORGI

**C**auchy-c**O**mbined **R**elational **G**raph **I**nference of gene regulatory
networks (formerly MultiGCN).

CORGI runs many GRN inference algorithms (32 on expression data, 42 with a time
series), trains a relational graph autoencoder (R-GCN) on all their networks at
once, and combines every algorithm's scores and its reconstruction with ACAT,
the Cauchy combination test. No known regulatory edges are used in model training.

```bash
pip install corgi-grn            # (once published; for now: pip install -e .)
corgi run expression.csv --all --regulators tfs.txt
```

Every GRN inference algorithm captures a different partial view of the
regulatory structure, with its own blind spots. CORGI runs many of them,
learns a graph representation from each, and fuses the results into a single
continuous network. It can propose edges absent from individual input graphs;
whether those proposals improve accuracy must be evaluated separately.

**48 algorithms across 16 methodological families**, behind one interface. No
dependency on any external orchestration tool.

```python
from corgi import CORGI

model = CORGI(methods=["GENIE3_ET", "CLR", "ARACNE", "PPCOR"], top_x=0.10)
model.infer("expression.csv")
scores = model.fit_predict()
model.save_edges("predictions.csv")
```

---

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

[Protocol, hashes, member lists, TP/FP/FN and edge changes](experiments/filtered_gcn_acat_2026-12/README.md). Historical results remain preserved below.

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

[Protocol, member lists, hashes, full scores and per-dataset ranks](experiments/filtered_acat_2026-12/README.md). No GCN results or earlier benchmark scores were overwritten.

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

[Per-dataset ranks behind these sums](experiments/benchmark_summary_2026-12/gcn_acat_ranks_13.csv)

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

[Per-dataset individual ranks](experiments/benchmark_summary_2026-12/individual_ranks_18.csv)

## Reproduce the tables

[Saved scores and scripts](experiments/benchmark_summary_2026-12/README.md) contain full-precision scores, source hashes and all ranks. These summaries read saved scores only, never gold standards or prediction arrays.

```bash
cd CORGI
python experiments/benchmark_summary_2026-12/summarize.py --from-snapshot
```

## December 2026: label-free tuning and optional expression features

WP0–WP2 are complete. On the 13 development benchmarks specified in the plan,
raw + WP1-selected GAE + ACAT beat raw ACAT on only 2/13 datasets, and on none
of the three DREAM5 networks. On E. coli, AUPR was 0.0836 versus raw ACAT's
0.1073. Both DREAM4 family averages decreased. This WP2 variant fails the
planned interim improvement criterion; it does not support replacing the
baseline. Defaults are unchanged pending the requested review before WP3.
See the [full experiment and comparison table](experiments/gcn_features_2026-12/README.md).
Older results below use different members/configurations and are historical.

A subsequent [fixed multifactorial pilot](experiments/consensus_acat_pilot_2026-12/README.md)
found no mean benefit from adding one consensus GCN (0.3120 vs raw ACAT 0.3124).
Agreement-weighted ACAT reached 0.3183, improving 4/5 networks; inverse-correlation
redundancy weighting fell to 0.2763. These are development results on previously
examined networks, not independent confirmation. No default change was made.
The [unchanged-rule DREAM5 follow-up](experiments/agreement_acat_dream5_2026-12/README.md)
then improved simulated-network AUPR slightly (0.2751 → 0.2783), but lost on
E. coli (0.1073 → 0.0999) and yeast (0.0253 → 0.0221). Agreement weighting
therefore is not supported as a general replacement for raw equal-weight ACAT.

Both separate and joint models now support `feature_mode="expression"` and
`"expression+identity"`. Expression is standardized per gene and reduced to
32 PCs by default, capped by samples−1 and genes−1. With `keep_weights=True`,
retained scores become ranks in (0,1] and reach the graph layers as edge weights.
Optional propagation normalization is `symmetric` or incoming `random-walk`.

```bash
corgi reconstruct lists --expression expression.csv --model separate \
  --feature-mode expression --n-components 32 --keep-weights \
  --normalization symmetric -o reconstructions.npz
corgi tune lists --expression expression.csv --grid grid.json \
  -o selection.json --save selected.npz
```

`grid.json` is a configuration grid or list (see the experiment's recorded
`records/<dataset>/grid.json`). Add `--regulators regulators.txt` for directed
TF→target inference. For the large-network tuning protocol also use
`--target-degree 2` and the recorded degree grid. Tuning selects the separate
GAE by hidden algorithm-edge and cross-algorithm recovery, never regulatory
labels; it does not tune the joint architecture. Chosen settings and proxy
scores are saved in reconstruction metadata. A high proxy score is not evidence
of biological accuracy.

Gold-standard file readers are restricted to external benchmark scoring scripts
(`hpc/score_benchmarks.py` or experiment scorers), after freezing outputs.
`model.evaluate`, `per_algorithm_scores` and `--gold-standard` are disabled;
export predictions and score them separately.

## Algorithm selection by data type

Selection follows input requirements, not benchmark scores. Steady-state runs
exclude time-series-only methods; ordered time-series inputs enable them.
LEAP now requires an explicit temporal input, and cached runs apply the same
filter. Every run records selected, excluded and actual fusion members.

See [data-type selection and raw ACAT usage](docs/DATA_TYPE_SELECTION.md).
The filtered raw-ACAT tables above apply this correction; the original
GCN and unfiltered reference tables remain unchanged.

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
