# MultiGCN — full progress report (Nov 2026)

Written as a hand-off: everything that was built, every experiment run, every
result, where the code is, and what is still open. Repository:
`github.com/nirwan1265/GraphNeuralNetwork`, branch **`joint-rgcn`** (not yet
merged into `main`). Package code is in `MultiGCN/`.

---

## 1. Goal and hard constraints

**Goal.** A pip-installable Python package for gene regulatory network (GRN)
inference that runs many existing inference algorithms on an expression matrix
and combines them — originally through a graph neural network (GCN graph
autoencoder) — into one network that beats every individual algorithm.

**Constraints set by the user (must hold for any solution):**

1. **Label-free.** No training on known regulatory edges — not on the target
   dataset, and not on another benchmark either (no transfer learning from
   DREAM / simulated networks). Gold standards are used only to score.
2. **Expression-only is the main use case.** The target users have ordinary
   RNA-seq (tissues, treatments, plant diversity panels; e.g. sorghum, maize),
   often 50-200 samples, no knockouts, maybe a TF list. Knockout data support
   exists but is a side feature.
3. **Fast algorithms only.** Anything that takes hours on ~5,000 genes is out
   (TIGRESS full, BC3NET, BNLEARN, ...).
4. **Python, one package, one CLI** (`multigcn ...`).
5. A TF list may be used (it is not a label), but known TF->target edges
   (RegulonDB, STRING regulatory channels, ...) may not.

---

## 2. Data

| Dataset | Where | Size | Notes |
|---|---|---|---|
| DREAM4 in silico size 100, nets 1-5 | `data/Database.DREAM4/EXP/dream4_100_0{n}_exp.csv` (genes x samples), gold standards `data/Database.DREAM4/GS/` | 100 genes, 210 samples (10 time series x 21 points) | Only the time-series samples were used as expression. Knockout/knockdown/wild-type files are in `data/DREAM4/DREAM4_InSilico_Size100/` |
| DREAM4 multifactorial | `data/DREAM4/DREAM4_InSilico_Size100_Multifactorial/` | | not used yet |
| **DREAM5 network 3, E. coli (real data)** | `data/e_coli/DREAM5_network_inference_challenge/Network3/` | 4,511 genes, 805 microarray samples, 334 TFs | gold standard: 2,066 true TF->gene edges, 150,214 labelled negatives. `anonymization/net3_gene_ids.tsv` maps G1.. to real gene names. `input data/net3_chip_features.tsv` annotates experiments (91 time courses extracted, 366 time points) |
| DREAM5 networks 1 (in silico) and 4 (yeast) | same folder tree | | not run yet |

Algorithm outputs (edge lists `source,target,score`):
- DREAM4: `data/inferred_networks/dream4_100_0{n}_exp/lists/GRN_*.csv` (16 GENECI
  algorithms) + 7 native Python ones (regenerable with the package).
- DREAM5 E. coli: `data/dream5_net3_lists/GRN_*.csv.gz` — **only rows where
  source or target is a TF** (to fit GitHub), gzipped. Plus PORTIA, ELASTICNET,
  PEARSON, WGCNA, PLSNET, ANOVA, TIGRESS_LITE, INFERELATOR computed in the
  cloud workspace (regenerate with the package, commands in section 9).

---

## 3. Algorithms

### On DREAM4 (23 used)
ARACNE, BC3NET, C3NET, CLR, MRNET, MRNETB, MEOMI (mutual information);
GENIE3_ET, GENIE3_RF, GRNBOOST2, KBOOST, NONLINEARODES (trees); INFERELATOR,
TIGRESS, ELASTICNET, PLSNET (regression); PEARSON, WGCNA, PCIT, LEAP
(correlation); GLASSO (partial correlation); PIDC, PUC (information
decomposition). PORTIA tested as a 24th.

### On DREAM5 E. coli (22 run, 20 used in the vote)

| Algorithm | Family | AUPR alone | AUROC | Where it ran |
|---|---|---|---|---|
| PORTIA | precision matrix | **0.121** | 0.645 | cloud, TF list |
| ELASTICNET | regression | 0.114 | 0.624 | cloud, TF list |
| GRNBOOST2 | trees | 0.103 | 0.673 | Mac, TF list |
| GENIE3_RF | trees | 0.098 | 0.680 | Mac, TF list |
| GENIE3_ET | trees | 0.097 | 0.684 | Mac, TF list |
| GENENET | partial correlation | 0.091 | 0.597 | Mac (R) |
| DYNGENIE3 | trees, time courses | 0.084 | 0.647 | Mac, TF list + 91 time courses |
| ANOVA (eta^2, ANOVerence-style) | anova | 0.071 | 0.640 | cloud |
| WGCNA | correlation | 0.070 | 0.626 | cloud |
| MRNETB | MI | 0.070 | 0.595 | Mac (R) |
| PEARSON | correlation | 0.067 | 0.613 | cloud |
| TIGRESS_LITE (50 resamples) | regression | 0.063 | 0.599 | cloud |
| PCIT | correlation | 0.062 | 0.575 | Mac (R) |
| CLR | MI | 0.060 | 0.589 | Mac (R) |
| PLSNET (100 bootstraps) | regression | 0.056 | 0.559 | cloud, TF list |
| MRNET | MI | 0.056 | 0.594 | Mac (R) |
| LEAP | correlation | 0.056 | 0.612 | Mac (R) |
| INFERELATOR (BBSR, 1 bootstrap) | regression | 0.051 | 0.549 | cloud |
| DYNUGENE | trees | 0.045 | 0.538 | Mac (R), near-empty output |
| KBOOST | trees | 0.035 | 0.519 | Mac (R) |
| ARACNE | MI | 0.028 | 0.513 | Mac (R), near-empty (1.5k pairs) |
| C3NET | MI | 0.024 | 0.507 | Mac (R), near-empty (425 pairs) |

Published reference points (same scoring): GENIE3 in DREAM5 on E. coli ~0.093;
PORTIA paper ~0.110.

**Not usable on E. coli:** time-series-only methods (SCODE, SINCERITIES, JUMP3,
GRNVBEM, SWING, G1DBN, NETWORKBMA, SCANBMA, TDARACNE — no proper time series),
KO_ZSCORE (no knockouts), PPCOR (needs samples > genes).
**Marked slow** (`registry.SLOW`, refused unless `allow_slow=True`): TIGRESS
(R, >8 h), BC3NET (>1 h), BNLEARN, MEOMI, JUMP3, SWING, NARROMI, GRNVBEM,
CMI2NI, PCACMI, LOCPCACMI, G1DBN, RSNET (>8 h, killed), PIDC/PUC (memory at
4,511 genes), GLASSO, PLSNET (full), NONLINEARODES (>2 h even reduced).

---

## 4. The current pipeline (package defaults, branch `joint-rgcn`)

```
expression (+ optional TF list, time series, knockouts)
  -> run N algorithms (each writes GRN_<NAME>.csv)
  -> drop near-empty algorithms (score < 10% of candidate pairs)
  -> per algorithm: keep its strongest pairs as a graph
       (top_x = 10% of pairs, or degree = neighbours per gene for big networks)
  -> JOINT GCN: one relational graph autoencoder over all algorithm graphs
       (R-GCN encoder, one edge type per algorithm, 8 shared weight bases,
        identity node features, DistMult decoder per algorithm, 300 epochs,
        embedding 16, 3 seeds averaged)
       optional directed=True: regulator + target vector per gene, negatives
       only from TF->gene pairs, only TF rows output
  -> per-algorithm reconstructions averaged with AGREEMENT weights
       (Spearman of each algorithm vs the leave-one-out consensus, squared)
  -> final = 50% rank(GCN output) + 50% rank(agreement-weighted rank-average
       of the raw scores)
```

Evaluation: AUPR (main) and AUROC on continuous scores. DREAM4: undirected
(both truth and prediction symmetrised with max). DREAM5: official gold-standard
pairs, directed TF->gene (and also max-symmetrised).

---

## 5. Headline results

### DREAM4 (mean of 5 networks, AUPR undirected)

| Method | AUPR | AUROC |
|---|---|---|
| Rank-average of raw scores | 0.149 | 0.719 |
| Old model: one GCN-GAE per algorithm, flat average | 0.158 | 0.701 |
| Katz index on each graph (no learning) | 0.157 | 0.704 |
| Agreement-weighted rank-average | 0.162-0.164 | 0.722 |
| **Joint GCN + agreement + 50/50 blend (current default)** | **0.171-0.174** | 0.722 |
| Vote over raw algorithm outputs (top 1 x genes) | 0.150-0.157 | |
| Published: TIGRESS (no knockouts) | 0.175 | 0.738 |
| Published: PORTIA without knockouts | 0.118 | 0.685 |

With knockout data (DREAM4 only): PORTIA 0.484 (undirected) / 0.461
(directed); knockout Z-score alone 0.386; our network x PORTIA 0.504 / 0.478.
Not the target use case.

### DREAM5 E. coli (directed TF->gene AUPR)

| Method | AUPR | AUROC |
|---|---|---|
| PORTIA alone (best single algorithm) | **0.121** | 0.645 |
| **Vote: each algorithm's top (1 x #genes) pairs, flat votes, ties by mean rank** (`--model vote`) | **0.105** | 0.659 |
| Joint GCN, directed, degree 0.5, vote over raw + model | 0.104 | |
| Individual GCN per algorithm, then vote | 0.097 | 0.557 |
| Joint GCN, directed, degree 2, 19 algorithms (full pipeline) | 0.087 | 0.65 |
| Agreement-weighted rank-average | 0.080 | 0.656 |
| Joint GCN, undirected (original) | 0.054 | 0.656 |

**Current best combined result on real data: the vote (0.105), still below
PORTIA alone (0.121).**

---

## 6. Everything tested (and what happened)

### 6a. GCN / model variants

| Experiment | Data | Result | Verdict |
|---|---|---|---|
| Binary vs rank-weighted input edges | DREAM4 | 0.158 vs 0.157 | no difference |
| Absolute 0.2 cutoff vs top-x | DREAM4 | worse in every variant (keeps 0.4%-87% of pairs depending on algorithm) | rejected |
| APPNP (hop-decay propagation, 10 hops) | DREAM4 | 0.149 | worse |
| Katz index (closed-form path counting) | DREAM4 | 0.157 = GCN | GCN-per-algorithm = graph smoothing |
| Supervised leave-one-network-out stacking (diagnostic only) | DREAM4 | GCN outputs add nothing over raw scores (0.166 vs 0.165) | GCN adds no information |
| **Joint relational GCN (one model, all algorithms)** | DREAM4 | 0.171-0.174, beats per-algorithm GCN on 5/5 nets incl. 2 held out | **adopted** |
| Joint GCN without shared bases | DREAM4 | 0.107 | sharing essential |
| More epochs / larger embeddings (600-1200 ep, dim 32-64) | DREAM4 | worse (loss 1.04 -> 0.44, AUPR 0.166 -> 0.151) | memorises |
| Joint NMF (jNMF, Wang 2015) instead of GCN | DREAM4 | 0.147 vs 0.167 | GCN better 5/5 |
| Joint GCN on E. coli, undirected | E. coli | model alone 0.031, pipeline 0.054 | fails on hub-structured real network |
| **Directed (regulator/target roles) + TF-only negatives** | E. coli | model alone 0.031 -> 0.083, pipeline 0.087 | big fix; still < raw vote |
| Directed without TF list | DREAM4 | 0.161 vs 0.174 | only with TF list |
| Sequence embeddings as node features (ESM-2 protein + promoter 4-mers, CaHoT-GRN idea) | E. coli | 0.087 -> 0.081 (both) / 0.078 (features only) | worse: unsupervised AE just groups similar sequences |
| One GCN per algorithm (same arch as joint), then average | E. coli | every algorithm got worse (PORTIA 0.121 -> 0.075); average 0.05 | GCN loses info: it only sees top ~4.5k binary edges |
| One GCN per algorithm, then **vote** | E. coli | 0.097 | best GCN variant on real data, < raw vote 0.106 |
| Weighted per-algorithm GCN (top 10/20 per gene with strengths, soft-label loss), then vote | E. coli / DREAM4 | 0.086 / 0.069; DREAM4 below raw vote | worse |
| LightGCN (recommender model, BPR) per algorithm, then vote | E. coli / DREAM4 | 0.060 / 0.050 | worse |
| raw + weighted-GCN outputs together in the vote | E. coli | AUPR 0.103 (vs 0.106), AUROC 0.675 (vs 0.659) | only AUROC gain |

### 6b. Combining / weighting the algorithms (all label-free)

| Rule | DREAM4 | E. coli | Verdict |
|---|---|---|---|
| Flat rank-average | 0.148-0.156 | 0.062-0.077 | baseline |
| **Agreement weights** (Spearman vs leave-one-out consensus)^2 | 0.162 | 0.076-0.080 | best averaging rule, but gives PORTIA 0.029, ELASTICNET 0.020, GENENET 0.000 weight on E. coli |
| Group by family (registry or clustering), family-equal | 0.130-0.147 | — | worse: lone algorithms are the weak ones |
| Agreement on top pairs only / cross-family only | 0.163 | 0.066-0.075 | no gain |
| Family-balanced consensus agreement | 0.164 | 0.079 | tiny gain, keeps burying good ones |
| "Predicts expression" (CV R^2 of top-3 regulators per gene) | 0.156 | 0.067 | co-expression wins; backfires |
| Spectral meta-learner (Parisi 2014), +family collapse | 0.159-0.160 | 0.072-0.079 | no gain |
| NMF (rank 1-3) of the pairs x algorithms table | = flat | = flat | weights ~uniform |
| Keep only direct-dependence families (trees, regression, precision) | 0.131 | 0.102 | dataset-dependent |
| Drop near-empty algorithms (< 10% of pairs scored) | +0.003 | +small | **adopted** (`min_coverage=0.10`) |
| TF-context lift after joining (CLR-style row/col z-score on TF x gene) | 0.108-0.138 | 0.043-0.052 | worse (penalises hub TFs) |
| Hub lift (boost TFs with many strong links) | 0.097-0.115 | 0.034-0.036 | worse |
| Blend with Katz instead of rank-average | tie | — | no |
| Denoising autoencoder on the pairs x algorithms stack (1-d bottleneck) | 0.090 | 0.076 | worse |
| **Vote: each algorithm's top (c x #genes) pairs, flat votes** | 0.150-0.157 | **0.098-0.107** (c = 0.25-2) | **best on real data**; slightly worse than averaging on DREAM4 |
| Vote, percentage cutoffs (top 10% / 1% / 0.1%) | 0.158 / 0.152 / 0.143 | 0.078 / 0.094 / 0.107 | cutoff must scale with #genes |

Leave-one-out effect on the E. coli vote: removing GENENET -0.004, PORTIA
-0.005, ELASTICNET -0.004; removing MRNET +0.002, KBOOST +0.003. Adding
ANOVA, TIGRESS_LITE, INFERELATOR: -0.002 in total.

### 6c. Knockout experiments (DREAM4 only; side feature)

| | AUPR undirected / directed |
|---|---|
| PORTIA with knockouts | 0.484 / 0.461 |
| Knockout Z-score alone | 0.386 / 0.361 |
| 25-algorithm ensemble incl. PORTIA + KO, averaged | 0.178-0.200 / 0.09-0.11 (agreement buries KO methods: weights 0.008 / 0.001) |
| Our network x PORTIA (elementwise product) | **0.504 / 0.478**, beats PORTIA 5/5 |

### 6d. Other
- An earlier scoring bug (undirected AUPR read only the upper triangle of an
  asymmetric prediction) was fixed in `evaluation/metrics.py`.
- PORTIA alone on DREAM4 time series only: 0.102; as a 24th algorithm: tie.

### 6e. Masked-edge training x input density; low-sample test (Dec 1)

Scripts: `experiments/dream5_ecoli_2026-11/scripts/exp_mask.py`, `low_sample.py`;
results in `results/dec01/`. 3 seeds, 300 epochs, AUPR.

**Masked-edge training (MaskGAE-style: hide 20% of each algorithm's edges from
message passing every epoch and recover them).** No gain once negative
sampling is done right.

| DREAM4, degree 10 (mean of 5 nets) | model alone | full pipeline |
|---|---|---|
| Current default (plain reconstruction) | 0.165 | 0.174 |
| Masked, per-algorithm negative exclusion | 0.163 | 0.174 |
| Masked, no exclusion | 0.158 | 0.173 |
| Masked, union exclusion | 0.141 | 0.174 |
| Plain, union exclusion | 0.126 | 0.169 |
| Plain, 5% links held out for checkpoint choice (net 1 only) | 0.129 vs 0.136 | 0.142 vs 0.155 |

- Excluding the **union** of all algorithms' links from the negatives is
  harmful: on DREAM4 the union covers 46% of pairs, so negatives are only pairs
  nobody picked. Per-algorithm exclusion (`exclude_positives="relation"`)
  matches the default.
- Holding out validation links costs training data; the checkpoint it picks
  does not make up for it.

| E. coli (directed, TF list, 18 algorithms) | model alone | full pipeline | vote over raw + model |
|---|---|---|---|
| degree 0.5 | **0.090** | 0.087 | **0.104** |
| degree 1 | 0.086 | 0.085 | 0.103 |
| degree 1, masked (per-algorithm) | 0.079 | 0.086 | 0.101 |
| degree 2 | 0.085 | 0.086 | 0.098 |
| degree 2, masked (per-algorithm) | 0.078 | 0.085 | 0.098 |
| degree 8 / masked | 0.061 / 0.066 | 0.076 / 0.075 | 0.088 / 0.092 |
| degree 16 | 0.047 | 0.067 | 0.086 |
| *raw vote / agreement rank-average / PORTIA* | | | *0.104 / 0.079 / 0.121* |

- On E. coli the model gets steadily better as the input graphs get sparser
  (0.047 at degree 16 -> 0.090 at degree 0.5) but never reaches the raw vote.
  DREAM4 is the opposite (denser was fine). Masking does not help at any density.

**Denser context, fixed targets (E. coli, controlled):** message passing over
each algorithm's top 4,511 / 18,044 / 36,088 directed edges, positives fixed at
the top 4,511, identical negatives per seed, predictions frozen before scoring.
Pipeline AUPR 0.0880 / 0.0875 / 0.0862; no gain. Details:
`experiments/ecoli_context_density_2026-12/README.md`.

**Status after the Dec 1 E. coli diagnostics (reconstruction route closed):**
- Context density, masking, the encoder (GCN vs no message passing) and fusion
  (blend, vote over outputs, GCN as a tie-breaker inside vote tiers) were all
  tested. None beats the raw vote (0.107).
- Most evidence is lost when each algorithm's graph is reconstructed, which
  keeps about 60% of its own targets.
- 1,681 of the 2,066 true edges get no votes at degree 2, so they get no
  positive supervision. There the GCN orders pairs worse than the raw
  continuous scores (AUROC 0.545 vs 0.603).
- Conclusion: reconstructing sparse algorithm graphs does not teach this
  model the relationships the algorithms miss. That is not evidence that a
  GCN cannot help.
- No further density, encoder or fusion sweeps on this setup.
- No tier-specific rules (e.g. "GCN only in the 1–2-vote tiers"): those
  tiers were found using the gold standard.
- The next change would be the training objective (e.g. predicting held-out
  expression), specified and reviewed before any run.

**Low-sample test (DREAM4, the few-sample RNA-seq case).** Random subsets of the
210 samples; the 10 algorithms that run in Python here re-run on each subset
(PEARSON, WGCNA, ELASTICNET, PORTIA, ANOVA, TIGRESS_LITE, GENIE3_RF, GENIE3_ET,
PLSNET, GLASSO); mean of 5 networks.

| samples | best single | vote | agreement rank-avg | **joint GCN pipeline** | joint GCN, masked |
|---|---|---|---|---|---|
| 20 | 0.103 (PEARSON) | 0.100 | 0.102 | **0.109** | 0.111 |
| 50 | 0.121 (GENIE3_RF) | 0.125 | 0.127 | **0.130** | 0.114 |
| 100 | 0.142 (ANOVA) | 0.136 | 0.143 | **0.155** | 0.133 |
| 210 | 0.154 (ANOVA) | 0.145 | 0.150 | **0.165** | 0.143 |

- The joint GCN beats the vote on 19 of 20 network x sample-size runs and
  beats the best single algorithm at every sample size. On DREAM4 its lead
  over the alternatives grows with more samples (+0.006 at 20 -> +0.011 at 210 over the best
  single algorithm).

### 6f. New default: raw + reconstruction as separate ACAT members (Dec 2)

12-way grid (inputs raw / reconstruction / both / merged x vote / rank-average
/ ACAT; `experiments/acat_2026-12`). No version is best everywhere. Raw +
reconstruction as separate members, ACAT-combined, is never below 92% of the
best (DREAM4 0.161, E. coli 0.108, net1 0.293); the previous default falls to
75% on E. coli. Made the package default (`combine="acat"`); the previous one
stays as `combine="blend"`. End-to-end check through the package: DREAM4 mean
0.161 (identical), net1 0.290 (`results/default_check.csv`).

Algorithms used: DREAM4 23 lists, 19 after the coverage filter (ARACNE,
BC3NET, C3NET, MEOMI dropped); E. coli 18; DREAM5 network 1 7 (fast Python
ones only).

Variance filter on E. coli (keep the most variable genes; cached scores, not
re-run; `results/ecoli_gene_filter.csv`): keeping 50% of genes keeps 54% of
true edges; 25% keeps 20%. AUPR on the full gold standard falls (default
0.108 -> 0.082 -> 0.058). AUPR among kept genes rises (0.108 -> 0.139 -> 0.237)
but the share of true pairs rises too (1.36% -> 2.25% -> 2.72%), so most of
the rise is an easier task, not better inference. Among the most variable genes
the combinations do relatively better than PORTIA (25%: raw ACAT 0.258,
PORTIA 0.215).

---

## 7. Key insights so far

1. **A graph model trained only to rebuild graphs cannot add information.**
   Each per-algorithm GCN sees that algorithm's top ~1-10% links as yes/no edges
   and smooths them; it never sees the rest of the ranking. On DREAM4 that
   smoothing helps slightly; on real E. coli it loses signal for every
   algorithm.
2. **The joint GCN helps on DREAM4 because graphs inform each other**, and with
   regulator/target roles + TF-only negatives it works on E. coli, but still
   below simple voting.
3. **Agreement-with-the-crowd is anti-correlated with quality on real data.**
   On E. coli the many MI/correlation methods form the "crowd"; the best
   methods (PORTIA, ELASTICNET, GENENET — conditional/direct dependence)
   disagree with it and get near-zero weight. No label-free weighting rule
   tried (8 of them) fixes this.
4. **Voting on each algorithm's top calls sidesteps the weighting problem**:
   it only listens to each method's most confident predictions, where even
   weak methods are more often right; the cutoff must scale with the number of
   genes (~1 call per gene), not be a percentage.
5. More algorithms help the vote only if they are strong and different;
   weak or redundant ones slightly hurt.
6. Unsupervised use of sequence features does not help (supervised methods
   like CaHoT-GRN gain from them because they learn from known edges).

---

## 8. Open problems — what a solution needs to do

- **Beat the best single algorithm on real data without labels.** E. coli:
  vote 0.105 vs PORTIA 0.121. Need either (a) a label-free way to identify
  strong algorithms, or (b) a combination rule that does not need to, or
  (c) a model that adds real information (not just smoothing).
- **Give the GNN a real role, or drop it.** Every GCN variant is <= the raw
  vote on E. coli. Untested idea: the GNN may help in data-poor settings
  (50-200 samples, typical plant RNA-seq) where raw rankings are noisy —
  testable by subsampling E. coli to 50/100/200 samples.
- **Direction.** Undirected methods cannot score A->B vs B->A; with a TF list
  this is solved for TF->non-TF pairs only.
- **Generalisation.** Results so far: 5 small simulated networks (DREAM4) + one
  real network (E. coli). DREAM5 in silico (net 1) and yeast (net 4), and
  BEELINE single-cell sets, not run yet.
- Package defaults still use the joint GCN + averaging; the vote is not yet the
  package's default combining step.

---

## 9. Where the code is

Branch **`joint-rgcn`** of `github.com/nirwan1265/GraphNeuralNetwork`.

| What | Path (under `MultiGCN/`) |
|---|---|
| Main API (`MultiGCN` class: `infer`, `load`, `fit_predict`, `evaluate`) | `multigcn/pipeline.py` |
| Config (all defaults: `model`, `directed`, `degree`, `top_x`, `fusion_weights`, `input_blend`, `min_coverage`, `node_features`, `feature_mode`, ...) | `multigcn/config.py` |
| CLI (`multigcn run/list/plan`; flags `--regulators`, `--knockouts`, `--time-series`, `--allow-slow`, `--model`, ...) | `multigcn/cli.py` |
| Algorithm registry (+ `SLOW`, `REGULATOR_AWARE`) | `multigcn/registry.py` |
| Native Python algorithms | `multigcn/inference/native/` (`correlation.py`, `graphical.py`, `regression.py`, `trees.py`, `information.py`, `dynamics.py`, `perturbation.py` = PORTIA/KO_ZSCORE, `stability.py` = TIGRESS_LITE/ANOVA, `specs.py`) |
| Script-based algorithms | `multigcn/inference/scripts/python/` (GENIE3, DYNGENIE3, INFERELATOR, SWING), `scripts/r/` (R wrappers) |
| Joint relational GCN | `multigcn/models/relational.py`; training `multigcn/training/train.py::train_joint` |
| Original per-algorithm GCN-GAE | `multigcn/models/encoders.py`, `decoders.py`, `training/train.py::train_gae` |
| Fusion (agreement weights, rank-average, blend) | `multigcn/fusion/combine.py` |
| Graph construction (top-x) | `multigcn/topology/threshold.py` |
| Metrics | `multigcn/evaluation/metrics.py` |
| Sequence features (ESM-2 / promoter) | `multigcn/features/sequence.py` |
| DREAM helpers | `multigcn/data/dream4.py` (`prepare_insilico`), `multigcn/data/dream5.py` (`time_series_from_chip_features`) |
| Tests (78) | `tests/` |
| Model description | `README.md` ("The model" section) |
| Every rejected alternative with numbers | `docs/REJECTED.md` |
| **Experiment scripts from this round + result CSVs** | `experiments/dream5_ecoli_2026-11/` (`scripts/` = E. coli + cross-dataset, `dream4_scripts/` = DREAM4 rounds, `results/`). Paths inside point at the cloud workspace (`/home/claude/...`) and need editing to run locally |
| Earlier experiments (other session) | `experiments/*.py`, `experiments/*.csv` |

Key scripts in `experiments/dream5_ecoli_2026-11/scripts/`:
`eval_dream5.py` (pipeline on E. coli), `weighting.py` / `weighting2.py`
(weighting rules), `vote_degree.py` / `vote_all.py` (the vote),
`separate_gcn.py`, `vote_gcn.py`, `per_method_models.py` (per-algorithm GCN /
weighted GCN / LightGCN), `tf_context.py`, `tf_hub.py`, `vote_ae.py`.

### Reproduce (E. coli)
```bash
pip install -e MultiGCN
D="data/e_coli/DREAM5_network_inference_challenge/Network3/input data"
# fast Python algorithms, TF-restricted where supported
multigcn run "$D/net3_exp_for_geneci.csv" \
  --algorithms PEARSON,WGCNA,PORTIA,ELASTICNET,ANOVA,TIGRESS_LITE,GENIE3_ET,GENIE3_RF,GRNBOOST2 \
  --regulators "$D/net3_transcription_factors.tsv" -o dream5_net3 --no-fuse
# R ones: ARACNE,C3NET,CLR,MRNET,MRNETB,PCIT,LEAP,KBOOST,GENENET,DYNUGENE (needs R packages)
```
```python
from multigcn import MultiGCN
m = MultiGCN(methods=[...], degree=2, directed=True, allow_slow=True)
m.load("dream5_net3/lists", expression_file=".../net3_exp_for_geneci.csv",
       regulators=".../net3_transcription_factors.tsv")
fused = m.fit_predict()
```
The vote is not in the package yet; see `scripts/vote_degree.py` (about 15
lines: rank each algorithm over candidate pairs, give a vote to its top
`n_genes` pairs, average votes, break ties by mean rank).
