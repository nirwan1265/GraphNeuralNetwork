# Adaptive ElasticNet, Stage 1 (fixed priors, no GNN) — DREAM4, Dec 1 2026

Design pre-registered in `scripts/stage1_dream4.py` (header). 5 networks x 5 outer folds of whole
time courses; algorithms (10, Python) re-run on inner-training and outer-training samples of every
fold; gamma / alpha / l1_ratio chosen on inner-validation expression only; predictions hashed before
`scripts/evaluate_dream4.py` read the gold standard.

## Result: Stage 1 fails its stop rule

| Model (mean of 5 networks) | AUPR undirected | AUROC | AUPR directed |
|---|---|---|---|
| Current R-GCN pipeline, same 10 algorithms, all 210 samples (earlier run) | **0.165** | | |
| Best single algorithm (ANOVA, reference only) | 0.154 | 0.713 | 0.073 |
| M1 flat rank-average, fold-averaged | 0.149 | 0.717 | 0.084 |
| M1 flat rank-average, all samples | 0.142 | 0.708 | 0.081 |
| M0 vote, all samples | 0.140 | 0.706 | 0.082 |
| **M2 = selected M3 = selected M4** (per-gene ElasticNet; inner validation picked gamma = 0 on all 5 networks) | **0.124** | 0.669 | 0.072 |
| Diagnostic only: M3 / M4 forced to gamma 1 | 0.129 / 0.130 | 0.665 / 0.668 | 0.073 / 0.074 |

- **The prior never helped held-out expression prediction.** Mean inner-validation R^2 by gamma
  0 / 0.5 / 1 / 2: 0.088 / 0.080 / 0.059 / -0.021. So the pre-registered selection chose plain
  ElasticNet everywhere.
- **Expression fit and edge accuracy disagree.** A fixed prior (gamma 0.5-1) lowers held-out R^2
  but raises AUPR slightly (+0.003 to +0.006, 4-5 of 5 networks). A label-free criterion cannot
  find that setting.
- **Even the best diagnostic setting (0.130) is below the vote (0.140), the flat rank-average
  (0.142) and the R-GCN (0.165).** Per-gene sparse regression on 168 samples is a weaker edge
  ranker than the algorithms it is meant to refine.
- Stop rule (M3/M4 must beat M2 and the vote): failed. M5-M7 (learned / GNN priors) not built.
- Side observation (not pre-registered): averaging the rank-average over the 5 fold-wise
  algorithm runs beat the all-sample rank-average on 5 of 5 networks (+0.007), a bagging effect.
  The fold-averaged vote did not (-0.005).

Edge scores compared: stability (primary), |beta|, held-out ablation importance, stability x
importance. Stability and stability x importance were best; held-out importance alone was worst.
