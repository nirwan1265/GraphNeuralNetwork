# Denser message-passing context, fixed training targets (DREAM5 E. coli, Dec 1 2026)

**Question:** Does the joint GCN improve when it sees a denser message-passing
graph while its positive reconstruction targets stay fixed and sparse?

**Answer: no.** A denser context gives no reliable AUPR gain, and none survives
the final fusion.

## Design

- **Data and algorithms:** DREAM5 network 3 (E. coli): 4,511 genes and 334 TFs, so
  1,506,340 candidate TF→gene pairs (self-edges excluded). The 18 algorithms
  are the set from the Dec 1 directed experiment (coverage rule from that
  run; nothing selected on gold-standard performance). Algorithm names, file
  SHA-256 hashes and coverage are in `results/inputs.csv` and
  `results/inputs_manifest.json`.
- **Direction is kept:**
  - Directed algorithms use M[TF, gene]. These are ANOVA, DYNGENIE3, ELASTICNET,
    GENIE3_ET, GENIE3_RF, GRNBOOST2, KBOOST, LEAP, PLSNET, PORTIA and TIGRESS_LITE;
    their outputs are asymmetric.
  - Undirected algorithms use max(M, Mᵀ), restricted to TF sources. These are
    CLR, GENENET, MRNET, MRNETB, PCIT, PEARSON and WGCNA; their stored scores
    are exactly symmetric, and PCIT stores one direction only.
  - Earlier E. coli runs applied max(M, Mᵀ) to every algorithm, so this
    control is a new baseline.
- **Edge sets:** each algorithm's eligible (nonzero) pairs are ranked once, by
  score descending with ties broken by candidate index. Its top 4,511 pairs are
  the positive targets in all three configurations. Its top k(d) = round(d·n/2)
  pairs form the context: 4,511 / 18,044 / 36,088 edges. The contexts are nested,
  and no padding was needed (every algorithm has ≥150k nonzero pairs).
  Hashes are in `results/graphs.csv`.
- **Training:** `train_joint(context, target_adjacencies=targets, neg_seed=1000+seed,
  exclude_positives="relation")`.
  - Directed regulator/target roles, TF-only negatives, dim 16, 8 bases,
    dropout 0.01, 300 epochs, lr 0.01, weight decay 1e-8, seeds 0, 1 and 2.
  - No masking and no validation holdout.
  - Negatives exclude self-pairs and each algorithm's own targets only, and
    come from a separate generator, so matched seeds get identical negatives
    across configurations.
  - Package defaults are unchanged.
- **Fusion (unchanged procedure):** agreement weights and the raw rank-average
  are computed once from the directed raw scores. The model output is the
  agreement-weighted per-algorithm output. The pipeline output is a 50/50 rank
  blend of the model output and the raw rank-average.
- **Freeze, then evaluate:** all 9 runs were completed and the 25 prediction
  vectors were hashed (`results/run_manifest_full.json`) before
  `04_evaluate.py` read the gold standard. The evaluator re-checks the hashes.
  It scores only the 152,280 labelled pairs (2,066 positive, all inside the
  candidate set). Primary metric: average precision.

## Checks (all passed on the real run)

- Positive-target fingerprints are identical across all configurations and
  match the fixed degree-2 sets; context counts are exactly 4,511 / 18,044 /
  36,088, nested.
- Context-only edges never enter the loss: the positives used are fingerprinted
  inside training, and the count is 4,511 per algorithm in every configuration.
- For each seed, the negative-sample fingerprint is identical across the three
  configurations.
- Only TF rows are scored; TF→TF scores differ by direction (max asymmetry ≈ 1).
- **Equivalence:**
  - Toy graphs: with context = targets, the new code is bit-identical to the
    committed code, both with default and with per-algorithm exclusion.
  - E. coli: the committed code does not reproduce itself bit-for-bit
    (multithreaded sums: max diff 1.4e-6 between identical runs). The new code
    differs from it by 6e-6 (correlation 0.9999999999996), so it is equivalent
    within float noise.

## Results (AUPR / AUROC on labelled pairs)

| | model only | change | full pipeline | change |
|---|---|---|---|---|
| raw rank-average (agreement), unchanged baseline | — | | 0.0803 / 0.664 | |
| context 2, targets 2 (control), 3-seed ensemble | 0.0875 / 0.622 | | 0.0880 / 0.659 | |
| context 8, targets 2, ensemble | 0.0907 / 0.630 | +0.0032 / +0.008 | 0.0875 / 0.663 | −0.0005 / +0.004 |
| context 16, targets 2, ensemble | 0.0841 / 0.634 | −0.0034 / +0.012 | 0.0862 / 0.665 | −0.0018 / +0.006 |

Per-seed AUPR changes against the matched control seed (seeds 0 / 1 / 2):

| | model only | pipeline |
|---|---|---|
| context 8 | −0.0001 / +0.0095 / −0.0017 | 0.0000 / +0.0035 / −0.0036 |
| context 16 | −0.0011 / +0.0049 / −0.0089 | +0.0007 / +0.0017 / −0.0065 |

The control's own seeds range from 0.075 to 0.084 (model only), so the
ensemble differences are within seed-to-seed noise. AUROC rises slightly with
context: model-only +0.008 / +0.012, with 2 of 3 seeds up in each.

**New edges:** the model-only top 1,000 pairs outside the union of the
degree-2 targets (1,476,243 such pairs), ranked before any label lookup.

| | labelled of 1,000 | labelled positive | precision among labelled | in own context | distinct TFs |
|---|---|---|---|---|---|
| control (context 2) | 75 | 0 | 0.000 | — | 119 |
| context 8 | 80 | 2 | 0.025 | 905 | 116 |
| context 16 | 75 | 4 | 0.053 | 965 | 121 |
| raw rank-average (reference) | 81 | 1 | 0.012 | — | 141 |

The base rate among labelled pairs outside the target union is 0.011.

## Answers

1. **Does denser context help when targets are fixed?** No reliable AUPR gain.
   The model-only ensemble moves +0.003 (context 8) and −0.003 (context 16).
   Per-seed changes have mixed signs and are smaller than the spread between
   seeds. AUROC rises slightly (+0.01).
2. **Does any gain survive final fusion?** No. Pipeline AUPR is 0.0880 →
   0.0875 → 0.0862, with AUROC +0.004 / +0.006.
3. **Are newly promoted edges more accurate, or mainly structural?** Mostly
   structural:
   - 90–97% of the new top-1,000 edges are context edges, i.e. pairs the
     algorithms already ranked in their top 18k–36k.
   - The number of distinct TFs barely changes, so there is no hub effect.
   - Precision among labelled new edges rises 0 → 2.5% → 5.3% (base rate
     1.1%), but that rests on 0, 2 and 4 positives among only 75–80 labelled
     pairs. The 4-of-75 case would be p ≈ 0.01 one-sided against the base
     rate, uncorrected and one of several looks. It is a weak hint, not
     evidence, and it does not move AUPR.
4. **Runtime cost:** mean seconds per seed (2 CPU threads) are 87 (context 2),
   140 (context 8, ×1.6) and 211 (context 16, ×2.4).

No further sweep was run, and the objective was not changed after scoring.

## Files

- `scripts/01_inspect.py`: fixes the algorithm set, file hashes and symmetry.
- `scripts/02_build_graphs.py`: candidate scores, ranking, nested edge sets.
- `scripts/03_train.py`: training, run checks, fusion, freezing (no gold standard).
- `scripts/04_evaluate.py`: separate evaluator.
- `results/`: manifests, `scores.csv`, `top1000_outside_targets.csv`.

Large files (raw scores, per-seed outputs, frozen predictions) are kept
outside Git in `/home/claude/dream5/ctx/`.
