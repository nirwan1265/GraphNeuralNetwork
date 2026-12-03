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

## Diagnostics on the frozen predictions (`scripts/05_diagnostics.py`, no training)

New label-free scores were computed and hashed (`results/diagnostics_frozen_sha256.json`)
before the gold standard was read. Counts are over the top N **labelled** pairs
(2,066 true edges in total; unlabelled pairs are never counted as false positives).

**True positives at fixed budgets** (FP = N − TP, FN = 2,066 − TP):

| | top 100 | 500 | 1,000 | 2,000 | AUPR |
|---|---|---|---|---|---|
| PORTIA (best single) | 66 | 241 | **317** | **391** | **0.122** |
| raw vote (top 4,511 each) | 64 | 210 | 272 | 341 | 0.106 |
| raw multi-depth agreement (d = 0.5–16) | 69 | 204 | 258 | 327 | 0.106 |
| GCN persistence across densities | 69 | 191 | 244 | 296 | 0.095 |
| GCN model only, context 2 / 8 / 16 | 69 / 70 / 64 | 164 / 165 / 160 | 219 / 208 / 213 | 307 / 312 / 296 | 0.088 / 0.091 / 0.084 |
| pipeline, context 2 / 8 / 16 | 68 / 69 / 66 | 172 / 174 / 174 | 218 / 218 / 217 | 278 / 270 / 271 | 0.088 / 0.088 / 0.086 |
| raw rank-average (agreement) | 60 | 170 | 212 | 259 | 0.080 |

**Against the raw vote at 1,000 (GCN model only):** the GCN gains 9–11 true
edges but loses 62–73, for a net 53–64 fewer TP. Against the agreement
rank-average it is roughly even at 500–1,000 (net −5 to +7) and ahead at 2,000
(net +37 to +53). `results/diag_gain_loss.csv`

**New proposals outside the input edges are no better than chance.** At 1,000,
the context-2 GCN puts 103 pairs outside the union of the algorithms' input
edges; 1 is true (1%, base rate 1.1%). Almost everything it ranks highly is
already an input edge; it re-orders them. `results/diag_inside_outside.csv`

**False-positive types (top 1,000):**

| | reversed true edge | indirect A→B→C | shared regulator A←B→C | any |
|---|---|---|---|---|
| all labelled negatives (base rate) | 0.1% | 0.7% | 5.8% | 6.3% |
| raw vote / rank-average | 0.5 / 0.3% | 2.5 / 2.4% | 17.6 / 15.9% | 19.0 / 16.9% |
| PORTIA | 0.7% | 3.2% | 20.5% | 23.6% |
| GCN model only (context 2 / 8 / 16) | 0.3–0.4% | 2.7–3.3% | 16.3–17.7% | 17.3–19.1% |
| pipeline | 0.3–0.4% | 2.8–3.2% | 15.5–15.9% | 17.0–17.4% |

Errors from shared regulators and indirect paths are about 3x the base rate
for every method. The GCN does not add more of them than the algorithms
themselves.

**Strict consensus networks (≥ 90% = ≥ 17 of 18 algorithms):**

| | pairs | labelled | TP | precision (labelled) | recall |
|---|---|---|---|---|---|
| top k(degree 2) of ≥ 17 algorithms | 62 | 22 | 16 | 0.73 | 0.8% |
| top k(degree 8) | 163 | 53 | 36 | 0.68 | 1.7% |
| top k(degree 16) | 319 | 95 | 54 | 0.57 | 2.6% |
| GCN persistence ≥ 0.9 | 77 | 17 | 14 | 0.82 | 0.7% |

They are precise but tiny, about what the top 100 of a good method gives
(WGCNA 76/100, PORTIA 66/100). As a full ranking, multi-depth agreement ties
the vote (AUPR 0.106).

**Diagnostic answers:**
- **Is the GCN adding true edges at the cost of false ones?** No. At a fixed
  budget it swaps true edges the vote had for false ones: net −53 to −64 TP
  at 1,000.
- **Are the GCN's errors more "structural" than the algorithms'?** No. Its
  share of indirect and shared-regulator errors (17–19%) matches the raw
  fusion and is lower than PORTIA's (24%).
- **Does it discover anything new?** Rarely: its proposals outside the input
  edges are true at the base rate.

## Where is the evidence lost? No-message-passing control and stage trace

`scripts/06_no_mp_control.py` is the matched control. Each gene gets free
regulator and target vectors (`train_joint(..., encoder_type="none")`), with
the same DistMult decoder, degree-2 targets, negatives (identical
fingerprints, seed for seed), seeds, hyperparameters and fusion as the
context-2 GCN. Its predictions were frozen before scoring.

`scripts/07_trace.py` scores the pipeline stage by stage (label-free scores
hashed first). `scripts/08_added_fp_types.py` gives the error types of the
specific false edges each model adds or removes.

**AUPR by stage (E. coli, 3-seed ensemble):**

| stage | GCN | no message passing |
|---|---|---|
| 1. raw vote over the binary targets the model is given | 0.107 | 0.107 |
| 2. vote over each algorithm's **reconstruction** (its top 4,511) | 0.090 | 0.088 |
| 3. flat mean of reconstructions | 0.089 | 0.087 |
| 4. agreement-weighted model output | 0.088 | 0.082 |
| 5. final pipeline (50/50 with raw rank-average) | 0.088 | 0.087 |
| per-seed model-only (seeds 0 / 1 / 2) | 0.084 / 0.075 / 0.078 | 0.070 / 0.072 / 0.076 |

- **Most of the loss is in reconstruction itself (stage 1 → 2).** Each
  algorithm's reconstruction keeps only 62% (GCN) or 56% (no message passing)
  of its own 4,511 training targets in its top 4,511 (range 30–80% across
  algorithms). Fusion and weighting cost little beyond that.
- **Message passing is not the cause.** The control loses the same evidence;
  the GCN is slightly better on model-only AUPR. Under the pre-agreed decision
  rule: both lose similarly, so swapping GCN for GraphSAGE or GAT is unlikely
  to help. What the two share is the problem: the reconstruction setup (per-gene
  embeddings, DistMult decoder, binary targets, this objective). The control
  does **not** isolate which part; in particular it does not show that the
  16-dimensional size is the cause, so it is no reason to enlarge the model
  or switch encoders.
- **Which edges move (budget 1,000, vs the raw vote):**

| GCN | edges | algorithms with it as a target (median) | its reconstruction percentile in those algorithms |
|---|---|---|---|
| true edges lost | 62 | 4 of 18 | 0.996 |
| true edges kept | 210 | 11 of 18 | 0.999 |
| false edges added | 259 | 1 of 18 | 0.996 |

  The model demotes edges backed by a minority of algorithms (median 4) and
  promotes edges that only one algorithm picked. A low-rank reconstruction
  scores a pair by how well it fits the shared gene vectors, not by how many
  algorithms chose it. The control behaves the same way (48 lost, 198 added).

**Error types of the specific false edges added vs removed** (vote top 1,000;
base rate in brackets):

| | added: indirect A→B→C | added: shared regulator | removed: indirect | removed: shared regulator |
|---|---|---|---|---|
| GCN model only | 2.7% (0.7%) | 14.3% (5.8%) | 0.0% | 13.1% |
| no message passing | 4.0% | 10.1% | 0.0% | 14.5% |

The models do add indirect-path errors (7 of 259 added) and remove none, so
they are not neutral on that type. The control does the same, so it comes
from the low-rank reconstruction, not message passing. The shared-regulator
share is similar between added and removed false edges.

**Caveats:**
- The 82% figure for GCN persistence ≥ 0.9 is 14 of 17 labelled pairs; most
  of its 77 pairs are unlabelled, so it does not establish the precision of
  the whole subset.
- Similar overall error-type shares do not show the GCN is uninvolved; the
  added-edge breakdown above is the direct check.

## Vote-preserving test: GCN score only as a tie-breaker (`scripts/09_vote_tiebreak.py`)

This had not been run before. Earlier "vote over raw + model" tests let the
model outputs vote and displace pairs; this ranking cannot change the vote
order.

The rankings, highest first, were frozen and hashed before scoring (the vote
order is checked to be preserved):

- A = (raw vote count, raw mean-rank tie-breaker): the existing vote.
- B = (raw vote count, degree-2 3-seed GCN-only ensemble, raw tie-breaker).
- Reference = the same as B, with the no-message-passing score.

No retraining, no tuning.

| | AUPR | AUROC | TP@100 | TP@500 | TP@1000 | TP@2000 |
|---|---|---|---|---|---|---|
| A: existing vote | **0.1066** | **0.669** | 64 | 210 | 272 | 341 |
| B: GCN as tie-breaker | 0.1023 | 0.623 | 65 | 208 | 271 | **354** |
| reference: no message passing | 0.1031 | 0.619 | 64 | 208 | 271 | 342 |

(FP = N − TP, FN = 2,066 − TP; per-budget counts in `results/tiebreak_scores.csv`.)

- **Top 100–1,000:** no change (±2 true edges).
- **Top 2,000:** B gains 25 true edges and loses 12, a net +13. This is
  inside the lowest vote tiers, where the GCN orders 1-vote pairs slightly
  better than the raw tie-breaker (within-tier AUROC 0.52 vs 0.44). The
  no-message-passing score gains nothing there (+1).
- **AUPR and AUROC fall because of the zero-vote tail.** 81% of true edges
  (1,681 of 2,066) have no votes at all. In that tier the GCN orders them
  worse than the raw mean rank (AUROC 0.545 vs 0.603).
- **Within the voted tiers, the GCN's ordering is inconsistent:** better
  than raw in tiers 12–16, worse in 4–11. These tiers hold 11–152 labelled
  pairs each, so this is noisy (`results/tiebreak_within_tiers.csv`).

**Answer:** inside the vote, the GCN adds a little at 2,000 and nothing at
the top. Below the vote it is worse than the raw scores. It does not improve
AUPR.
