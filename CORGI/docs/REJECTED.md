# Tested and rejected

Everything below was implemented and empirically tested, not merely considered.
Re-testing any of it without new evidence repeats finished work.

## Matched DREAM5 controls and seed consensus (2026-12-05)

See [the current recommendation and complete index](CURRENT_RECOMMENDATION_2026-12.md)
for scores and every committed report. The tested claims, not entire method
families, are rejected as general fixes:

- **Fewer layers universally improve reconstruction:** two layers help simulated
  input-edge retention but lower E. coli AUPR; one/zero layers do not fix both.
- **Averaging/voting depths 0/1/2 fixes inference:** modest simulated model-only
  gains do not close the gap to raw ACAT; ACAT additions do not improve both datasets.
- **100 runs plus 50–90% agreement yields reliably true edges:** the small E. coli
  80% labelled subset improves slightly at matched budget, but every simulated
  threshold loses to raw ACAT. It is not rejected as a possible small-subset
  heuristic; it is not a demonstrated whole-network or cross-dataset fix.
- **Confidence-aware negative loss fixes hidden-edge recovery:** the single fixed
  upper-decile linear-to 0.1 rule lowers model-only AUPR on both datasets. Simulated
  loses 79 TP at top 1,000, and selective weights underperform the equal-mass uniform
  control. This rejects this tested rule as a fix, not all uncertainty-aware losses.

All predictions were frozen before external gold scoring, all requested outcomes
were reported, and no defaults changed. Repeatedly examined benchmark results
are diagnostic, not independent confirmation. Do not silently rerun these tests
as novel ideas or pick a threshold/seed from gold-standard performance.

## Agreement-weighted ACAT as a general default: DREAM5 follow-up (December 2026)

The unchanged `agreement_weights(power=2)` rule improved the multifactorial
pilot by 0.005841 mean AUPR (4/5 networks), then was applied once to all three
DREAM5 networks without tuning or filtering. Direction and labelled-pair scoring
were preserved; all three prediction sets were frozen before biological scoring.

| Dataset | Raw ACAT AUPR | Agreement-weighted AUPR | Result |
|---|---:|---:|---|
| DREAM5 simulated | 0.275083 | 0.278317 | Small gain |
| E. coli | 0.107332 | 0.099872 | Loss; top-1,000 TP 272 → 245 |
| Yeast | 0.025296 | 0.022083 | Loss; top-1,000 TP 52 → 38 |

Reject the claim that this agreement weighting is a generally better default.
It helps some datasets; agreement is not a reliable substitute for biological
accuracy across these families. No exponent or membership change followed the
scores. This is development evidence on previously examined benchmarks, not
independent confirmation. See [the full fixed-rule comparison](../experiments/agreement_acat_dream5_2026-12/README.md).

## Consensus GCN and redundancy-weighted ACAT pilot (December 2026)

One fixed configuration, five previously examined DREAM4 multifactorial networks,
31 matched algorithms, predictions frozen before biological scoring:

| Variant | Mean AUPR | Paired wins vs raw ACAT | Verdict |
|---|---:|---:|---|
| Raw ACAT | 0.312446 | — | Baseline |
| Raw + one consensus GCN | 0.312048 | 3/5 (tiny gains) | No mean gain; GCN-only AUPR 0.173810 |
| Inverse positive-correlation redundancy weighting | 0.276251 | 0/5 | Reject this fixed weighting rule for this pilot |

This does not reject every consensus GCN or redundancy correction. The seven-way
pilot also found a modest positive result for agreement-weighted ACAT (0.318287,
4/5 wins); that is a candidate for unchanged cross-family testing, not a rejected
method or a new default. A strict nonpositive-agreement filter removed no methods,
so it did not test the benefit of actual filtering. No second parameter round was run in that pilot. The separate unchanged-rule
DREAM5 follow-up is recorded above. See [protocol, all scores and numerical audit](../experiments/consensus_acat_pilot_2026-12/README.md).

## WP2 expression/weighted GAE selection (December 2026)

The fixed 48-configuration grid selected settings using algorithm-edge recovery
only. All 13 prediction sets were frozen before biological scoring. Raw + selected
GAE + ACAT beat matched raw ACAT on 2/13 datasets, neither DREAM4 family mean,
and 0/3 DREAM5 networks. E. coli AUPR fell from 0.1073 to 0.0836; top-1,000
labelled-pair TP fell from 272 to 239. Selected reconstructions beat their raw
algorithm in 57/431 cases. This tested package of features, edge weights, density,
normalization and proxy selection does not fix reconstruction loss; the experiment
does not isolate the effects of individual options or rule out all GCN designs.
Defaults are unchanged at the user's WP2 review stop; WP3/WP4 remain unrun.
These are previously examined development benchmarks, not untouched confirmation.
See [protocol, results and limitations](../experiments/gcn_features_2026-12/README.md).

## Data / input

| Idea | Result | Why rejected |
|---|---|---|
| `normalized_weight_matrix_*.csv` as score source | Invalid | Pre-binarised despite the name. Threshold sweeps on it gave identical edge counts at 0.2/0.4/0.6/0.8. Always use raw `GRN_*.csv`. |
| Fixed absolute score cutoff (0.6, 0.15) | Not comparable | At 0.6, LEAP kept ~67% of pairs while others kept <0.3%. |
| Top-20%+ input density (with bilinear decoder) | Clearly worse, monotonically | The "5-20% stable" plateau was specific to the old decoder and did not transfer. |
| Native-weight edge confidence | Inconclusive | Initially promising, but that test ran on a pre-binarised file. On real data, a wash. |
| Correlation-weighted edges | No improvement | Tied or slightly worse. |
| Absolute 0.2 cutoff instead of top-x (2026-11, 23 algorithms, all fusion variants) | Worse AUPR in every variant | Kept 0.4% (PLSNET) to 87% (PUC) of pairs depending on the algorithm. Per-separate-GCN AUPR 0.159 -> 0.152, worse on 5/5 nets. |
| Rank-weighted edges into GCNConv (keep_weights, 2026-11 rerun) | Tie (0.157 vs 0.158) | Edge confidence adds nothing the top-x pattern lacks. |

## Architecture

| Idea | Result | Why rejected |
|---|---|---|
| Real expression as node features | Clearly worse on all metrics | Identity forces pure-topology learning, which matches the reconstruction objective. |
| GAT (attention) encoder | Worse, ~67% slower | Too few neighbours per gene at this density for attention to beat uniform averaging. |
| GraphSAGE encoder (alone, and + bilinear) | Clearly worse both times | — |
| Jumping Knowledge | Worse, no gain from more training | Genuine underperformer, not undertrained. |
| 4-layer (32,32,16,8) | Clearly worse | — |
| Alternative widths (funnel, wide-middle, bottleneck, constant-wide) | None beat (32,32,16) | At any epoch count tested. |
| MLP decoder | Beat baseline AUPR only at 450 epochs | Never beat bilinear or the bilinear+distance ensemble. |
| Joint/shared encoder across algorithms | Roughly tied | Needed more epochs just to reach parity with independent training. Superseded: the multi-relational version (one edge type and one DistMult decoder per algorithm, shared bases) is now the default - see below. |
| **One GAE per algorithm** (previous default) | Superseded (2026-11) | Each GAE only sees and rebuilds its own graph, so it can only smooth it: it tied the closed-form Katz index (0.158 vs 0.157 AUPR), and its outputs added nothing to the raw scores in a supervised leave-one-network-out test (0.166 vs 0.165). The joint model beat it on 5/5 DREAM4 nets. |
| APPNP encoder (hop k weighted 0.1 x 0.9^k, 10 hops) | Worse (0.149 vs 0.158) | No better than the rank-average; propagating 10 hops blurs local structure. |
| Joint model without basis sharing (one weight set per algorithm) | Catastrophic (0.107 vs 0.164) | Back to independent graphs. Sharing weights across algorithms is what makes the joint model work; 4 or 8 bases tie. |
| Joint model: longer training / larger embeddings (600-1200 epochs, dim 32-64) | Worse (down to 0.151) | Training loss falls 1.04 -> 0.44 while AUPR falls: it memorises each graph. Tuned on DREAM4 nets 1-3; 100-300 epochs at dim 16 form a plateau, and the best of it tied the default on held-out nets 4-5 (0.182 vs 0.184). 3 layers also worse. |

## Training

| Idea | Result | Why rejected |
|---|---|---|
| Model-score hard-negative mining | Catastrophic (near-random) | Punishes the encoder for confidently proposing genuine hidden links — the exact behaviour the method relies on. |
| Structural (common-neighbour) hard negatives | Helped 1 network, hurt 2 | Does not generalise. |
| Focal Loss (γ=2, α=0.25) | Won 1, lost 1, split 1 | Not a consistent win. |

## Fusion

| Idea | Result | Why rejected |
|---|---|---|
| Binarise-then-vote-count | ~0.02 AUROC worse | Controlled test, identical trained models. Discards confidence. |
| Borda count / rank fusion | Clearly worse | Keeps rank order, discards magnitude. |
| SNF | Worse AUROC, better AUPR | Mixed; not adopted as default. Possibly worth revisiting if AUPR is the sole priority. |
| NMF fusion, entropy-weighted fusion, Jaccard filtering | Tied with simple averaging | Re-tested 2026-11 (24 algorithms, joint GCN): rank-1/2/3 NMF of the (gene pairs x algorithms) table vs averaging, on the rebuilt graphs 0.169 vs 0.169 AUPR, on the raw outputs 0.150 vs 0.150 (agreement weighting 0.160). Rank-1 NMF weights come out nearly flat (0.039-0.044 vs 1/24 = 0.042), ordered like the agreement weights but far weaker. |
| Entropy-weighted + Jaccard combined | Catastrophic (AUROC ~0.61) | The entropy formula rewards single-algorithm-confident edges, not cross-algorithm agreement — contrary to its own inline documentation. |
| Grouping redundant algorithms before fusion | Wash or slightly worse | Flat averaging already handles redundancy; explicit grouping removes reinforcement. Re-tested 2026-11 with 23 algorithms, by registry family and by unsupervised clustering (5-12 groups): worse on 5/5 nets (0.147 vs 0.159). The algorithms that sit alone (LEAP, MEOMI, NONLINEARODES) are the weakest, and grouping hands each a full group's vote. Agreement weighting does the opposite and is now the default. |
| Joint NMF instead of the GCN (jNMF, Wang et al. 2015: shared gene factor W, one H per algorithm; 24 algorithms, k = 8/16/32, rank or top-10% inputs) | Worse on 5/5 nets | Best setting 0.147 AUPR alone vs joint GCN 0.167; 0.161 vs 0.172 with the rank-average blend - and k was picked after the fact, so that gap is if anything understated. A symmetric joint NMF (X_r ~ W diag(d_r) W^T, the linear twin of the joint GCN) did worse still in a quick implementation (<= 0.12). |
| PORTIA (no knockouts) as a 24th expression-only algorithm | Tie (0.172 vs 0.169) | Alone on the time series it scores 0.102, below most of the 23; agreement weighting gives it an ordinary share (0.039). Kept in the registry - it matters when knockouts are available. |
| Sequence embeddings as gene features (CaHoT-GRN idea: ESM-2 protein + promoter 4-mers, 32 PCA dims each; DREAM5 E. coli, 19 algorithms, directed joint model) | Worse | Directed AUPR 0.087 (identity) -> 0.081 (identity + sequence) -> 0.078 (sequence only); model alone 0.083 -> 0.064 -> 0.059. CaHoT-GRN gains from these features because it is supervised: it learns from known edges which feature combinations mean regulation. An unsupervised autoencoder only rebuilds the algorithms' graphs, so sequence features just pull genes with similar sequences together, and sequence similarity is not regulation. |
| Blending the model with the Katz index | Tie | Katz uses the same neighbourhood structure; blending with the raw-score rank-average is what helps (AUROC). |
| Max instead of mean within groups | Clearly worse everywhere | Far more sensitive to single-algorithm noise spikes. |
| Algorithm ablation | Non-monotonic | Below ~8 algorithms clearly hurts; partial removal down to ~10 is sometimes neutral or slightly better. Real redundancy exists, but "more is always better" is not proven. |

## Rejected Dec 1

| Idea | Result | Why rejected |
|---|---|---|
| Masked-edge (MaskGAE-style) training, 20% per epoch | DREAM4 pipeline 0.174 = default; E. coli 0.075-0.086 vs 0.076-0.087 | no gain at any density |
| Negatives exclude the union of all algorithms' links | DREAM4 model-only 0.165 -> 0.126 | union covers 46% of pairs; use per-algorithm exclusion |
| 5% links held out for checkpoint selection | DREAM4 net 1 pipeline 0.155 -> 0.142 | loses training data |
| Denser message-passing context with fixed degree-2 targets (E. coli) | pipeline 0.0880 -> 0.0875 / 0.0862; model-only +0.003 / -0.003, within seed noise | context density is not what limits the model (`experiments/ecoli_context_density_2026-12/`) |
| Denser inputs on E. coli (degree 8, 16) | pipeline 0.076 / 0.067 vs 0.087 at degree 2 | sparser is better on real data |

## Rejected Dec 1 (adaptive ElasticNet, Stage 1)

| Idea | Result | Why rejected |
| --- | --- | --- |
| Per-gene ElasticNet with a fixed algorithm prior (mean or family-balanced percentile), gamma tuned on held-out expression | DREAM4 0.124 (gamma = 0 chosen on 5/5 networks) vs vote 0.140, rank-average 0.142, R-GCN 0.165 | the prior lowers held-out expression fit; forced gamma 1 gives 0.130, still below the vote (`experiments/adaptive_en_stage1_2026-12/`) |

## More algorithms for E. coli (Dec 2)

| Algorithm | Result | Why not used |
| --- | --- | --- |
| SCODE (Python, 91 time courses) | AUPR 0.020 alone (chance 0.014); vote 0.107 -> 0.108 | too weak to matter |
| SINCERITIES (Python) | stopped | pools samples by time value across unrelated experiments (built for single-cell snapshots); ~4.5M NNLS solves, days |
| SCANBMA | not installable | networkBMA 2.x removed from Bioconductor |
| PPCOR | not applicable | needs more samples than genes (805 vs 4,511); GENENET is the shrinkage version |
| TDARACNE, NETWORKBMA (R) | not run | wrappers assume one series or equal-length replicates; E. coli has 91 uneven courses |

## Open items

1. **E. coli / DREAM5 validation** — highest priority. Every result above is from
   the DREAM4 synthetic family.
2. Whether the 2–3× density multiplier transfers to E. coli's real density.
3. DREAM4 network 2 resisted nearly every improvement that helped on 1 and 3;
   the reason was never identified.
4. PPI-filtered 2-hop neighbour construction (STRING) — untestable on synthetic
   DREAM4 genes; testable on E. coli. Open concern: does PPI filtering recover
   genuine regulation, or conflate it with pathway co-membership?
5. Tukey `k` never validated for the bilinear+distance **ensemble** output
   specifically (only plain k=3.0, bilinear k=1.5).
6. No formal held-out validation split yet. Build one before reporting
   paper-ready numbers.
