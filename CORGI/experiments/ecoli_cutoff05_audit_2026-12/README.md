# E. coli: binarizing min–max scores at 0.5

## Question and fixed scope

User requested checking one dataset other than DREAM4. Does a 0.5 score cutoff
produce usable training graphs, and how many edges does each method contribute?
This is the proposed input audit before any new GCN training. It cannot measure
which retained edges are biologically correct or which algorithms are good.

Dataset: DREAM5 E. coli only, using the same 28 frozen raw methods as WP2,
4,511 genes, 334 candidate TFs and 1,506,340 eligible directed off-diagonal pairs.
Direction remains TF→target. No gold-standard file is opened. No GCN is fitted,
no biological accuracy is scored and no package default is changed.

For each method independently, min–max scale its raw scores across those
eligible pairs, then binarize:

```
scaled = (raw - min(raw)) / (max(raw) - min(raw))
edge = 1 if scaled >= 0.5 else 0
```

This is a score cutoff, **not top 50%** and not a rank/quantile normalization.
Calculations use float64; a constant score vector maps to all-zero scaled scores.
Diagonal and ineligible non-TF pairs do not influence normalization. The literal
rule does not silently discard zeros or negatives; counts identify any such
pairs admitted after scaling. Raw zero can represent an unscored pair, so those
counts matter for judging whether the graph is usable.

Compare counts and coverage with the existing degree=2 global budget (up to
4,511 positive-score pairs per algorithm). Report retained edges/fraction,
TFs with outgoing edges, targets with incoming edges, isolated genes, degree
concentration, score quantiles and overlap with degree=2. These are structural
statistics, not quality estimates. Do not drop or label an algorithm as bad
because it contributes few edges.

Verify all frozen raw-vector hashes before calculation, save the selected pair
indices and record hashes of protocol, selections and output tables. No threshold
sweep or post-result threshold adjustment is part of this audit.

## Reproduction

From CORGI, with the configured conda environment activated outside Python:

```bash
sbatch --partition=compute --account=maize_cpu --cpus-per-task=1 --mem=4G \
  --time=00:05:00 --output=experiments/ecoli_cutoff05_audit_2026-12/run.log \
  experiments/ecoli_cutoff05_audit_2026-12/run.sbatch
```

The job runs package tests before the audit. Constructed-value checks verify
boundary inclusion, positive affine invariance and constant-score handling.
Existing protocols are not silently overwritten. Binary pair-index artifacts
remain in ignored `artifacts/` on HPC; small results/manifests are committed.

## Results

The fixed audit completed successfully. **All 28 methods retain at least one
edge**, but the resulting graph sizes are very unequal:

- Minimum: **18** edges (CLR).
- Median: **191.5** edges, **0.0127%** of eligible pairs.
- Maximum: **711,603** edges (PIDC), **47.2405%** of eligible pairs.
- **22/28** methods retain fewer edges than their degree=2 graph; **6/28** retain more.
- No originally zero or negative raw scores pass this cutoff; no score vector
  is constant. Thus this run did not inadvertently promote unscored zero pairs.
- Across methods there are **933,522 edge selections**, counting an edge again
  each time another method selects it, versus **116,311** for degree=2
  (8.03× as many). The increased total comes from the dense tail,
  despite most algorithms becoming much sparser.
- The union contains **713,885 distinct directed pairs** and covers
  all 4,511 genes. PIDC alone supplies 711,603 of those union pairs
  (**99.68%**). This describes union topology, not
  biological correctness or an automatic contribution weight in a trained model.

All methods, sorted by retained edge count:

| Algorithm | Edges at ≥0.5 | Eligible pairs retained | TFs with outgoing edges / 334 | Isolated genes / 4,511 | Degree=2 edges |
|---|---:|---:|---:|---:|---:|
| CLR | 18 | 0.0012% | 15 | 4,484 | 4,511 |
| PLSNET | 22 | 0.0015% | 3 | 4,488 | 4,511 |
| KBOOST | 24 | 0.0016% | 23 | 4,476 | 4,511 |
| C3NET | 44 | 0.0029% | 38 | 4,442 | 425 |
| MRNET | 44 | 0.0029% | 38 | 4,442 | 4,511 |
| PCACMI | 52 | 0.0035% | 18 | 4,455 | 4,511 |
| ARACNE | 55 | 0.0037% | 38 | 4,432 | 1,512 |
| CMI2NI | 63 | 0.0042% | 20 | 4,442 | 4,511 |
| MRNETB | 83 | 0.0055% | 34 | 4,410 | 4,511 |
| GENENET | 86 | 0.0057% | 42 | 4,400 | 4,511 |
| PORTIA | 90 | 0.0060% | 6 | 4,458 | 4,511 |
| PPCOR | 93 | 0.0062% | 77 | 4,353 | 4,511 |
| WGCNA | 179 | 0.0119% | 6 | 4,442 | 4,511 |
| GENIE3_ET | 185 | 0.0123% | 23 | 4,373 | 4,511 |
| NARROMI | 198 | 0.0131% | 94 | 4,248 | 4,511 |
| GENIE3_RF | 242 | 0.0161% | 47 | 4,313 | 4,511 |
| GRNBOOST2 | 267 | 0.0177% | 59 | 4,262 | 4,511 |
| ELASTICNET | 311 | 0.0206% | 88 | 4,135 | 4,511 |
| BC3NET | 322 | 0.0214% | 242 | 4,004 | 1,599 |
| RTPSTAR | 850 | 0.0564% | 221 | 3,853 | 4,511 |
| TIGRESS_LITE | 1,211 | 0.0804% | 222 | 3,287 | 4,511 |
| NONLINEARODES | 4,475 | 0.2971% | 2 | 36 | 4,511 |
| ANOVA | 5,571 | 0.3698% | 165 | 3,041 | 4,511 |
| INFERELATOR | 14,070 | 0.9341% | 304 | 245 | 4,511 |
| PEARSON | 52,406 | 3.4790% | 291 | 848 | 4,511 |
| LEAP | 61,102 | 4.0563% | 290 | 891 | 4,511 |
| PUC | 79,856 | 5.3013% | 315 | 218 | 4,511 |
| PIDC | 711,603 | 47.2405% | 334 | 0 | 4,511 |

### Interpretation

Different methods contributing different counts is allowed. This audit does
**not** classify low-count methods as bad, high-count methods as good, or prove
that 0.5 is better/worse for regulatory inference. It establishes what the
proposed rule actually supplies to a GCN.

For most methods, this substantially reduces positive training pairs and graph
coverage: CLR leaves 4,484 genes without a selected incident edge; GENIE3_ET
leaves 4,373. Those genes remain model nodes and may have self-loops or sampled
negative pairs, but have no selected positive neighbours. PIDC takes the opposite
extreme, retaining nearly half the candidate pairs. A single union graph would
largely reflect PIDC's topology; separate per-method models would instead receive
very different graph sizes. Neither construction has been trained here.

The degree=2 control retains up to 4,511 positive-score pairs, not exactly that
many for every method. C3NET has only 425 positive pairs, ARACNE 1,512 and BC3NET
1,599 in these frozen inputs; the control never pads zeros to reach its budget.

The proposed threshold is therefore a material change to training data, not a
minor substitute for the existing density rule. A subsequent accuracy experiment
would need to train on these fixed masks and compare rankings and fixed-budget
TP/FP/FN externally. Binary final GCN-output thresholds require separate reporting
of the number selected and precision/recall; 0.5 is not a calibrated probability.
**No GCN training or gold-standard scoring was performed in this audit.**

### Completion and saved artifacts

Job **2328417**, script exit **0**; 12.0 seconds for input verification and audit,
1m04s for the entire one-CPU job including tests/startup, excluding 69s queue wait.
Package tests: **137 passed, 1 skipped**. Constructed-value checks passed.
No package code, defaults, source predictions or scores were modified.

`results.csv` contains full counts, raw-score ranges/quantiles, selected zero/
negative counts, degree=2 coverage and overlaps. `summary.json` contains union
coverage and the vote-count histogram. `protocol.json` records exact scaling,
candidate universe, input hashes and script hash. `frozen.json` hashes the output
tables and selected-pair artifacts under ignored `artifacts/`. Those artifacts
can support a later controlled training run without changing the cutoff.


## Follow-up: the intended voting graph

The user clarified that the final graph should require support from a fraction
of algorithms, not take the union. The [subsequent 7×7 voting grid](../ecoli_voting_grid_2026-12/README.md)
implements score cutoffs 0.2–0.8 and agreement thresholds 20%–80%. At score
cutoff 0.5 and at least 50% agreement, it retains 92 edges (14 of 28 votes).
PIDC cannot admit edges on its own under that rule; the union statistics above
are not a characterization of the intended voting graph.
