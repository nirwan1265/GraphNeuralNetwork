# E. coli: GCN on the fixed 49 voting graphs

## User request

Train GCNs on the previously frozen voting graphs and compare against raw ACAT,
the voting graphs without a GCN, and all individual algorithms. No regulatory
gold standard may enter training or tuning.

This is one fixed model configuration across the full requested 7×7 graph grid,
not a model hyperparameter search. All 49 graph settings are accounted for;
44 are nonempty and five have no positive training edges. Inputs are the frozen
DREAM5 E. coli 28-method set, 4,511 genes and 1,506,340 directed eligible pairs.
These are previously examined development benchmarks, not untouched validation.

## Fixed training protocol

- Use every selected edge in each saved graph as a binary ordered positive and
  for message passing. **No second top-x/degree cutoff or padding.**
- All genes are present; inputs are sparse one-hot identity features. Use the
  existing three-layer GCN (32,32,16), binary adjacency with self-loops and
  symmetric degree normalization. Adjacency remains directed; normalization
  does not symmetrize it. An asymmetric bilinear decoder scores TF→target pairs.
- 300 epochs, hidden=16, embedding=16, dropout=.01, learning rate=.01,
  weight decay=1e-8, CPU, seeds 0/1/2. Average the three predictions. Do not
  choose seeds, checkpoints or hyperparameters using biological labels.
- Uniform training negatives are sampled from other eligible directed pairs,
  excluding selected positives. These are pseudo-negatives, not known absent
  biological edges. No gold file is loaded by training.
- Use the existing `fit_graph` with the fixed selected pair IDs directly.
  Store positive-ID hashes, positive/negative-pool counts and all seed outputs.
- Empty graphs have `not_trainable_empty_graph` status and no fabricated GCN
  scores. Their no-GCN baselines remain in the report.
- Primary setting fixed before evaluation: **score 0.5, agreement 50%** (92
  directed positives). Also report every other setting. Any maximum found
  after biological evaluation is descriptive and post-hoc, not a label-free
  selected model. No package default changes or second grid after results.

## Comparisons and fair interpretation

1. Every raw algorithm (28) and raw equal-weight ACAT on the same candidate pairs.
2. Each actual binary voting graph (49). Report its labelled selected-edge
   TP/FP/FN, precision and recall, plus AP/AUROC with ties handled as ties.
3. Vote-count rankings at each of seven score cutoffs, both plain and with raw
   ACAT used only to break vote ties. These retain graded input evidence.
   The ranking is shared across agreement thresholds; thresholding it makes
   the different binary graphs. A continuous GCN beating a binary baseline
   alone does not establish improvement over this stronger no-GCN ranking.
4. GCN-only continuous predictions (44 three-seed ensembles) and individual
   seeds as diagnostics. Also report the fixed >=0.5 operating point on the
   normalized ensemble outputs; it is not a calibrated biological probability.
5. Raw algorithms + one GCN ensemble as one additional equal-weight ACAT member.
6. Matched no-GCN control: raw algorithms + the binary voting graph as one
   additional ACAT member. This distinguishes model contribution from simply
   adding the consensus input to the raw ensemble.

AUPR is average precision. Score **only explicitly labelled 0/1 off-diagonal
TF→target pairs**, preserve orientation and exclude all unlabelled pairs from
the evaluation mask. Raw scores, votes, ranks and ACAT are computed over the
full eligible candidate universe before labels are read. Fixed-budget TP/FP/FN
are reported at 100/500/1,000/2,000 labelled pairs, with deterministic candidate
index tie breaking. For a binary graph, these budgeted tie-break counts are not
its natural operating point; report its actual selected-edge counts as well.

Report all paired differences, the number of settings that improve, the primary
setting, seed variation and all 28 individual algorithms. Compare model-only
against vote ranking, and combined models against both raw ACAT and raw+binary.
No best-observed setting is promoted to a default based on these labels.

## Execution and safeguards

The protocol and input provenance are fixed in `prepare`, before fitting. Raw
ACAT reuses WP2's frozen baseline bit-for-bit. Recomputed cached arithmetic
is checked at rtol=atol=1e-13, matching the cached-fusion equivalence test. Cached Cauchy sums avoid
re-sorting all 28 raw members for every fusion; a synthetic equivalence test
checks the cached combination against ordinary ACAT, including binary ties.
Synthetic label-mask tests check direction, unlabelled exclusion and duplicates.

One CPU per job, up to eight parallel fit tasks, 4 GB per fit. Run the largest
49,927-edge graph first; the other tasks require that fit's successful script
exit and validated outputs. Run full package tests and protocol tests first.
After all fits, seal and hash **all** baselines and model outputs, including
explicit empty-graph statuses. Only then may the separate scorer open gold.
Actual incomplete/failed models stop evaluation rather than being omitted.
Slurm `afterany` dependencies are guarded by explicit script exit/status/hash
checks to tolerate the previously observed epilog-only scheduler failures.

From `CORGI/`, after activating the configured conda environment outside Python:

```bash
python experiments/ecoli_voting_gcn_2026-12/submit.py
```

The staged jobs execute `experiment.py prepare`, `fit --index i` for all 49
settings, then `seal` and the separate `score.py`. No biological labels are read
until the complete freeze verification passes. Model arrays and seed predictions
stay under ignored `artifacts/` on HPC. Small manifests, tables and source are
committed. Existing completed protocols/fits are never silently overwritten.

## Results

All 49 settings completed: 44 nonempty graphs × three fixed seeds, plus five
explicit empty-graph records. All 51 stage exit markers were zero. The original
evaluation succeeded only after the complete prediction seal was written and
verified. Evaluation uses 152,280 explicitly labelled ordered TF→target pairs,
including 2,066 positives; the remaining eligible pairs are not scored.

**The primary 0.5-score / 50%-agreement setting lost.** Its GCN-only AUPR is
0.020851, and raw algorithms + GCN reaches 0.101766 versus raw ACAT 0.107332.
The 92-edge input graph contains 28 labelled pairs: 21 true and seven false
(75% precision among labelled selected pairs, 1.02% recall). This is a small
high-precision labelled subset, not 75% precision proven across all 92 edges.

**There is a limited exploratory gain from combining one GCN with raw algorithms.**
Eight of 44 combinations beat raw ACAT, and the same eight beat their matched
raw + binary-graph controls. The largest observed AUPR is 0.111683 at score
0.4 / agreement 30% (nine of 28 algorithms; 626 input edges), a +0.004351
(4.05% relative) increase. This setting was identified after scoring the full
grid: it is not a label-free selected winner or independent confirmation.
The median combination AUPR is 0.105284. No package defaults change.

**The GCN alone does not replace the raw evidence.** None of the 44 GCN
ensembles beats raw ACAT or the vote ranking with raw-ACAT tie-breaking at the
same input-score cutoff. The strongest GCN alone reaches 0.070106. The largest
49,927-edge graph reaches only 0.017955 alone / 0.105459 combined: density
alone does not solve this experiment.

### Comparable rankings

All GCN rows average seeds 0/1/2. The exploratory rows refer to the same
0.4/30% graph. AUPR is average precision; top-K budgets apply to labelled pairs.

| Ranking | AUPR | AUROC | TP@100 | TP@500 | TP@1,000 | TP@2,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw ACAT | 0.107332 | 0.663974 | 63 | 211 | 272 | 331 |
| Vote + raw tie-break, cutoff 0.5 | 0.087968 | 0.651340 | 66 | 192 | 228 | 264 |
| GCN, primary 0.5/50% | 0.020851 | 0.570356 | 14 | 22 | 31 | 57 |
| Raw + GCN, primary 0.5/50% | 0.101766 | 0.671311 | 61 | 205 | 263 | 316 |
| Vote + raw tie-break, cutoff 0.4 | 0.089485 | 0.650048 | 68 | 193 | 236 | 261 |
| Raw + binary graph, exploratory 0.4/30% | 0.107346 | 0.663974 | 63 | 211 | 272 | 331 |
| GCN, exploratory 0.4/30% | 0.070106 | 0.585232 | 75 | 146 | 147 | 157 |
| Raw + GCN, exploratory 0.4/30% | 0.111683 | 0.666749 | 69 | 213 | 271 | 331 |

The exploratory combination improves the earliest ranks (69 vs 63 true edges
at top 100) but has one fewer true edge at top 1,000 (271 vs 272), and ties
at top 2,000 (331). At top 1,000 it gains one true edge and loses two versus
raw ACAT. Its AUPR gain therefore does not establish broad recovery of more
hidden true edges. The GCN alone at this setting gains five true edges but
loses 130 at the same budget; its 147 true edges are far below raw ACAT’s 272.

The untrained binary-graph control is 0.107346, essentially raw ACAT. Thus the
observed 0.111683 is not reproduced just by adding that binary graph as a
29th ACAT member. This is evidence worth testing prospectively with the
0.4/30% setting fixed, without another biological-score-based sweep.

At the primary setting, thresholding the normalized GCN output at 0.5 selects
425 labelled pairs: 22 TP and 403 FP, versus the input graph’s 21 TP / 7 FP.
At the exploratory 0.4/30% setting, the input has 91 TP / 58 FP among 149
labelled selected pairs; GCN ≥0.5 has 147 TP / 1,029 FP among 1,176.
These are different selection budgets. The normalized GCN threshold is not a
calibrated biological probability.

### All 28 individual algorithms

The best observed combination exceeds 26/28 individual algorithm AUPRs, but
remains below PORTIA and ELASTICNET. The primary combination exceeds 25/28,
also falling below GRNBOOST2. These comparisons use exactly the same labelled
pairs and matched 28 input members.

| Algorithm | AUPR | AUROC | TP@1,000 |
| --- | ---: | ---: | ---: |
| PORTIA | 0.121926 | 0.646291 | 317 |
| ELASTICNET | 0.117281 | 0.627448 | 291 |
| GRNBOOST2 | 0.104880 | 0.680947 | 258 |
| GENIE3_RF | 0.099162 | 0.689968 | 224 |
| GENIE3_ET | 0.098502 | 0.692009 | 234 |
| GENENET | 0.090532 | 0.596556 | 229 |
| PUC | 0.084805 | 0.650720 | 218 |
| ANOVA | 0.073229 | 0.644391 | 174 |
| NARROMI | 0.070306 | 0.617579 | 208 |
| WGCNA | 0.070296 | 0.625728 | 151 |
| MRNETB | 0.069611 | 0.594788 | 191 |
| PEARSON | 0.067144 | 0.613381 | 182 |
| PIDC | 0.066131 | 0.629952 | 195 |
| PCACMI | 0.064510 | 0.615097 | 179 |
| TIGRESS_LITE | 0.064078 | 0.600614 | 193 |
| CLR | 0.060285 | 0.589243 | 185 |
| CMI2NI | 0.059520 | 0.615223 | 176 |
| INFERELATOR | 0.056321 | 0.569476 | 166 |
| LEAP | 0.056026 | 0.620922 | 149 |
| PLSNET | 0.055883 | 0.560646 | 142 |
| MRNET | 0.055635 | 0.594319 | 158 |
| RTPSTAR | 0.034614 | 0.532296 | 144 |
| KBOOST | 0.032148 | 0.533478 | 104 |
| ARACNE | 0.028338 | 0.513102 | 58 |
| BC3NET | 0.026310 | 0.513379 | 59 |
| C3NET | 0.023672 | 0.507138 | 34 |
| PPCOR | 0.020128 | 0.535066 | 38 |
| NONLINEARODES | 0.019862 | 0.567823 | 16 |

### Full GCN-only grid

Rows are the per-method min-max score cutoff; columns are required agreement.
A dash means the voting graph is empty. All nonempty cells are three-seed means.

| Cutoff | 20% | 30% | 40% | 50% | 60% | 70% | 80% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.017955 | 0.042475 | 0.057739 | 0.060413 | 0.033282 | 0.028751 | 0.020659 |
| 0.3 | 0.031764 | 0.049861 | 0.048562 | 0.035144 | 0.032460 | 0.018993 | 0.017626 |
| 0.4 | 0.049288 | 0.070106 | 0.041466 | 0.033880 | 0.019878 | 0.018132 | 0.016171 |
| 0.5 | 0.053345 | 0.040468 | 0.027196 | 0.020851 | 0.017797 | 0.015928 | — |
| 0.6 | 0.056681 | 0.027258 | 0.016633 | 0.018543 | 0.015103 | 0.017016 | — |
| 0.7 | 0.040586 | 0.021132 | 0.019214 | 0.016835 | 0.017397 | 0.015090 | — |
| 0.8 | 0.030340 | 0.019241 | 0.015683 | 0.014515 | 0.012866 | — | — |

### Full raw + GCN grid

Rows are the per-method min-max score cutoff; columns are required agreement.
A dash means the voting graph is empty. All nonempty cells are three-seed means.

| Cutoff | 20% | 30% | 40% | 50% | 60% | 70% | 80% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.105459 | 0.106696 | 0.106440 | 0.108551 | 0.105815 | 0.106821 | 0.104683 |
| 0.3 | 0.105287 | 0.104840 | 0.107896 | 0.107678 | 0.108476 | 0.104492 | 0.104877 |
| 0.4 | 0.106886 | 0.111683 | 0.109522 | 0.107117 | 0.100832 | 0.102870 | 0.105186 |
| 0.5 | 0.107142 | 0.106301 | 0.105440 | 0.101766 | 0.102396 | 0.104056 | — |
| 0.6 | 0.109741 | 0.105281 | 0.100072 | 0.105015 | 0.105183 | 0.106021 | — |
| 0.7 | 0.109006 | 0.105274 | 0.103907 | 0.104703 | 0.106505 | 0.104104 | — |
| 0.8 | 0.106750 | 0.101395 | 0.104458 | 0.104244 | 0.105232 | — | — |

### Reproducibility and scope

Fit manifests report a total of 732 seconds across 44 three-seed fits, with
median 15 seconds and range 13.5–57.3 seconds per graph (not including queue
time, preparation or evaluation). None of the 132 seed predictions was
constant. Source hashes, graph hashes, member lists, per-seed outputs and
complete prediction seals are retained. Large arrays remain on HPC.

The baseline-check repair from the first submission is documented below.
A separate external-scoring correction fixes unsigned-integer negation in
top-K sorting for binary and plain-vote vectors. AUPR, AUROC, selected-edge
operating-point counts, model outputs and all float-score top-K results are
unchanged. See `evaluation_correction/` for the corrected scorer, regression
test, original tables and a before/after hash audit. The frozen original
training/scoring sources and seal are preserved. No model was retrained or
tuned for this correction.

Primary result: no gain. Exploratory combination result: a modest positive
signal that requires a fixed-setting transfer test. These outcomes do not
prove that GCNs generally cannot help, nor that 0.4/30% is a validated default.
All 49 graph rows and all 361 prediction rows are provided in the CSV files.


## First submission failure and unchanged-protocol restart

Jobs 2329122, 2329127, 2329128 and 2329129 produced no model results. The
preparation stage passed all 137 package tests (one skipped) and three protocol
tests, but an overly strict bitwise equality assertion rejected recomputed raw
ACAT. The largest absolute difference from the frozen WP2 vector was
8.8817842e-16 (maximum relative difference 1.11261864e-14). Downstream guards
correctly blocked every fit and evaluation; no gold labels were read.

The restart preserves the original frozen raw ACAT vector exactly and checks
recomputed cached arithmetic at the existing cached-fusion test tolerance. A
regression test checks exact preservation and rejection of a material change.
The discrepancy is recorded in baselines.json. Failed partial artifacts, protocol,
submission records and logs are archived under ignored failed_attempts/ on HPC.
All graph settings, model settings, seeds and evaluation rules remain unchanged.

Restart jobs: prepare **2329851**, largest-graph pilot **2329852**, remaining
fit array **2329853**, freeze and evaluate **2329854**.

## Final validation

Correction job 2330424 exited zero. The full suite passed (137 passed, one
skipped), and the unsigned-ordering regression test passed. The before/after
audit found 49 prediction rows with corrected binary/vote top-K counts; every
AUPR/AUROC, label count and selected-edge operating point remained exactly
unchanged. Original tables are retained as historical evidence under
`evaluation_correction/original/`. Use root-level CSVs for current results.
