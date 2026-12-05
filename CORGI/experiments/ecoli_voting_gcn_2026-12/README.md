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

Pending the full fixed comparison. No biological scoring has yet been performed
for this experiment.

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
