# Unchanged agreement-weighted ACAT on DREAM5 (December 2026)

## Question

Does the exact agreement-weighted ACAT rule from the multifactorial pilot
improve the raw ensemble on DREAM5? The multifactorial mean AUPR was 0.318287
versus raw ACAT 0.312446 (4/5 paired wins). User authorized this follow-up on
DREAM5, without another tuning round.

## Protocol fixed before predictions and scoring

- Datasets: DREAM5 net1 simulated, net3 E. coli, net4 yeast. These benchmarks
  were already inspected in WP2; report them as development evidence, not
  untouched confirmation. All three results must be reported.
- Reuse WP2's frozen raw input vectors, genes and TF candidate pairs, with
  exactly the same matched members within each dataset: 29 / 28 / 26.
  Verify the equal-weight baseline bit-for-bit against frozen WP2 predictions.
- Compare only raw equal-weight ACAT and agreement-weighted ACAT. No GCN
  fitting, density sweep, filtering, new member selection or default change.
- Call the package's actual `agreement_weights(power=2, symmetric=False)` on
  the directed raw matrices. Weight is max(Spearman correlation to the other
  members' mean rank, 0)^2, normalized across members, with the existing
  uniform fallback if all weights vanish. Agreement uses the same positive
  union support as the original function. No calibrated accuracy claim.
- Import `weighted_acat` unchanged from the multifactorial pilot. For ACAT,
  rank each raw vector over ALL eligible TF-to-target candidate pairs, not
  just labelled pairs, then combine the Cauchy transforms using those weights.
- Calculate weights separately from each dataset's raw inputs with the same
  fixed rule. Do not transfer fitted weights between different member sets,
  adjust the exponent, or use biological labels to select weights.
- Preserve direction: A→B and B→A are distinct; no symmetrization. All three
  prediction sets and their weights are hashed/frozen before scoring opens
  biological labels. The separate scorer verifies the complete seal first.
- Score only explicitly labelled 0/1, off-diagonal eligible pairs. Unlabelled
  pairs are not counted as negatives. Report AUPR, AUROC, TP/FP/FN at top
  100/500/1,000/2,000 labelled pairs and true/false edges gained/lost vs raw.
- No post-score changes or winner-only reporting. The outcome cannot justify
  another round of tuning on these same biological scores.

## Execution

Activate `/usr/local/usrapps/maize/ntanduk/corgi_env` outside Python. From CORGI:

```bash
sbatch --partition=compute --account=maize_cpu --cpus-per-task=1 --mem=32G \
  --time=00:20:00 --output=experiments/agreement_acat_dream5_2026-12/run.log \
  experiments/agreement_acat_dream5_2026-12/run.sbatch
```

One CPU thread; datasets processed sequentially. The memory allocation allows
using the original dense-matrix agreement function without substituting an
approximate rule. This is combination/scoring work, not model training.
Package tests and the pilot's weighted-ACAT tests must pass before predictions.
The script runs `prepare`, `run`, then the separate `score.py` process. It
refuses to overwrite an existing protocol or completed prediction freeze.
Arrays stay in ignored `artifacts/` on HPC; manifests and results are committed.

## Results

Completed all three networks with the unchanged power-2 agreement rule. All
predictions were frozen before scoring, and every equal-weight raw baseline
matched WP2 bit-for-bit. No post-result settings were changed.

| Dataset | Raw ACAT AUPR | Agreement-weighted AUPR | Difference | Raw AUROC | Weighted AUROC |
|---|---:|---:|---:|---:|---:|
| dream5_net1_insilico | 0.275083 | 0.278317 | +0.003234 | 0.808870 | 0.812850 |
| dream5_net3_ecoli | 0.107332 | 0.099872 | -0.007460 | 0.663974 | 0.665473 |
| dream5_net4_yeast | 0.025296 | 0.022083 | -0.003212 | 0.565712 | 0.545119 |

Top 1,000 explicitly labelled TF→target pairs:

| Dataset | Raw TP / FP / FN | Weighted TP / FP / FN |
|---|---|---|
| dream5_net1_insilico | 666 / 334 / 3346 | 666 / 334 / 3346 |
| dream5_net3_ecoli | 272 / 728 / 1794 | 245 / 755 / 1821 |
| dream5_net4_yeast | 52 / 948 / 3888 | 38 / 962 / 3902 |

### Verdict

The rule improves AUPR slightly on the simulated network (**1/3 wins**) but
loses on both real networks. The multifactorial gain does not support agreement
weighting as a general default. This experiment is evidence against that
universal-default claim, not a claim that weighting never helps.

At top 1,000 on E. coli, weighting gains 10 true edges but loses 37 (net −27);
on yeast it gains 3 but loses 17 (net −14). Simulated DREAM5 gains and loses 45
true edges each. Full gained/lost true and false counts are in `edge_changes.csv`.
These are counts within the labelled evaluation subset, not precision over all
unlabelled proposals. E. coli AUROC increases slightly while AUPR and top-1,000
TP decrease; report both rather than claiming every metric worsened.

The learned-from-input agreement weights emphasize PEARSON, CMI2NI and PCACMI
on all three networks. This describes agreement, not demonstrated reliability.
E. coli gives zero weight to GENENET, KBOOST and NONLINEARODES through the
pre-existing clipping rule; no separate filtering decision was made. All raw
members remain in the recorded input sets. Weight distributions are saved in
`records/<dataset>/weights.json`. They were computed without biological labels.

No model code, package defaults or GCN settings changed. The appropriate
baseline remains raw equal-weight ACAT for these comparisons. No further
weighting exponent, member filter or GCN run was tried after seeing these scores.
The previous consensus GCN result remains the five-network multifactorial pilot;
this experiment did not test consensus GCN on DREAM5.

### Completion and validation

Job **2326806**, script exit **0**. One CPU, 3m09s wall time including tests,
environment startup, all predictions and scoring; 9s queue wait excluded.
Prediction/freezing stages took 6.75s (simulated), 38.81s (E. coli) and 50.15s
(yeast). Package tests: **137 passed, 1 skipped**. Unchanged pilot method tests:
**7 passed**. All three manifests were sealed and verified before the scorer
read any gold-standard file. Directed TF candidate restriction and explicit
0/1 label masking match WP2.

`results.csv` contains AUROC and all requested fixed-budget counts; `aupr.csv`
contains paired AUPR changes. Input provenance, rule/source hashes and prediction
hashes are in `protocol.json`, `FROZEN_ALL.json` and `records/*/frozen.json`.
These are previously examined development benchmarks. There is no claim of
statistical significance or independent confirmation.


## Separate GCN training-data question (read-only coverage check)

No GCN was trained in this DREAM5 comparison. The earlier consensus-GCN pilot
already ran on five multifactorial networks: raw + consensus GCN mean AUPR
0.312048 versus raw ACAT 0.312446. WP2 also tested density and normalization
for per-algorithm GCNs, not a grid of consensus GCNs.

All genes are present as nodes in the GCN. Increasing density changes selected
edges, not the node count. The current degree formula is a global budget
`round(degree * n_genes / 2)`, not a guaranteed per-gene neighbour count.
Using the frozen raw ACAT rankings without reading biological labels:

| Consensus graph | Selected pairs | Genes without a selected incident edge |
|---|---:|---:|
| Each mf100 network, top 10% | 495 | 0 of 100, in all five networks |
| E. coli, degree 2 (candidate graph only; no GCN fitted here) | 4,511 | 1,891 of 4,511 |
| E. coli, degree 4 (candidate graph only; no GCN fitted here) | 9,022 | 894 of 4,511 |

The E. coli graphs give all 334 candidate TFs at least one outgoing selected
edge, but only 2,513 / 3,582 genes receive an incoming edge at degree 2 / 4.
An isolated gene remains a node, can have a self-loop and can participate in
sampled negative pairs; it lacks selected algorithm-derived neighbours.
This identifies a coverage limitation, not evidence that forcing additional
edges improves biological accuracy. No construction or parameter was changed
based on this check. Reproduction details and input hashes: `graph_coverage.json`.

Expression inputs already include 805 samples for E. coli (4,511 genes), 805
for simulated DREAM5 (1,643 genes), and 536 for yeast (5,950 genes); mf100 has
100 samples and 100 genes per network. Counts do not establish sufficiency.
Independent informative expression observations and extra inferred edges are
different forms of data; extra predictions may repeat correlated errors.
