# Consensus GCN and weighted ACAT: multifactorial development pilot

## Question and scope

Does one GCN trained on an ACAT consensus add useful information to the raw
ensemble? Do agreement weighting, redundancy correction or unsupported-member
filtering improve raw ACAT? User requested a cheap pilot before other datasets.

DREAM4 multifactorial 100-gene networks 1–5 only. These have already been scored
in WP2 and are **development data**, not untouched held-out evidence. No DREAM5
run, architectural sweep, gold-based tuning or package-default change is part
of this pilot. This implements the WP4 experiment, not full HPC/CLI integration.

## Fixed before predictions and biological scoring

Use the exact WP2 frozen inputs and 31 matched raw algorithms per dataset;
check the raw baseline bit-for-bit against WP2. No algorithm is selected based
on its biological score. All methods use the same eligible unordered pairs.

1. **raw_acat:** equal-weight ACAT over the raw algorithms.
2. **agreement_acat:** weighted Cauchy sum using the package's existing
   `agreement_weights(power=2)` on raw inputs. Weight is positive rank agreement
   with the other methods' mean ranking, squared and normalized. This is not
   a calibrated estimate of algorithm accuracy.
3. **redundancy_acat:** rank correlations over all eligible pairs; weight of
   method i is proportional to `1 / (1 + sum[j!=i] max(rho_ij,0)^2)`.
   Similar methods share influence. An exact duplicate block of otherwise
   uncorrelated rankings receives one independent method's total weight.
   This does not guarantee a noisy isolated method deserves greater weight.
4. **supported_acat:** remove a method only if its rank correlation with every
   other method is nonpositive; equal-weight ACAT over the survivors.
   Correlations with absolute value <1e-12 are numerical zero. If no methods
   survive, retain all and record this fallback. No tunable cutoff.
5. **consensus_only:** one GAE on the raw ACAT top-10% graph (495 unordered
   pairs), using identity features, binary edges, symmetric positive adjacency
   with self-loops, 3 layers (32,32,16), dropout .01, 300 epochs, learning rate
   .01, weight decay 1e-8. Average bilinear and distance decoders, then average
   seeds 0/1/2. Uses the existing `fit_graph`; no new model or tuning grid.
6. **raw_plus_consensus_gcn:** raw algorithms plus that single reconstruction
   as one equal-weight ACAT member (32 members, not 31 reconstructions).
7. **raw_plus_acat_consensus:** raw algorithms plus the untrained raw ACAT
   consensus as one equal-weight member. This controls for counting a derived
   consensus twice. Improvement over raw alone would not establish GCN value.

Separate seed predictions are retained and scored as diagnostics. No best seed
is selected. Weights, survivors, input member lists and correlations are saved.
`protocol.json` fixes configuration, provenance and implementation hashes before
training. All five datasets' predictions are frozen and sealed before the
separate scoring process reads gold. Score all seven variants regardless of
outcome. Report mean AUPR, all five paired differences, AUROC and TP/FP/FN.
For the GCN, compare both raw ACAT and the untrained-consensus control.
No follow-up parameter changes based on this table.

## Reproduction

From `CORGI/`, activate `/usr/local/usrapps/maize/ntanduk/corgi_env` before Python.
The job runs the full tests and the pilot method tests before predictions:

```bash
sbatch --partition=compute --account=maize_cpu --cpus-per-task=1 --mem=4G \
  --time=00:15:00 --output=experiments/consensus_acat_pilot_2026-12/run.log \
  experiments/consensus_acat_pilot_2026-12/run.sbatch
```

This consumes existing WP2 frozen inputs on HPC. Prepared-cache hashes and the
WP2 implementation fingerprint must still match; fail rather than silently
recompute or mix inputs. `run_pilot.py prepare` and `run` refuse to overwrite
an existing protocol or completed frozen predictions. Gold is opened only in
`score.py`. Large prediction arrays stay under ignored `artifacts/` on HPC.

## Results

Completed one fixed run on all five multifactorial networks. All input
baselines matched WP2 bit-for-bit. All predictions were frozen before biological
scoring. Job 2326445 and its script exited zero. No settings were changed after
seeing the scores; the numerical audit below occurred before any pilot fitting.

| Variant | Mean AUPR | Change vs raw | Networks better than raw | Mean AUROC |
|---|---:|---:|---:|---:|
| Raw ACAT | 0.312446 | +0.000000 | 0/5 | 0.743541 |
| Agreement-weighted ACAT | 0.318287 | +0.005841 | 4/5 | 0.743650 |
| Redundancy-weighted ACAT | 0.276251 | -0.036195 | 0/5 | 0.737076 |
| Remove unsupported members | 0.312446 | +0.000000 | 0/5 | 0.743541 |
| Consensus GCN alone | 0.173810 | -0.138637 | 0/5 | 0.721715 |
| Raw + consensus GCN | 0.312048 | -0.000398 | 3/5 | 0.745535 |
| Raw + untrained ACAT consensus | 0.312446 | +0.000000 | 0/5 | 0.743541 |

Per-network AUPR (all results retained, no network excluded):

| Network | Raw ACAT | Agreement weighted | Redundancy weighted | Raw + consensus GCN | GCN alone |
|---|---:|---:|---:|---:|---:|
| dream4_mf100_1 | 0.229689 | 0.230056 | 0.206182 | 0.230220 | 0.125338 |
| dream4_mf100_2 | 0.266344 | 0.276635 | 0.232378 | 0.268622 | 0.179808 |
| dream4_mf100_3 | 0.381618 | 0.391703 | 0.335502 | 0.377820 | 0.180942 |
| dream4_mf100_4 | 0.348118 | 0.362829 | 0.301592 | 0.348173 | 0.200641 |
| dream4_mf100_5 | 0.336461 | 0.330213 | 0.305603 | 0.335403 | 0.182320 |

### Findings and limits

- **Agreement-weighted ACAT is the only positive mean result:** +0.005841
  AUPR (about +1.9% relative), better on 4/5 networks and worse on network 5.
  Across the five separate top-100 lists it finds 267 true edges vs 256 for
  raw ACAT (500 total selected pairs); at top 500 per network, 470 vs 460.
  This is modest development evidence, not a significance or generalization claim.
- **Consensus GCN adds no mean AUPR gain:** raw + one reconstruction changes
  0.312446 to 0.312048, despite very small gains on three networks. The GCN
  alone is much worse (0.173810). Raw+GCN AUROC rises slightly (0.743541 to
  0.745535). Across top-100 lists it finds 254 true edges vs 256 for raw.
  No claim that every consensus-GCN configuration fails follows from one run.
- **No seed cherry-picking:** raw+GCN family mean AUPR for individual seeds
  0/1/2 is 0.312556 / 0.312432 / 0.312424. The primary result averages model
  predictions first, then fuses and scores them; it is not the mean of seed AUPRs.
  These tiny changes provide no convincing improvement over raw ACAT.
- **Redundancy correction loses on all five networks.** This particular inverse
  correlation weighting is unsupported. It can upweight weak isolated rankings;
  this result does not reject all possible ways of correcting redundant methods.
- **The strict unsupported-member rule is inactive:** every method has at least
  one positively correlated partner on every network. No methods were removed,
  and no fallback was needed. The result cannot establish whether a more
  aggressive filter works; no post-result threshold search was performed.
- **The untrained-consensus control preserves the raw ranking exactly.** This is
  expected: the added ACAT consensus rank contributes a monotonic function of
  the original Cauchy sum. It supplies no new ordering information. It checks
  the combination implementation; the GCN must improve the ordering to add value.

Weights and rank correlations are in each dataset's `weights.json`. Agreement
weighting favors methods such as PEARSON, CMI2NI, PCACMI and TIGRESS, while
PPCOR and LEAP receive small weights. Agreement is not biological confidence:
these preferences may be wrong on other families, particularly real data.

The next justified experiment is the **unchanged agreement-weighted ACAT rule**
on another family, without tuning its power or removing methods after seeing
that family's labels. No DREAM5 run was launched, no default was changed, and
no extra GCN configuration was tried in this pilot. All five networks were
previously examined, so even the 4/5 gain remains development evidence.

Runtime: 33.7 seconds summed across five fitting/freezing stages. The successful
one-CPU Slurm job took 1m58s including tests, environment startup, preparation,
training and separate scoring (36 seconds queue wait excluded). Tests:
**137 passed, 1 skipped** in the package suite; **7 passed** in pilot method tests.

Artifacts: `results.csv` includes all seven primary variants and six seed
rankings per dataset, AUROC and TP/FP/FN at 100/500/1000/2000. `aupr.csv` and
`summary.csv` contain the main tables. `protocol.json`, `FROZEN_ALL.json`,
`records/*/frozen.json` and `execution.json` record settings, hashes and jobs.


## Pre-run numerical audit

Initial job 2326358 stopped at the full-test gate before any pilot predictions
or labels: the old WP2 sparse/dense test expected two separate three-epoch Adam
fits to match within 2e-5. On compute node c207n13 the expression+identity case
differed by up to 0.004573. Previous login-node runs had passed.

Synthetic audit 2326403 used identical features, parameters and negative pairs.
Initial float32 embeddings were identical and first gradients differed by at
most 5.96e-8. Adam amplified roundoff in `conv2.bias` immediately before BatchNorm:
parameter differences reached 0.0130 after three updates despite training
embedding differences below 3e-7. In float64, gradient differences were around
1e-16 and the largest parameter difference was 3.06e-10. See
`sparse_numerical_audit.json` and `diagnose_sparse.py`.

The test now checks exact feature equality and forward/backward equivalence at
fixed weights in both train/eval modes, plus a separate same-seed sparse-training
repeatability check. No package model code, optimizer or experiment settings
changed. This corrects an overstrong test of optimizer trajectory equivalence;
it does not establish that sparse/dense training is numerically interchangeable
across hardware. WP2's frozen outputs and scores remain unchanged.

## Subsequent fixed-rule DREAM5 follow-up

The recommended agreement-weighted rule was subsequently tested unchanged on
all three DREAM5 networks: AUPR 0.275083 → 0.278317 (simulated),
0.107332 → 0.099872 (E. coli), 0.025296 → 0.022083 (yeast). It did not improve
both real datasets, so the multifactorial gain does not support a general-default
claim. No additional GCN run or parameter sweep was part of that comparison.
See [the separate experiment](../agreement_acat_dream5_2026-12/README.md).
