# E. coli grouped-resampling comparison

Expression-only comparison of native MultiGCN PORTIA and elastic net. Predictions
are directed throughout. No known edges are supplied to inference, aggregation,
parameter selection, or stopping rules. The gold standard is opened only by the
separate evaluator after every prediction vector has been saved and hashed.

## Fixed protocol

- DREAM5 network 3: 805 samples, 4,511 genes, 334 TFs.
- All 1,506,340 non-self TF-to-gene candidates are ranked before evaluation.
- Group by chip metadata `#Experiment`: 107 groups. All repeats, time points,
  treatments and conditions belonging to an experiment stay together.
- Seed 20261130, 12 independent subsets, 86 groups per subset, without replacement
  within each subset. Subsets overlap; they are not independent validation sets.
- Refit preprocessing and inference on each subset. No knockout annotations are
  passed to PORTIA; metadata is used only to define resampling groups.
- PORTIA 0.0.21: `method=fast`, `lambda1=0.8`, `normalize=True`; authors' default
  `lambda2=0.05`. Elastic net: `l1_ratio=0.5`, `n_alphas=50`, `eps=0.001`.
- Elastic net uses four worker threads, each with BLAS limited to one thread.
  PORTIA is limited to four BLAS threads. Both call the existing native package
  functions without changing the estimator.
- Each method's scores become average-tie ranks scaled to [0,1]. Average these
  ranks across the 12 subsets within method. Combine the two methods equally.
  Do not include the full-data fit in the resampled average, and do not re-rank
  each method's aggregate before taking the equal average.
- Six frozen predictions: original PORTIA, original elastic net, their equal
  rank average, resampled PORTIA, resampled elastic net, and their equal average.
- Primary comparison: resampled two-method average versus original PORTIA.
- Score only the explicitly labelled directed pairs, with sklearn average
  precision (called AUPR in previous results) and AUROC. This is not a claim of
  reproducing the challenge's MATLAB integration convention.
- Report 95% percentile intervals for AP differences using 1,000 paired
  source-TF cluster bootstraps, seed 20261131. These describe uncertainty
  conditional on the available gold standard, not cross-dataset generalisation.

## Reproduce

Use Python 3.12 and an isolated environment with `requirements.txt`. Full recorded
dependencies are in `environment.txt`. Replace the repository path below if needed.

```bash
python run_inference.py prepare --repo /path/to/GraphNeuralNetwork --out results
python run_inference.py infer --repo /path/to/GraphNeuralNetwork --out results
python run_inference.py aggregate --repo /path/to/GraphNeuralNetwork --out results
python evaluate_frozen.py --self-test
python evaluate_frozen.py --out results --gold '/path/to/GraphNeuralNetwork/data/e_coli/DREAM5_network_inference_challenge/Network3/gold standard/DREAM5_NetworkInference_GoldStandard_Network3.tsv'
```

Inference is resumable: completed files are checked against their SHA256 before
reuse. `prepare` refuses to overwrite an existing protocol. Use a new output
directory for a different run. `--only resample_01` runs the timing pilot; the
normal inference command reuses that completed split.

## Artifacts

- `results/protocol.json`: frozen parameters, input/source hashes, package
  versions, exact selected groups and sample indices.
- `results/candidates.npz`: gene order, TF indices and non-self candidate mask.
- `results/raw/`: all 26 raw prediction vectors and timing/warning sidecars.
- `results/predictions.npz` and `FROZEN_PREDICTIONS.json`: the six final vectors
  and integrity checks, written before evaluation.
- `results/evaluation_plan.json`: fixed metric, primary comparison and bootstrap.
- `results/comparison.csv`: final metric table and paired difference intervals.
- `results/individual_runs.csv`: descriptive individual-run scores, evaluated
  only after aggregate predictions are frozen; never used to select resamples.
- `results/evaluation_audit.json`: labelled-pair counts and scoring audit.
- `results/timings.csv`: runtime of each inference call, including score saving.
- Large prediction archives and the virtual environment are excluded by the
  experiment's `.gitignore`; compact protocol and results remain trackable.

The resampling protocol was proposed after reviewing historical E. coli results.
Consequently, this is a label-free fitting experiment on a development benchmark,
not independent evidence of generalisation. No settings are changed in response
to this run's gold-standard scores.
