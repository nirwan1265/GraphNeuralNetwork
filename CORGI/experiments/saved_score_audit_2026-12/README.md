# Saved-output calibration feasibility audit

No inference, GCN, fusion, gold-standard reads, or biological evaluation.
This script reads saved original and five shuffled outputs for the same 29
algorithms, excluding GENENET from both sides as requested. It does not interpret
the five-draw diagnostic values as calibrated edge significance.

## Run on the server

The conda environment is already active; the batch job inherits it. No activation
or server push is needed. Pull is supported; if old result files block it, preserve
them before pulling using the backup instructions in the shuffle-pilot README.

```bash
cd /share/maize/ntanduk/GraphNeuralNetwork
git pull --ff-only origin main
cd CORGI
mkdir -p logs
sbatch --partition=compute --account=maize_cpu \
  experiments/saved_score_audit_2026-12/run.sbatch
```

One CPU, 4 GB, ten-minute wall limit. This is a small file-reading calculation,
not another 150-task array. It does not change original inputs, predictions or
the existing pilot protocol, and refuses to overwrite its own output directory.

After completion:

```bash
cat experiments/saved_score_audit_2026-12/artifacts/AUDIT_REPORT.md
```

## Inputs and provenance

- Observed lists: `gcn_features_2026-12/artifacts/dream4_mf100_1/lists/`.
  Verify against that experiment's `records/.../inputs.json`.
- Baseline vectors/pairs: the same snapshot's `predictions/raw__METHOD.npy`
  and `pairs.npz`, verified against `records/.../frozen.json`.
- Null lists: `shuffle_runtime_pilot_2026-12/artifacts/tasks/NNN/run/lists/`.
  Verify identity, success, protocol hash, and output hash for all 145 included tasks.
- Original expression hash must match the pilot's frozen expression hash.
- Relevant current wrapper source must match the pilot's recorded source hash.
  Original historical inference code/environment equality cannot be established
  solely from cached-output hashes, and is explicitly not claimed.
- Candidate pairs must reproduce the fixed 4,950-pair upper triangle, with
  float32 zero-fill and max(A->B,B->A) exactly matching each saved baseline vector.
- No fallback to a different observed run, member subset, or new inference when
  inputs are missing. Input problems stop with an explicit error.

## Outputs

All output files are under this experiment's ignored `artifacts/` directory:

- `AUDIT_REPORT.md`: concise comparison and limitations.
- `audit_summary.csv`: all-pair and common-present comparisons; top-100/500/1000
  saturation diagnostics including boundary ties; constant-null and missing-pair counts.
- `score_distributions.csv`: min/quartiles/median/95th/99th/max for each original
  and shuffled network; separate explicit-zero and omitted-pair counts.
- `diagnostic_tie_counts.csv`: counts for each of the six possible `(1+b)/6`
  diagnostic values, using null >= observed. No edge significance claims.
- `wrapper_review.csv` and `wrapper_source_excerpts.md`: manually reviewed
  export contracts plus relevant source lines, read as text without executing wrappers.
- `members.txt`, `manifest.json`: fixed membership, consumed-file hashes, and audit code hash.

28/29 included wrappers independently min-max scale their network scores at
export. INFERELATOR instead exports library combined confidences, whose upstream
normalization/filtering remains unresolved here. Separate scaling is not by
itself proof that a permutation statistic is invalid, but original pre-export
magnitudes are generally unavailable. The audit describes the saved statistic
and does not claim to recover lost absolute evidence or establish null validity.

Zero-filled comparisons reproduce the baseline; they do not establish that
omitted pairs had true zero association. Common-present results are a descriptive
sensitivity check and are selection-biased, not an alternative validated test.

**Stop after reviewing this audit.** It never submits 100 shuffles or changes the
package default. Any later calibrated-vs-rank ACAT comparison must use identical
algorithm members on both sides and separately address null validity/resolution.

## Validation

Full package suite: **159 passed, 1 skipped**, four existing numeric warnings,
with OMP/OpenBLAS/MKL/LOKY thread limits set to one on the development Mac.
New tests cover directional-max alignment, omitted versus stored-zero pairs,
strict null comparisons and tied top-k boundaries, empty/common-support cases,
and a complete synthetic 29-member saved-file audit with hash-tamper detection.
The batch script passes `bash -n`. No real-data audit or inference was launched
while preparing this code.
