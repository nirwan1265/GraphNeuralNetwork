# External evaluation correction

The original scorer negated uint8 binary/vote vectors when sorting top-K.
Unsigned negation wraps around, incorrectly putting zero votes first.
`score_corrected.py` casts to float64 before descending sort. It otherwise
uses the original scorer and verifies all original prediction hashes first.
No model or frozen top-level experiment source is modified.

The correction archives the original tables in `original/`, recomputes scoring,
and asserts exact equality of all AUPR/AUROC, label counts and selected-edge
operating-point metrics. Only binary_graph and vote_count top-K counts may
change. `audit.json` records hashes and the changed-row count. The original
`results.csv` in this subfolder is historical evidence with known bad top-K
counts; use the corrected tables at the experiment root.

Run on the cluster with `sbatch evaluation_correction/rerun.sbatch` from CORGI
using the full experiment-relative script path. Job 2330424 runs the full
package tests, a focused unsigned-ordering regression test and external
evaluation only. There is no retraining or parameter selection.
