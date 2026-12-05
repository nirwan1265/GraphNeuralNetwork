# Input-type selection audit

Question: were incompatible temporal algorithms included in expression-only
combinations, and do cached outputs respect input requirements?

The existing scheduler already excluded most temporal/knockout-only methods.
LEAP was incorrectly classified as steady-state, and CLI cached runs bypassed
the compatibility filter. Both are corrected. LEAP now consumes explicit
trajectories and marks outputs generated under the corrected input contract.

`audit.py` reads only `benchmarks/*/meta.json`, edge-list filenames, registry
requirements and LEAP contract markers. It does not open edge-list contents,
performance tables, expression values or gold standards. No training or
biological scoring is performed. It writes `selection_audit.csv` and
`selection_manifests.json` for all 18 stored benchmark inventories.

- `cached_methods`: all stored individual method outputs, before GCN-coverage
  matching; these counts can exceed the published matched benchmark counts.
- `compatible_methods`: methods whose declared input requirements fit the data.
- `usable_cached_methods`: also excludes legacy LEAP caches lacking the new
  ordered-trajectory contract marker.
- Each manifest lists methods and exclusion reasons explicitly.

The policy and trajectory combination rule were chosen from algorithm input
requirements, not benchmark accuracy. Historical scores and predictions remain
unchanged. This audit does not establish whether filtered ACAT improves AUPR.

From `CORGI/`, in the configured environment:

```bash
python experiments/data_type_selection_2026-12/audit.py
python -m pytest -q
```

See [usage and provenance](../../docs/DATA_TYPE_SELECTION.md).

## Audit results

| Dataset group | Stored methods per dataset | Compatible with supplied data | Usable existing caches |
|---|---:|---:|---:|
| DREAM4 multifactorial (5) | 31 | 30 | 30 |
| DREAM4 10-gene time series (5) | 39 | 39 | 38 |
| DREAM4 100-gene time series, historical tuning (5) | 37 | 37 | 36 |
| DREAM5 simulated | 29 | 28 | 28 |
| DREAM5 E. coli | 28 | 27 | 27 |
| DREAM5 yeast | 26 | 25 | 25 |

LEAP is the only stored method excluded for incompatible input requirements
in the steady-state sets. Time-series inputs are compatible with LEAP, but its
legacy cached outputs need regeneration with the corrected trajectory wrapper.
Other temporal-only methods were already absent from the steady-state inventories.
These counts refer to raw inventories before GCN-coverage matching.

Validation: **148 passed, 1 skipped** in the full repository suite, including
all 11 new selection/LEAP regression tests (Slurm job 2345577). The same 11 new
tests also passed locally, including an actual LEAP execution using the explicit
time-series input. No gold-standard scoring or model training was run.
