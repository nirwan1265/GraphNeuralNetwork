# Algorithm selection by input type

CORGI selects algorithms by their input requirements, never by gold-standard
scores or by how well they performed on a benchmark.

| Supplied data | Eligible methods |
|---|---|
| Unordered / steady-state expression | General expression methods and methods that support a steady-state mode |
| Expression plus ordered time series | The above, plus temporal methods such as dynGENIE3, SWING, G1DBN, NETWORKBMA, SCANBMA and LEAP |
| Expression plus labelled knockout experiments | The above compatible methods, plus methods requiring knockout inputs |

General expression methods remain eligible on time-series data: they use the
expression matrix without exploiting its time order. A TF list constrains
candidate regulators; it does not turn an unordered matrix into time-series data.
The DREAM5 inputs in this benchmark have TF lists but no time-series view.

## What changed

Most temporal and knockout methods were already gated. The correction is:

- LEAP is now classified as requiring ordered time/pseudotime input. Its
  lag-based association is not applicable to arbitrary column order.
- CLI, Python API and HPC job selection share the same compatibility policy.
  Cached outputs no longer bypass the CLI filter. An incompatible method
  explicitly requested by name fails clearly instead of disappearing silently.
- `algorithm_selection.json` records compatible methods, exclusion reasons and
  the actual fusion members. HPC jobs write `selection/<dataset>.json`; the
  cached HPC combiner writes its manifest beside the combined scores.
- LEAP now reads the supplied `time` + genes CSV, treats each time reset as a
  separate trajectory, and combines unscaled trajectory scores before final
  scaling. It never makes a lagged comparison across trajectory boundaries.
  Each trajectory needs at least four finite, ordered measurements.
- Old LEAP caches are not relabelled as valid ordered-input results. New outputs
  carry `GRN_LEAP.input_contract.txt`; legacy outputs must be regenerated.

The LEAP classification follows its [original paper](https://doi.org/10.1093/bioinformatics/btw729).
No accuracy-based pruning was added. Existing slow/container controls still
apply separately.

## Use

```bash
# Select compatible expression-only methods and save their edge lists.
corgi run expression.csv --steady-state --skip-slow --no-fuse -o steady_run

# Add temporal methods when ordered measurements exist.
corgi run expression.csv --all --time-series timeseries.csv --skip-slow --no-fuse -o temporal_run
```

For raw ACAT in Python (without GCN training):

```python
from corgi import run_algorithms, combine

networks = run_algorithms("expression.csv", methods="steadystate", skip_slow=True,
                          output_dir="steady_run")
edges = combine(networks, method="acat", gcn=False)
edges.to_csv("steady_run/raw_acat.csv", index=False)
```

Pass `time_series="timeseries.csv"` with `methods="all"` for temporal data.
DREAM4 time-encoded expression headers are detected and converted automatically.
Generic columns are not assumed to represent time or pseudotime.

For existing HPC raw edge lists, apply the filter and write **new** outputs:

```bash
python hpc/combine_variants.py --gcn none --methods acat \
  --output-subdir fused_data_type_filtered
```

The combiner uses benchmark metadata, restricts registered methods, preserves
TF direction and writes the final member list. Unknown custom matrix names
are recorded as unclassified; their input requirements remain the caller's
responsibility. `--no-data-aware` exists only for reproducing historical
combinations. Low-level `combine()`/`reconstruct()` accept caller-supplied
networks and cannot infer the data type that originally produced them.

For legacy LEAP inference caches, explicitly set `overwrite_inference=True`
in the Python inference API after supplying valid temporal input. Do not copy
an input-contract marker onto an old prediction file. Historical GCN
reconstructions are not retrained by filtering raw members: use `--gcn none`
for a clean filtered raw-ACAT comparison.

## Benchmark provenance

Original benchmark tables and frozen predictions remain preserved. The filtered
raw-ACAT comparison has now been run once on all 13 development datasets using
the fixed policy above. All new predictions were frozen before separate gold
scoring; no member selection or tuning used those scores.

See the [full filtered ACAT results](FILTERED_ACAT_RESULTS_2026-12.md) and
[protocol, hashes and member lists](../experiments/filtered_acat_2026-12/README.md).
AUPR improved on 8/13 datasets and decreased on 5/13. With the original reference
set held fixed, raw ACAT's rank sum improved from 54 to 51.

The earlier [selection audit](../experiments/data_type_selection_2026-12/README.md)
reads only dataset metadata and cached-file names/contracts, never gold standards
or performance tables. Its inventory counts precede GCN-coverage matching; the
new comparison deliberately keeps the original matched benchmark member sets
before applying the filter.
