# CORGI

**C**auchy-c**O**mbined **R**elational **G**raph **I**nference of gene regulatory
networks (formerly MultiGCN).

CORGI runs many GRN inference algorithms (33 on expression data, 42 with a time
series), trains a relational graph autoencoder (R-GCN) on all their networks at
once, and combines every algorithm's scores and its reconstruction with ACAT,
the Cauchy combination test. No known regulatory edges are used anywhere.

```bash
pip install corgi-grn            # (once published; for now: pip install -e .)
corgi run expression.csv --all --regulators tfs.txt
```

Every GRN inference algorithm captures a different partial view of the
regulatory structure, with its own blind spots. CORGI runs many of them,
learns a graph representation from each, and fuses the results into a single
continuous network — recovering edges that no individual algorithm proposed.

**36 algorithms across 10 methodological families**, behind one interface. No
dependency on any external orchestration tool.

```python
from corgi import CORGI

model = CORGI(methods=["GENIE3_ET", "CLR", "ARACNE", "PPCOR"], top_x=0.10)
model.infer("expression.csv")
scores = model.fit_predict()
print(model.evaluate("goldstandard.csv"))
```

---

## The model: a joint multi-relational graph autoencoder

The core of CORGI is a **graph autoencoder (GAE)**: it compresses every gene
into a short vector that summarises its position in the network, then rebuilds
the network from those vectors. Pairs of genes that the rebuilt network scores
highly but the input lacked are the model's predicted new edges.

**One model, many graphs.** Every inference algorithm gives its own graph over
the same genes. CORGI does not train one model per graph. It puts them all
into a single graph with one *edge type per algorithm* and trains one model on
it. Each gene gets **one** vector that has to explain every algorithm's graph at
once, so the model is forced to keep the structure the algorithms share - which
is where the new edges come from.

**Input graphs.** Each node is a gene. For each algorithm, edges are its own
strongest gene-gene pairs (top 10% of pairs, ranked within that algorithm, so
algorithms on different score scales get graphs of the same size). Every gene
starts with a one-hot identity vector as its feature, so the model learns from
network structure alone.

**Encoder.** Two relational graph convolution layers (R-GCN). In each one,
every gene updates its vector from its neighbours, with separate weights for
each edge type. Those weights are built from 8 shared *bases*, so the edge
types share parameters instead of each learning in isolation.

| Layer | Size | Extras |
|---|---|---|
| RGCNConv 1 | n genes -> 32 | ReLU, dropout |
| RGCNConv 2 | 32 -> 16 | - |

**Embeddings.** The encoder's output is a 16-number vector `z` for every gene.

**Decoder.** One DistMult decoder per algorithm scores every gene pair:
`s_r(i, j) = sigma(sum_k z_ik * R_rk * z_jk)`, where `R_r` is a learned 16-number
vector for algorithm `r`. The gene vectors are shared; `R_r` captures how
algorithm `r` reads them.

**Training.** For every algorithm, its edges are positives and an equal number
of randomly drawn gene pairs (redrawn each epoch) are negatives; binary
cross-entropy, averaged over algorithms. Adam, learning rate 0.01, 300 epochs,
3 random seeds averaged. Do not train longer or widen the embedding: both lower
the training loss and lower accuracy, because a model that can rebuild every
graph exactly has memorised them instead of keeping what they share.

**Output (default, `combine="acat"`).** Every algorithm contributes two
members: its raw scores and the model's reconstruction of it. Each member's
scores are turned into rank p-values and combined with ACAT (the Cauchy
combination test, Liu & Xie 2020), equal weights, no gold standard. The output
is -log10 of the combined p-value for every gene pair (rank-based, not a
calibrated test); a cutoff is applied only if a binary network is needed.

Why this default: of 12 combinations tested (raw / reconstruction / both /
merged x vote / rank-average / ACAT) none was best on every benchmark. This
one was never below 92% of the best:

| AUPR | DREAM4 (mean of 5) | DREAM5 *E. coli* | DREAM5 network 1 |
|---|---|---|---|
| **raw + reconstruction, ACAT (default)** | 0.161 | 0.108 | 0.290 |
| previous default (`combine="blend"`) | 0.172 | 0.088 | 0.269 |
| best of the 12 on that benchmark | 0.172 | 0.117 | 0.309 |
| PORTIA alone | 0.102 | 0.122 | 0.372 |

`combine="blend"` (the previous default: agreement-weighted reconstructions
blended 50/50 by rank with the raw rank-average) is still best on small
networks such as DREAM4.

**On DREAM4** (5 networks of 100 genes, 23 algorithms):

| | AUPR | AUROC |
|---|---|---|
| Rank-average of raw scores, no model | 0.149 | 0.719 |
| One GCN autoencoder per algorithm (previous model) | 0.158 | 0.701 |
| **Joint model (default)** | **0.171** | **0.722** |

The joint model beat the per-algorithm model on all five networks, including
two held out from tuning. The previous model is still available as
`model="separate"`; its 3-layer GCN encoder and bilinear + distance decoders
are documented in `corgi/models/`.

```python
CORGI()                                   # joint model, ACAT combination
CORGI(combine="blend")                    # previous default, best on DREAM4
CORGI(model="separate", combine="blend", fusion_weights="flat", input_blend=0)   # original
```

See [`docs/REJECTED.md`](docs/REJECTED.md) for every alternative that was
tested and did worse.

---

## Python: one call, or three steps

```python
import corgi

# X: n genes x m samples (numpy array, or DataFrame with gene ids as the index)
edges = corgi.infer_grn(X, genes=gene_ids, regulators=tf_ids)   # everything in one call

# ... or step by step
nets  = corgi.run_algorithms(X, genes=gene_ids, regulators=tf_ids, methods="all")
#       {algorithm: genes x genes DataFrame}; methods="GENIE3_ET,CLR" for some
recs  = corgi.reconstruct(nets, regulators=tf_ids)       # the R-GCN: {algorithm: reconstructed matrix}
final = corgi.combine(nets, gcn=True, regulators=tf_ids) # ACAT over raw + R-GCN matrices
```

`combine()` takes any networks: CORGI's, a cluster run's (`corgi.combine("results/x/lists")`,
a folder of `GRN_<name>.csv`), or other tools' matrices or edge lists.

| `combine(...)` | Members combined |
|---|---|
| `gcn=True` (default) | each network's raw scores **and** its R-GCN reconstruction (trains the R-GCN) |
| `gcn=False` | the given matrices only - any matrices work, no model |
| `reconstructions=recs` | raw + reconstructions you already have from `reconstruct()` |

`method="acat"` (default), `"rank_average"` or `"vote"`. Returns a ranked edge
list (regulator, target, score, rank), or a genes x genes matrix with
`as_matrix=True`.

**Reproducibility.** The R-GCN starts from random weights, so it is trained
`iterations` times (seeds 0, 1, 2, ...) and averaged. With the same seed the
result repeats exactly, and the order the algorithms are listed in does not
matter. Default 3 trainings; `iterations=10` is steadier (AUPR spread across
seed sets 0.007 vs 0.011 on a DREAM4 network) and is what the HPC scripts use.

## Choosing algorithms (command line)

```bash
corgi run expr.csv --all                  # every algorithm that fits the data (default)
corgi run expr.csv --steady-state         # the 33 expression-only algorithms
corgi run expr.csv --timeseries-only --time-series ts.csv    # the 9 time-series ones
corgi run expr.csv -a GENIE3_ET,CLR,PCACMI                   # individual algorithms
corgi run expr.csv --steady-state -a SWING --time-series ts.csv   # mix groups and names
corgi run expr.csv --all --skip-slow      # leave out slow ones (TIGRESS, BNLEARN, ...)
corgi run expr.csv --all --containers     # add the 5 MATLAB container tools
corgi list                                # every algorithm, its group and parameters
```

## Run every algorithm on a Slurm cluster

[`hpc/`](hpc/README.md) runs each algorithm as its own Slurm job, then the
R-GCN + ACAT combination, then scoring. It includes a tested conda
environment (Python + R) and DREAM4 / DREAM5 benchmark preparation.

```bash
bash hpc/setup.sh                       # once, login node
                                        # 18 DREAM4/DREAM5 datasets are in benchmarks/
sbatch hpc/check.sh                     # smoke test on DREAM4 network 1
bash hpc/submit_all.sh                  # one job per dataset: algorithms + R-GCN
bash hpc/combine_all.sh                 # afterwards: ACAT + AUPR table
cat results/summary.csv
```

## Install

```bash
pip install -e .            # core pipeline
pip install -e ".[dev]"     # + test suite
```

`torch-geometric` must match your torch/CUDA build — see the
[official install guide](https://pytorch-geometric.readthedocs.io/en/latest/install/).

Six algorithms run immediately with no further setup. The rest need their own
runtime:

| Runtime | Count | Requirement |
|---|---|---|
| Python | 6 | nothing beyond core dependencies |
| R | 19 | `Rscript` on PATH + the relevant CRAN/Bioconductor packages |
| Docker | 10 | `docker pull` only |
| Isolated | 1 | Docker (dependencies cannot share the interpreter) |

`corgi plan --all` reports exactly which are runnable on your machine before
you start a long job.

### R packages

```r
BiocManager::install(c("minet", "CeTF", "KBoost", "networkBMA"))
install.packages(c("bc3net", "c3net", "LEAP", "ppcor", "GeneNet",
                   "G1DBN", "bnlearn"))
```

### Docker algorithms

JUMP3, NARROMI, GRNVBEM, PLSNET, CMI2NI, PCACMI, LOCPCACMI and RSNET are MATLAB
tools; PIDC and PUC are Julia. **You do not need MATLAB or Julia** — they ship
as prebuilt images compiled against the free MATLAB Compiler Runtime:

```bash
docker pull adriansegura99/geneci_infer-network_pidc:4.0.0
```

CORGI pulls on demand. On Apple Silicon these are `linux/amd64` images and
run under emulation — slower, but they work.

---

## Usage

```python
model = CORGI(
    methods=["GENIE3_RF", "GENIE3_ET", "CLR", "ARACNE", "MRNET", "PPCOR"],
    top_x=0.10,
    epochs=300,
)

print(model.plan())          # what will run, and whether it can

model.infer("expression.csv", skip_failures=True)
scores = model.fit_predict()

model.save()                 # fused network
model.save_matrices()        # per-algorithm weight matrices
print(model.per_algorithm_scores("goldstandard.csv"))
```

Everything at once:

```python
model = CORGI(all_methods=True)
```

Already have inferred networks? Skip inference entirely:

```python
model.load("path/to/lists", expression_file="expression.csv")
model.fit_predict()
```

CLI:

```bash
corgi list                    # the algorithm catalogue
corgi plan --all              # what can run here
corgi run expression.csv --all -c config.yaml --gold-standard gs.csv
```

Two ways to combine the algorithms:

| `--model` | What it does | Where it has been best |
|---|---|---|
| `joint` (default) | one relational GCN over every algorithm's top edges; raw scores and reconstructions combined by ACAT (`--combine acat`, default) or the previous 50/50 blend (`--combine blend`) | ACAT: never below 92% of the best combination on DREAM4, *E. coli*, DREAM5 network 1. Blend: DREAM4 0.172 AUPR |
| `vote` | each algorithm votes for its top `--vote-depth` x #genes pairs; no training | DREAM5 E. coli: 0.105 AUPR (joint model 0.087) |

Both are label-free: no known regulatory edges are used.

### Parameters

Algorithm parameters are flat and namespaced by the originating **package**:

```python
CORGI(
    methods=["GENIE3_ET", "ARACNE", "BNLEARN"],
    genie3_ntrees=1000,          # -> tree ensemble size
    minet_estimator="pearson",   # -> shared by ARACNE/CLR/MRNET/MRNETB
    bnlearn_algorithm="tabu",
    top_x=0.10,                  # unprefixed -> pipeline config
)
```

Everything is validated before any algorithm runs, so a typo or out-of-range
value fails immediately rather than being silently ignored.
`model.describe_params()` lists every tunable for your selection.

---

## Input formats

**Expression** — genes × samples CSV, gene ids in column 1, sample ids in the
header. Each algorithm declares the orientation its library expects and the
wrapper transposes as needed.

**Time series** — first column `time`, remaining columns genes. A time value
that does not increase marks the start of a new experiment. Required by
DYNGENIE3, NETWORKBMA, SCANBMA, G1DBN, TDARACNE, SWING, JUMP3 and GRNVBEM,
which model expression *change* and cannot run on steady-state data:

```python
model.infer("expression.csv", time_series="timeseries.csv")
```

DREAM4 users: `corgi.data.dream4.to_time_series()` converts the standard
`*_exp.csv` layout.

**Knockout experiments** — one row per single-gene knockout, genes as
columns; either DREAM layout (row k = knockout of gene k) or a first column
`knockout` naming the gene. Kept separate from the expression file so the
algorithms that use them know which gene was knocked out. Required by
KO_ZSCORE (null-mutant Z-score), used by PORTIA:

```python
model = CORGI(methods=["PORTIA", "KO_ZSCORE", ...])
model.infer("expression.csv", knockouts="knockouts.tsv")
```

DREAM4 users: `corgi.data.dream4.prepare_insilico(folder)` turns an
*In Silico Size 100* download into `expression.csv` (wild type, knockdowns,
time points), `timeseries.csv` and `knockouts.tsv`.

**Gold standard** — genes × genes matrix or 3-column edge list. Auto-detected.

**Edge lists** — headerless `source,target,confidence` with *continuous*
scores. The loader rejects files whose confidence column has ≤2 distinct
values, since a pre-binarised file silently invalidates any threshold work
downstream.

---

## Adding an algorithm

One entry in `corgi/registry.py`. Nothing else changes:

```python
register(AlgorithmSpec(
    name="MYMETHOD",
    runtime=Runtime.PYTHON,
    script="python/MYMETHOD.py",
    library="mypackage",
    install="pip install mypackage",
    orientation=Orientation.GENES_ROWS,
    family="regression",
    param_prefix="mymethod",
    params={"ntrees": ParamSpec("ntrees", 500, int, minimum=1)},
    vendored=False,
))
```

The wrapper must write `GRN_MYMETHOD.csv` — headerless, 3 columns, continuous
scores — into the output folder given as its second argument.

---

## Notes on results

CORGI is an *ensemble* method, and ensemble size is not monotonic: below
roughly eight algorithms the fusion degrades, because near-identical inputs
give the model nothing to triangulate. Running three related algorithms and
concluding the method underperforms is a common mistake. Use a spread of
families.

Report AUROC and AUPR on the continuous output, before any cutoff.

---

## Future work: transcription factor (TF) information

For datasets that come with a TF list — the DREAM5 networks do — every true
regulatory edge starts at a TF. In DREAM5 *E. coli* (network 3), 334 of 4,511
genes are TFs and all 141 regulators in the gold standard are on the list, which
shrinks the candidate pairs from ~20 million to ~1.5 million. That makes the TF
list a hard constraint worth using at two levels.

### Level 1 — in each algorithm

- **Natively supports a regulator list:** GENIE3 / GENIE3_ET / GRNBOOST2 (our
  code), DYNGENIE3, TIGRESS, INFERELATOR, plus our ELASTICNET, PLSNET and
  NONLINEARODES — easy, just restrict the predictors. KBOOST and SWING may
  support it; to be checked.
- **No concept of a regulator** (ARACNE, CLR, MRNET, PEARSON, WGCNA, PIDC,
  PUC): these are symmetric, so just keep the TF → gene rows afterwards.

### Level 2 — in the GCN

Three options, ranked by how easy they are to explain:

1. **Constrain training and output to TF → gene pairs.** Right now negative
   sampling draws random pairs, most of which are gene → gene pairs that are
   trivially false in DREAM5 — so the model learns from easy, uninformative
   negatives. Drawing negatives only from TF → gene pairs makes the training
   objective match the actual task. This is the most promising option, and it
   is a one-sentence explanation in a methods section.
2. **Directionality comes for free.** The GCN graph is undirected, which is a
   known weakness. With a TF list, any edge between a TF and a non-TF must point
   from the TF. Only TF ↔ TF pairs stay ambiguous.
3. **A TF flag as a node feature.** The model learns *something* about TFs, but
   it is hard to say what. Keep as an ablation only.

**Planned test:** a 2×2 ablation on DREAM5 — TF information at inference
(yes / no) × in the GCN (yes / no) — to show where the gain comes from. Planned
API: `CORGI(methods=[...], regulators="transcription_factors.tsv")`.
Use the TF *list* only; feeding known edges (e.g. from RegulonDB) into the model
would leak the answer into the evaluation.

---

## Attribution

Several R wrappers are adapted from
[GENECI](https://github.com/AdrianSeguraOrtiz/GENECI) (MIT, © 2022 Adrián
Segura Ortiz), and the Docker images for the MATLAB and Julia algorithms are
GENECI's. Algorithm implementations themselves are installed from their own
upstream sources under their own licenses and are **not** redistributed here.
See `THIRD_PARTY_NOTICES.md`, and cite the original algorithm papers for
whichever methods you use.

## License

MIT — see `LICENSE`.
