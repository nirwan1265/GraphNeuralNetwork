# CORGI

Gene regulatory network inference by combining multiple algorithms. **Our best overall result is filtered raw ACAT**, which combines algorithm rankings after filtering methods for the input data type. GCN reconstruction remains an optional comparison.

## Results

**Each cell is AUPR / AUROC. Higher is better for both.** Bold marks the best shown value for each metric in that dataset, including ties, using unrounded scores. All 13 datasets are shown individually; no dataset averages.

| Dataset | Filtered raw ACAT (ours) | Filtered GCN + ACAT (ours) | GENIE3-RF | GRNBoost2 | PORTIA | CLR | ARACNE | Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DREAM4 MF100 · 1 | 0.2296 / 0.7436 | 0.2168 / 0.7431 | **0.2541** / **0.7545** | 0.2455 / 0.7345 | 0.2039 / 0.7065 | 0.2149 / 0.6865 | 0.1752 / 0.6119 | 0.1961 / 0.7379 |
| DREAM4 MF100 · 2 | 0.2667 / **0.7073** | 0.2472 / 0.6581 | 0.2709 / 0.6909 | 0.2398 / 0.6738 | 0.2136 / 0.6737 | 0.1987 / 0.6898 | 0.1553 / 0.5724 | **0.2724** / 0.7007 |
| DREAM4 MF100 · 3 | 0.3817 / **0.7555** | 0.3373 / 0.7459 | **0.3858** / 0.7505 | 0.3818 / 0.7544 | 0.3381 / 0.7474 | 0.3327 / 0.7322 | 0.3363 / 0.6672 | 0.3420 / 0.7494 |
| DREAM4 MF100 · 4 | **0.3484** / 0.7472 | 0.3319 / 0.7445 | 0.3428 / **0.7597** | 0.3460 / 0.7569 | 0.3380 / 0.7497 | 0.3311 / 0.7153 | 0.2796 / 0.6439 | 0.3045 / 0.7408 |
| DREAM4 MF100 · 5 | 0.3361 / **0.7627** | 0.3023 / 0.7434 | **0.3392** / 0.7580 | 0.3209 / 0.7515 | 0.2288 / 0.7008 | 0.3221 / 0.7311 | 0.3055 / 0.6537 | 0.2155 / 0.7475 |
| DREAM4 TS10 · 1 | 0.6581 / 0.7601 | **0.6962** / **0.8182** | 0.6543 / **0.8182** | 0.6370 / 0.8157 | 0.3782 / 0.5934 | 0.5320 / 0.6035 | 0.4944 / 0.5934 | 0.5358 / 0.6313 |
| DREAM4 TS10 · 2 | 0.5242 / **0.7299** | 0.5249 / 0.7193 | 0.4891 / 0.6872 | 0.4568 / 0.6791 | 0.3518 / 0.4947 | 0.4035 / 0.6136 | 0.3414 / 0.5053 | **0.5393** / 0.7273 |
| DREAM4 TS10 · 3 | 0.5769 / **0.7696** | 0.5859 / 0.7488 | 0.5625 / 0.6959 | **0.5947** / 0.6982 | 0.4828 / 0.5622 | 0.4773 / 0.6463 | 0.4817 / 0.5933 | 0.5381 / 0.6889 |
| DREAM4 TS10 · 4 | **0.5224** / 0.7727 | 0.4744 / 0.7323 | 0.4994 / **0.7904** | 0.4902 / **0.7904** | 0.4161 / 0.6288 | 0.4104 / 0.6818 | 0.4334 / 0.6566 | 0.4525 / 0.6540 |
| DREAM4 TS10 · 5 | **0.8368** / 0.8904 | 0.8184 / 0.8824 | 0.7964 / **0.9144** | 0.7683 / 0.8984 | 0.3586 / 0.6524 | 0.6827 / 0.7674 | 0.5412 / 0.7246 | 0.6945 / 0.8102 |
| DREAM5 simulated | 0.2775 / 0.8093 | 0.2654 / **0.8348** | 0.2901 / 0.8307 | 0.3289 / 0.8301 | **0.3716** / 0.8102 | 0.2221 / 0.7402 | 0.0957 / 0.5538 | 0.1893 / 0.7646 |
| DREAM5 E. coli | 0.1076 / 0.6632 | 0.0962 / 0.6514 | 0.0992 / **0.6900** | 0.1049 / 0.6809 | **0.1219** / 0.6463 | 0.0603 / 0.5892 | 0.0283 / 0.5131 | 0.0671 / 0.6134 |
| DREAM5 yeast | 0.0252 / **0.5646** | 0.0243 / 0.5442 | 0.0225 / 0.5442 | 0.0224 / 0.5460 | **0.0294** / 0.5561 | 0.0211 / 0.5211 | 0.0175 / 0.5005 | 0.0204 / 0.5315 |

MF100 = DREAM4 multifactorial, 100 genes; TS10 = DREAM4 time series, 10 genes. AUPR is average precision. Both CORGI variants use the same eligible algorithms on each dataset.

## Overall ranks — lower is better

![AUPR rank sums across 13 datasets, lower is better: filtered raw ACAT 59, GENIE3-RF 75, GRNBoost2 87, filtered GCN + ACAT 105, Pearson 189, PORTIA 202, CLR 211, ARACNE 288.5.](docs/figures/benchmark_rank_sums.png)

Ranks are calculated against all **29 methods** in the published comparison on each of the same 13 datasets, then summed. The chart shows the eight methods above. **Filtered raw ACAT ranks first overall**, though it does not win every dataset.

No known regulatory edges were used for training, algorithm selection or tuning. These are previously examined development benchmarks: DREAM4 uses undirected pairs; DREAM5 uses directed TF→target pairs and scores only explicitly labelled pairs. ACAT outputs are rank-based scores, not calibrated significance probabilities.

[Full benchmark results](docs/BENCHMARK_RESULTS_2026-12.md) · [Evaluation protocol and saved results](experiments/filtered_gcn_acat_2026-12/README.md)

<!-- COVID_RESULTS_START -->
## COVID-positive network

Filtered raw ACAT combines **21 algorithms** on **1,682 genes** from COVID-positive day 0/3/7 samples. After study QC and averaging duplicate patient/day samples, this run uses **590 observations from 297 patients**. dynGENIE3 uses the 205 patients with repeated visits; the other methods use pooled expression. No GCN or known regulatory edges were used in this run.

![Top 50 ranked COVID network predictions: 42 genes and 50 directed edges. Orange marks the top 10; gray marks ranks 11–50.](experiments/covid_positive_longitudinal_2026-12/published/top50_cytoscape.png)

**Top 50 predictions, involving 42 genes.** Orange arrows are the top 10; gray arrows are ranks 11–50. Arrows show predicted orientation, not confirmed regulation.

### Top 10 edges and algorithm support

**Support means the edge is in an algorithm’s top 10 ordered non-self pairs with a positive score. All ties at the tenth position are included, so a tied list can contain more than 10 edges.** Ranks are calculated within each algorithm, not from ACAT. A range such as 1–2 gives the exact positions occupied by equal scores; no arbitrary ordering is imposed within ties. Undirected methods contribute the same association in both directions, so their support does not establish direction. Counts are out of all 21 methods, including correlated methods.

| ACAT rank | Predicted edge | ACAT score | Algorithms with this edge in their top 10 (rank) | Total |
|---:|---|---:|---|---:|
| 1 | IGLL5 → IGLC1 | 6.0470 | ARACNE (1–2), C3NET (1–2), CLR (3–4), CMI2NI (9–10), DYNGENIE3 (7), ELASTICNET (1), GENIE3_ET (2), GENIE3_RF (2), GRNBOOST2 (10), INFERELATOR (1), MRNET (1–2), MRNETB (1–2), NARROMI (2), PCACMI (7–8), PEARSON (3–4), PORTIA (1) | **16/21** |
| 2 | IGLC1 → IGLL5 | 5.8518 | ARACNE (1–2), C3NET (1–2), CLR (3–4), CMI2NI (9–10), DYNGENIE3 (6), ELASTICNET (5), GENIE3_ET (7), INFERELATOR (3), MRNET (1–2), MRNETB (1–2), NARROMI (3), PCACMI (7–8), PEARSON (3–4), PORTIA (2) | **14/21** |
| 3 | C1QC → C1QB | 5.7391 | CLR (1–2), DYNGENIE3 (1), GENIE3_ET (1), GENIE3_RF (4), GRNBOOST2 (1) | **5/21** |
| 4 | C1QB → C1QC | 5.6429 | CLR (1–2), DYNGENIE3 (5), ELASTICNET (6), GENIE3_ET (3), GENIE3_RF (1), GRNBOOST2 (2), INFERELATOR (6), TIGRESS_LITE (5) | **8/21** |
| 5 | OAS3 → OAS2 | 5.6114 | ANOVA (2), ARACNE (5–6), C3NET (5–6), CMI2NI (3–4), MRNET (5–6), MRNETB (5–6), PCACMI (1–2), PEARSON (1–2) | **8/21** |
| 6 | OAS2 → OAS3 | 5.5450 | ANOVA (7), ARACNE (5–6), C3NET (5–6), CMI2NI (3–4), MRNET (5–6), MRNETB (5–6), PCACMI (1–2), PEARSON (1–2) | **8/21** |
| 7 | IFIT3 → RSAD2 | 5.5395 | ANOVA (6), ARACNE (3–4), C3NET (3–4), CMI2NI (1–2), INFERELATOR (10), MRNET (3–4), MRNETB (3–4), PCACMI (3–4) | **8/21** |
| 8 | RSAD2 → CMPK2 | 5.5319 | ANOVA (1), ARACNE (7–8), C3NET (7–8), INFERELATOR (2), MRNET (7–8), MRNETB (7–8), PEARSON (5–6) | **7/21** |
| 9 | RSAD2 → IFIT3 | 5.5148 | ARACNE (3–4), C3NET (3–4), CMI2NI (1–2), INFERELATOR (9), MRNET (3–4), MRNETB (3–4), PCACMI (3–4) | **7/21** |
| 10 | AC136475.9 → AC136475.5 | 5.3936 | DYNGENIE3 (9), ELASTICNET (2), GENIE3_ET (5), GENIE3_RF (5), INFERELATOR (4), NARROMI (6), PPCOR (3–4) | **7/21** |

### Exact ranks in every algorithm

Columns refer to the ACAT edge numbers above. Lower ranks are better. Bold marks top-10 support, including boundary ties. A tied range is the first through last position for that score; average ranks are also saved in the CSV.

| Algorithm | Edge 1 | Edge 2 | Edge 3 | Edge 4 | Edge 5 | Edge 6 | Edge 7 | Edge 8 | Edge 9 | Edge 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANOVA | 392 | 87 | 4961 | 4137 | **2** | **7** | **6** | **1** | 16 | 608 |
| ARACNE | **1–2** | **1–2** | 467–468 | 467–468 | **5–6** | **5–6** | **3–4** | **7–8** | **3–4** | 95–96 |
| C3NET | **1–2** | **1–2** | 339–340 | 339–340 | **5–6** | **5–6** | **3–4** | **7–8** | **3–4** | 81–82 |
| CLR | **3–4** | **3–4** | **1–2** | **1–2** | 923–924 | 923–924 | 1067–1068 | 885–886 | 1067–1068 | 115–116 |
| CMI2NI | **9–10** | **9–10** | 7003–7004 | 7003–7004 | **3–4** | **3–4** | **1–2** | 19–20 | **1–2** | 605–606 |
| DYNGENIE3 | **7** | **6** | **1** | **5** | 2646 | 9543 | 838 | 16 | 2267 | **9** |
| ELASTICNET | **1** | **5** | 20 | **6** | 801 | 798 | 239 | 228 | 259 | **2** |
| GENIE3_ET | **2** | **7** | **1** | **3** | 1069 | 565 | 3132 | 300 | 351 | **5** |
| GENIE3_RF | **2** | 14 | **4** | **1** | 81 | 444 | 990 | 196 | 3129 | **5** |
| GRNBOOST2 | **10** | 52 | **1** | **2** | 6693 | 405 | 103 | 4041 | 750 | 68 |
| INFERELATOR | **1** | **3** | 24 | **6** | 13 | 1137 | **10** | **2** | **9** | **4** |
| KBOOST | 5501 | 4265 | 4568 | 5743 | 758–766 | 1427–1432 | 2413–2416 | 3186–3188 | 1887–1890 | 5894 |
| MRNET | **1–2** | **1–2** | 339–340 | 339–340 | **5–6** | **5–6** | **3–4** | **7–8** | **3–4** | 81–82 |
| MRNETB | **1–2** | **1–2** | 1529–1530 | 1529–1530 | **5–6** | **5–6** | **3–4** | **7–8** | **3–4** | 147–148 |
| NARROMI | **2** | **3** | 39 | 60 | 14 | 12 | 11 | 13 | 22 | **6** |
| PCACMI | **7–8** | **7–8** | 4511–4512 | 4511–4512 | **1–2** | **1–2** | **3–4** | 11–12 | **3–4** | 419–420 |
| PEARSON | **3–4** | **3–4** | 3045–3046 | 3045–3046 | **1–2** | **1–2** | 11–12 | **5–6** | 11–12 | 277–278 |
| PORTIA | **1** | **2** | 751 | 290 | 62 | 65 | 116 | 68 | 81 | 23 |
| PPCOR | 2004199–2004200 | 2004199–2004200 | 1185–1186 | 1185–1186 | 1206123–1206124 | 1206123–1206124 | 965593–965594 | 1553493–1553494 | 965593–965594 | **3–4** |
| TIGRESS_LITE | 22 | 59 | 37–38 | **5** | 2425–2623 | 3814–4112 | 9514–10291 | 3062–3296 | 4129–4424 | 148–150 |
| WGCNA | 131–132 | 131–132 | 10797–10798 | 10797–10798 | 153–154 | 153–154 | 159–160 | 181–182 | 159–160 | 276701–276702 |

ACAT scores are uncalibrated rank-based scores. These networks are exploratory predictions within the preselected upregulated gene set; no COVID regulatory gold standard was used, and no COVID AUPR/AUROC or validated-edge claim is made.

[Top-10 support table](experiments/covid_positive_longitudinal_2026-12/published/top10_algorithm_support.csv) · [Per-algorithm ranks and scores](experiments/covid_positive_longitudinal_2026-12/published/top10_algorithm_ranks.csv) · [Top-50 edge list](experiments/covid_positive_longitudinal_2026-12/published/top50_edges.csv) · [Run protocol](experiments/covid_positive_longitudinal_2026-12/README.md)
<!-- COVID_RESULTS_END -->
## Use the raw ACAT combination

The API's GCN option is still enabled by default. Set `gcn=False` explicitly for raw ACAT:

```python
from corgi import run_algorithms, combine

networks = run_algorithms(
    "expression.csv", methods="steadystate", output_dir="inference"
)
edges = combine(networks, method="acat", gcn=False)
```

## Installation

CORGI runs 48 algorithms: 24 in Python, 19 in R, 5 MATLAB tools in containers
(optional). One conda environment holds Python and R together. Install on a
machine with internet; on a cluster, use a login node.

Replace the two placeholder paths with your own:

| Placeholder | What it is | Example |
|---|---|---|
| `/path/to/apps` | where the environment goes (~5 GB; not a small home directory) | `/usr/local/usrapps/<group>/<user>` |
| `/path/to/work` | where you clone the code and run jobs | `/share/<group>/<user>` |

```bash
# 1. Get the code
cd /path/to/work
git clone https://github.com/nirwan1265/GraphNeuralNetwork.git
cd GraphNeuralNetwork/CORGI

# 2. Conda, with downloads kept out of your home directory (home quotas are small)
module load conda                       # on a cluster; skip if conda is already on PATH
mkdir -p /path/to/apps/conda_pkgs /path/to/apps/pip_cache /path/to/work/tmp
conda config --add pkgs_dirs /path/to/apps/conda_pkgs
export PIP_CACHE_DIR=/path/to/apps/pip_cache
export TMPDIR=/path/to/work/tmp

# 3. The environment: Python 3.11, PyTorch (CPU), R 4.2 and the R packages on conda (~15-30 min)
conda env create -p /path/to/apps/corgi_env -f hpc/environment.yml
conda activate /path/to/apps/corgi_env

# 4. CORGI itself, the R packages that are not on conda, and two tools from GitHub
pip install -e ".[inference]"
Rscript hpc/install_r_extras.R          # ends with a table: every R package "ok" or "MISSING"
mkdir -p /path/to/apps/corgi_ext
git clone --depth 1 https://github.com/vahuynh/dynGENIE3 /path/to/apps/corgi_ext/dynGENIE3
git clone --depth 1 https://github.com/bagherilab/SWING   /path/to/apps/corgi_ext/SWING

# 5. Check
python -c "import corgi, torch, torch_geometric; print('ok', torch.__version__)"
corgi list | tail -3
```

**Every new session**, before using CORGI:

```bash
module load conda
conda activate /path/to/apps/corgi_env
export DYNGENIE3_PATH=/path/to/apps/corgi_ext/dynGENIE3/dynGENIE3_python   # time-series tools
export SWING_PATH=/path/to/apps/corgi_ext/SWING
```

**For the Slurm scripts** (`hpc/`), put the same paths in `hpc/config.sh` once:
`CORGI_ENV=/path/to/apps/corgi_env`, `CORGI_EXT=/path/to/apps/corgi_ext`, and
`CORGI_SIF_DIR` (only for the container tools). The jobs activate the
environment and set the two paths themselves. Then see [`hpc/README.md`](hpc/README.md).

Steps 3-4 are also what `bash hpc/setup.sh` does in one go, using the paths in
`hpc/config.sh`.

### Quick install (Python algorithms only)

No conda or R. The 24 Python algorithms and the R-GCN + ACAT combination work;
R algorithms are skipped with a note.

```bash
pip install -e ".[inference]"
```

`torch-geometric` must match your torch/CUDA build; see the
[official install guide](https://pytorch-geometric.readthedocs.io/en/latest/install/).

### What runs where

| Runtime | Count | Needs |
|---|---|---|
| Python | 24 | the conda env (or `pip install`) |
| R | 19 | the conda env + `hpc/install_r_extras.R` |
| Container (MATLAB) | 5 | Docker, or Apptainer on a cluster; optional (`--containers`) |

`corgi plan --all` reports which algorithms are runnable on the current machine.

### Troubleshooting

- **`post-link script failed for package bioconda::bioconductor-...`**: a
  bioconda data package could not download its data file (it is fetched from
  Bioconductor at install time). Remove the half-made environment
  (`rm -rf /path/to/apps/corgi_env`), take that package out of
  `hpc/environment.yml`, add it to `hpc/install_r_extras.R`, and create the
  environment again. (`grndata` is handled this way already.)
- **`MISSING` in the R table**: rerun `Rscript hpc/install_r_extras.R`. That
  algorithm is skipped until its package installs; everything else works.
- **Container tools without internet on the cluster**: see
  [`hpc/README.md`](hpc/README.md) (`save_docker_images.sh`).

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

| AUPR | DREAM4 ts100 (tuning set; mean of 5) | DREAM5 *E. coli* | DREAM5 network 1 |
|---|---|---|---|
| **raw + reconstruction, ACAT (default)** | 0.161 | 0.108 | 0.290 |
| previous default (`combine="blend"`) | 0.172 | 0.088 | 0.269 |
| best of the 12 on that benchmark | 0.172 | 0.117 | 0.309 |
| PORTIA alone | 0.102 | 0.122 | 0.372 |

`combine="blend"` (the previous default: agreement-weighted reconstructions
blended 50/50 by rank with the raw rank-average) is still best on small
networks such as DREAM4.

**On DREAM4 ts100 (tuning set)** (5 networks of 100 genes, 23 algorithms):

| | AUPR | AUROC |
|---|---|---|
| Rank-average of raw scores, no model | 0.149 | 0.719 |
| One GCN autoencoder per algorithm (previous model) | 0.158 | 0.701 |
| **Joint model (default)** | **0.171** | **0.722** |

The joint model beat the per-algorithm model on all five networks. The December
2026 protocol treats this entire family as the tuning set; these results are
not independent validation. The previous model is still available as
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
bash hpc/submit_all.sh                  # one job per algorithm per dataset (+ its GCN)
bash hpc/combine_all.sh                 # afterwards: ACAT + AUPR table
cat results/summary.csv
```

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
# Score frozen outputs separately; biological labels never enter corgi/.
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
corgi run expression.csv --all -c config.yaml
```

Two ways to combine the algorithms:

| `--model` | What it does | Where it has been best |
|---|---|---|
| `joint` (default) | one relational GCN over every algorithm's top edges; raw scores and reconstructions combined by ACAT (`--combine acat`, default) or the previous 50/50 blend (`--combine blend`) | ACAT: never below 92% of the best combination on DREAM4, *E. coli*, DREAM5 network 1. Blend: DREAM4 ts100 tuning set 0.172 AUPR |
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
