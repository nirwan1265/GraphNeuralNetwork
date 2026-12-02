# Running MultiGCN on a Slurm cluster

Every algorithm runs as its own Slurm job, so slow algorithms run side by side
instead of one after another. When they finish, one job per dataset trains the
R-GCN on all the edge lists and combines them with ACAT. A final step scores
everything against the gold standard. The gold standard is read only in that
scoring step.

```
setup.sh                  one time: conda env (Python + R), R extras, source clones
prepare_benchmarks.py     DREAM4 1-5 and DREAM5 networks 1, 3, 4 -> benchmarks/
check.sh                  smoke test: every algorithm on DREAM4 network 1
submit.sh                 job per (dataset, algorithm) -> combine -> score
score_benchmarks.py       AUPR / AUROC per algorithm and for MultiGCN
config.sh                 paths, partition, time and memory limits: edit this
```

## 1. Set up (login node, once)

```bash
git clone https://github.com/nirwan1265/GraphNeuralNetwork.git
cd GraphNeuralNetwork/MultiGCN
git checkout joint-rgcn
nano hpc/config.sh          # set MULTIGCN_ENV (env is ~5 GB), partition/account if needed
bash hpc/setup.sh
```

`setup.sh` creates the conda environment from `environment.yml` (Python 3.11,
PyTorch CPU, R 4.2, and every R package available on conda). It then installs
the R packages that aren't on conda (LEAP, G1DBN, networkBMA, tigress), clones
dynGENIE3 and SWING, and prints which R algorithms are ready. It needs
internet, so run it on a login node.

DYNUGENE needs your local copy of dynUGENE:
`DYNUGENE_SRC=/path/to/dynUGENE Rscript hpc/install_r_extras.R`.

## 2. Benchmarks

Copy the DREAM data to the cluster, then:

```bash
python hpc/prepare_benchmarks.py \
    --dream4 /path/to/Database.DREAM4 \
    --dream5 /path/to/DREAM5_network_inference_challenge \
    --out benchmarks
```

| Dataset | Genes x samples | Regulators | Scored as |
|---|---|---|---|
| `dream4_1` ... `dream4_5` | 100 x 210 (time series) | all genes | every pair, undirected |
| `dream5_net1_insilico` | 1,643 x 805 | 195 TFs | TF -> gene, gold-standard pairs |
| `dream5_net3_ecoli` | 4,511 x 805 | 334 TFs | TF -> gene, gold-standard pairs |
| `dream5_net4_yeast` | 5,950 x 536 | 333 TFs | TF -> gene, gold-standard pairs |

Your own data uses the same layout: `benchmarks/<name>/expression.csv` (genes
x samples, first column gene ids) plus an optional `regulators.txt` (one gene
id per line) and `meta.json` (`{"eval": "directed", "time_series": false}`).
Without a `gold.*` file, skip the scoring step.

## 3. Smoke test

```bash
sbatch hpc/check.sh         # ~1-2 h; or `bash hpc/check.sh` on an interactive node
cat logs/check_*.out
```

Runs each algorithm on DREAM4 network 1 and prints `ok` / `FAILED` per
algorithm, then the combined score. Fix anything that failed before the big run
(the per-algorithm log is in `logs/check_<ALG>.log`).

## 4. Run everything

```bash
bash hpc/submit.sh                          # all 8 datasets, Python + R algorithms
bash hpc/submit.sh --datasets dream4_1,dream5_net3_ecoli
bash hpc/submit.sh --algorithms PORTIA,GENIE3_ET,CLR
bash hpc/submit.sh --containers             # also the MATLAB/container algorithms
```

`submit.sh` submits:
1. **Fast algorithms**: a job array, one task per (dataset, algorithm). About 200 tasks.
2. **First combine**: runs after (1) and gives a first result using the fast algorithms.
3. **Slow algorithms**: TIGRESS, BNLEARN, GLASSO, PIDC, PUC, PLSNET, NONLINEARODES, BC3NET; time series G1DBN, SWING, SCANBMA (needs >6 GB even at 100 genes), TDARACNE. About 85 tasks with a long time limit.
4. **Final combine**: runs after (1) and (3), whether they succeeded, failed or ran out of time.

Every combine uses whatever edge lists exist, so an algorithm that fails or
times out is simply left out. Watch progress with:

```bash
squeue -u $USER
cat results/status.tsv          # dataset, algorithm, ok/FAILED, seconds
cat results/summary.csv         # AUPR: every algorithm and MultiGCN, every dataset
```

Rerunning `submit.sh` skips finished (dataset, algorithm) pairs. To recombine
by hand, for example after a slow algorithm finally finishes:
`sbatch --array=1-8 hpc/combine.sbatch jobs/datasets.txt`.

## What runs where

| Runtime | Algorithms | Needs |
|---|---|---|
| Python | ANOVA, ELASTICNET, GENIE3_ET/RF, GRNBOOST2, PORTIA, PEARSON, WGCNA, TIGRESS_LITE, INFERELATOR, PLSNET, NONLINEARODES, GLASSO, PIDC, PUC; time series: DYNGENIE3, SWING, SCODE, SINCERITIES | conda env |
| R | ARACNE, CLR, MRNET, MRNETB, C3NET, BC3NET, PCIT, KBOOST, LEAP, TIGRESS, BNLEARN, PPCOR, GENENET; time series: NETWORKBMA, SCANBMA, TDARACNE, G1DBN, DYNUGENE | conda env + `install_r_extras.R` |
| Container | MEOMI, NARROMI, CMI2NI, PCACMI, LOCPCACMI, RSNET; time series: JUMP3, GRNVBEM | `--containers`, Apptainer |

Time-series algorithms run only on DREAM4, the only benchmark here with a time
series. Knockout methods are left out: the benchmark is expression only.

**Containers (experimental).** HPC clusters have Apptainer rather than Docker.
MultiGCN pulls each image once into `$MULTIGCN_SIF_DIR` (several GB each: put it
on scratch) and finds the image's working directory automatically. This path
hasn't been tested on a cluster yet. Try `check.sh --containers` first. If an
image fails to find its scripts, set `MULTIGCN_CONTAINER_WORKDIR`.

## Using it on your own matrix (Python)

```python
import multigcn

# n genes x m samples: numpy array (+ gene ids) or DataFrame (index = gene ids)
edges = multigcn.infer_grn(X, genes=gene_ids, regulators=tf_ids,
                           methods="local", output_dir="my_run")
edges.head()     # regulator, target, score, rank
```

To combine edge lists produced on the cluster:
`multigcn.infer_grn("my_run/expression.csv", regulators=tf_ids, methods="cached", use_cached=True, output_dir="my_run")`.

Defaults: R-GCN over every algorithm's top edges, then ACAT over the raw scores
and the reconstructions. With regulators, edges are directed (regulator ->
target). Above 1,000 genes, each input graph keeps an average of 2 edges per
gene.

## Tested

The conda environment was built from `environment.yml` and every R wrapper was
run on DREAM4 network 1. Python algorithms, DYNGENIE3 and SWING (from fresh
clones) were also run. The Slurm scripts themselves still need a first run on
the cluster: start with `check.sh`.
