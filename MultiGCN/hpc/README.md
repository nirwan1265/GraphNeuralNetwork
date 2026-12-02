# Running MultiGCN on a Slurm cluster

**One dataset = one node = one job** (`run_dataset.sbatch`). The job runs
every algorithm on the node, several at once, each with its own share of the
CPUs. It then trains the R-GCN on all the edge lists, combines them with ACAT,
and scores the result if the dataset has a gold standard. The gold standard is
read only in that last step. An algorithm that fails, or runs past its time
limit (`ALG_TIMEOUT`, default 60 h), is left out, and the rest still get
combined.

The alternative (`submit.sh`) gives every algorithm its own Slurm job.

```
run_dataset.sbatch        one dataset, one node, one job (algorithms -> combine -> score)
pull_containers.sh        one time, only for --containers: images -> .sif (login node)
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

Either untar the prepared bundle (`tar xzf multigcn_benchmarks.tar.gz` in this
folder), or build it from the DREAM files:

```bash
python hpc/prepare_benchmarks.py \
    --dream4 /path/to/Database.DREAM4 \
    --dream4-multifactorial /path/to/DREAM4_InSilico_Size100_Multifactorial \
    --dream4-gold /path/to/DREAM4_Challenge2_GoldStandards \
    --dream5 /path/to/DREAM5_network_inference_challenge \
    --out benchmarks
```

18 datasets:

| Datasets | Data | Genes x samples | Regulators | Scored as |
|---|---|---|---|---|
| `dream4_ts10_1` ... `_5` | DREAM4 time series (simulated) | 10 x 105 | all genes | every pair, undirected |
| `dream4_ts100_1` ... `_5` | DREAM4 time series (simulated) | 100 x 210 | all genes | every pair, undirected |
| `dream4_mf100_1` ... `_5` | DREAM4 multifactorial (simulated, steady state) | 100 x 100 | all genes | every pair, undirected |
| `dream5_net1_insilico` | DREAM5 network 1 (simulated) | 1,643 x 805 | 195 TFs | TF -> gene, gold-standard pairs |
| `dream5_net3_ecoli` | DREAM5 network 3, *E. coli* | 4,511 x 805 | 334 TFs | TF -> gene, gold-standard pairs |
| `dream5_net4_yeast` | DREAM5 network 4, *S. cerevisiae* | 5,950 x 536 | 333 TFs | TF -> gene, gold-standard pairs |

DREAM5 data are expression compendia, not time series. Network 2 (*S.
aureus*) is left out, as in the official DREAM5 scoring: its gold standard is
not reliable. Time-series algorithms run only on the DREAM4 time-series sets.
`results/summary.csv` also averages each DREAM4 set's 5 networks
(`dream4_ts10 mean`, `dream4_ts100 mean`, `dream4_mf100 mean`).

## 3. Smoke test

```bash
sbatch hpc/check.sh         # ~1-2 h; or `bash hpc/check.sh` on an interactive node
cat logs/check_*.out
```

Runs each algorithm on DREAM4 time series network 1 (100 genes) and prints `ok` / `FAILED` per
algorithm, then the combined score. Fix anything that failed before the big run
(the per-algorithm log is in `logs/check_<ALG>.log`).

## 4. Run: one job per dataset

```bash
sbatch hpc/run_dataset.sbatch dream4_ts100_1                 # one dataset
for d in $(ls benchmarks); do sbatch -J "$d" hpc/run_dataset.sbatch "$d"; done   # all 18
sbatch hpc/run_dataset.sbatch dream5_net3_ecoli --containers
```

The job asks for a whole node (`--exclusive --mem=0`, 3 days). Settings in
`config.sh`: `PARALLEL_ALGS` (algorithms at once, default 4) and `ALG_TIMEOUT`.
Output goes to `results/<dataset>/`: `fused_edges.csv`, `lists/` (one edge
list per algorithm), `status.tsv` (ok / FAILED / TIMEOUT and seconds per
algorithm), `scores.csv`, plus `results/summary.csv` across datasets. If the
node is hard to get, swap `--exclusive --mem=0` for, say, `--cpus-per-task=32
--mem=128G`.

## 4b. Alternative: one job per algorithm

```bash
bash hpc/submit.sh                          # all 18 datasets, Python + R algorithms
bash hpc/submit.sh --datasets dream4_ts100_1,dream5_net3_ecoli
bash hpc/submit.sh --algorithms PORTIA,GENIE3_ET,CLR
bash hpc/submit.sh --containers             # also the MATLAB/container algorithms
```

`submit.sh` submits:
1. **Fast algorithms**: a job array, one task per (dataset, algorithm). About 420 tasks.
2. **First combine**: runs after (1) and gives a first result using the fast algorithms.
3. **Slow algorithms**: TIGRESS, BNLEARN, GLASSO, PIDC, PUC, PLSNET, NONLINEARODES, BC3NET; time series G1DBN, SWING, SCANBMA (needs >6 GB even at 100 genes), TDARACNE. About 185 tasks with a long time limit.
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
`sbatch --array=1-18 hpc/combine.sbatch jobs/datasets.txt`.

## What runs where

| Runtime | Algorithms | Needs |
|---|---|---|
| Python | ANOVA, ELASTICNET, GENIE3_ET/RF, GRNBOOST2, PORTIA, PEARSON, WGCNA, TIGRESS_LITE, INFERELATOR, PLSNET, NONLINEARODES, GLASSO, PIDC, PUC; time series: DYNGENIE3, SWING, SCODE, SINCERITIES | conda env |
| R | ARACNE, CLR, MRNET, MRNETB, C3NET, BC3NET, PCIT, KBOOST, LEAP, TIGRESS, BNLEARN, PPCOR, GENENET; time series: NETWORKBMA, SCANBMA, TDARACNE, G1DBN, DYNUGENE | conda env + `install_r_extras.R` |
| Container | MEOMI, NARROMI, CMI2NI, PCACMI, LOCPCACMI, RSNET; time series: JUMP3, GRNVBEM | `--containers`, Apptainer |

Knockout methods are left out: the benchmark is expression only.

**Containers (optional, experimental).** These 8 are slow MATLAB tools and
have added nothing so far (MEOMI, the only one in our DREAM4 runs, was dropped
by the coverage filter on all 5 networks), so the default skips them. To use
them anyway: with no Docker, MultiGCN runs the images with Apptainer, loading
`APPTAINER_MODULE` (default `apptainer/1.4.2-1`). Each image becomes a `.sif`
in `$MULTIGCN_SIF_DIR` (several GB each: use scratch).
- If the cluster can reach Docker Hub: `bash hpc/pull_containers.sh` on a login node.
- If it can't: on your laptop with Docker, run `bash hpc/save_docker_images.sh`,
  copy `docker_images/*.tar` into `$MULTIGCN_SIF_DIR` on the cluster, then run
  `bash hpc/pull_containers.sh`. It builds each `.sif` from its `.tar` with no internet.

This hasn't been tested on a cluster yet, so try `sbatch hpc/check.sh --containers`
first. If an image can't find its scripts, set `MULTIGCN_CONTAINER_WORKDIR`.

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
run on DREAM4 network 1. `run_dataset.sbatch` was run end to end on
`dream4_ts100_1`, `dream4_ts10_1` and `dream4_mf100_1`. Python algorithms, DYNGENIE3 and SWING (from fresh
clones) were also run. The Slurm scripts themselves still need a first run on
the cluster: start with `check.sh`.
