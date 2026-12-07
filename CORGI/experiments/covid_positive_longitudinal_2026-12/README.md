# COVID-positive longitudinal networks

**Completed: 21/21 individual algorithms and equal-weight filtered raw ACAT.** The published network uses the frozen outputs; no GCN, family weighting, regulatory gold standard, permutation calibration or performance-based algorithm selection was used. Filtered raw ACAT remains the recommended combination after the matched DREAM family-weighting comparison.

See the [top-50 Cytoscape network, top-10 edges and exact per-algorithm ranks](published/README.md). This COVID application has no regulatory gold standard, so the report makes no AUPR/AUROC or validated-edge claim. The 21-method subset reflects speed, available dependencies and current wrapper compatibility; it is not every potentially compatible method in the 48-entry registry.

## Data and cohort

The repository already contains the expression matrix, DEG list and metadata in
`data/COVID19_data/`. No download is required on the server.

| Item | Prepared cohort |
|---|---:|
| Genes | 1,682 |
| COVID-positive D0/D3/D7 samples passing study QC | 593 |
| Patient/day observations after averaging duplicates | 590 |
| Patients | 297 |
| D0 / D3 / D7 observations | 283 / 190 / 117 |
| Patients with one / two / three visits | 92 / 117 / 88 |
| Patients available for temporal inference | 205 |
| Observations / within-patient intervals for temporal inference | 498 / 293 |

This is **bulk RNA-seq from enriched neutrophils**, not single-cell RNA-seq.
All 1,682 expression profiles were matched exactly, across all 781 original
sample columns, to the public TPM matrix from
[GSE212041](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212041).
`input_provenance.json` pins input hashes and the downloaded TPM checksum.
`gene_mapping.csv` records verified Ensembl identifiers and source symbols;
matching profiles resolves the four DEG/expression symbol discrepancies without
guessing aliases. All inference/output files use the Ensembl IDs.

`DEG.csv` is exactly the study's **upregulated** COVID-positive versus negative
set (`padj < .05`, positive log2 fold change), from workbook sheet
`1O-COVID+- DESeq2`. This defines a restricted subnetwork, not the whole
transcriptome. COVID status was used in that published gene selection; it is
not a regulatory-edge label. Negative subjects are not inference inputs here.

Preparation reproduces the authors' six QC filters from
[their Figure 1 code](https://github.com/lasalletj/COVID_Neutrophils/blob/main/Figure1_S1/Figure1_S1.Rmd):
`percent.mt < 20`, `Genes.Detected > 10000`, `Median.Exon.CV < 1`,
`Exon.CV.MAD < .75`, `Exonic.Rate > .25`, `Median.3..bias < .9`.
The passing sample set must match all 698 entries in `1I-Genomic Parameters`.
It then retains COVID-positive D0/D3/D7 only; negatives, healthy controls and
DE visits are excluded. All sample decisions are saved in `sample_selection.csv`.

Same-patient/day duplicates (87/D3, 154/D7, 321/D7) are averaged on the TPM
scale, then transformed with **log2(TPM+1)**. There is no interpolation or
imputation of missing visits. Batch, severity, treatment and residual cell-state
differences are not adjusted away in this first exploratory run.

## Algorithms and interpretation

**21 jobs**: ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3,
ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET,
MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, PPCOR, TIGRESS_LITE, WGCNA.

- **dynGENIE3** receives the 205 separate patient trajectories with their actual
  times (0, 3, 7). An assertion proves that serialization never crosses patient
  boundaries. It gets **no steady-state data**, avoiding the existing wrapper's
  default of also treating the expression file as steady state. Its derivatives
  describe log-transformed expression, not physical transcription/decay rates.
- The other 20 methods use all 590 observations as a pooled expression matrix.
  These methods do not
  model patient identity or temporal order; repeated observations are not
  independent subjects. Their output provides association evidence.
- Fast/local compatibility is fixed before inference. Registry-marked slow
  methods and container-only methods are excluded. GENENET remains excluded
  at the user's request. DYNUGENE and PCIT are excluded because `dynUGENE` and
  `CeTF` could not load during the server dependency check, before any inference.
  There are no knockout experiments.
- Additional temporal wrappers are excluded because their current interfaces
  have not been validated for incomplete, unequal-interval patient series with
  only two or three visits. In particular, LEAP requires at least four points,
  and flattening patients for G1DBN/SWING would create invalid transitions.
  This is an implementation/data restriction, not a claim that all those
  underlying methods are intrinsically unsuitable.
- `protocol.json` records every included/excluded method and parameter. Existing
  algorithm defaults are retained, with worker counts capped at eight. Python's
  starting seed is 777; algorithm-specific seed defaults are preserved.
  Parallel libraries may not be bitwise deterministic. Each job saves its
  runtime and output checksum; dynGENIE3 also hashes the external source file.

All genes are candidate regulators: **no external TF list or TF weights** are
used in this first run. Directional scores remain directional. Known undirected
association methods are explicitly mirrored, rather than letting their export
order create a direction. Missing entries receive zero score as in existing
raw-ACAT experiments. All 2,827,442 ordered non-self pairs are ranked.

ACAT uses the existing package's equal-weight rank transformation. The resulting
score is **not a calibrated p-value, FDR, probability of direct regulation or
proof of a COVID-specific edge**. There is no AUPR/AUROC evaluation here.
The top-1,000 file is a browsing convenience, not a significance threshold.

## Run on the server

Use your **already active environment**. These scripts neither activate an
environment nor install packages. Pull is supported on the server; push code
and later results from the Mac.

```bash
cd /share/maize/ntanduk/GraphNeuralNetwork
git pull --ff-only origin main
cd CORGI
python -m pip install 'openpyxl>=3.0.10'
bash experiments/covid_positive_longitudinal_2026-12/submit.sh \
  --partition=compute --account=maize_cpu
```

`openpyxl` is the small workbook reader missing from the checked server
environment; this installation uses your already active Python environment.

Stop if `git pull` reports conflicts; preserve existing server outputs and
resolve the dirty checkout before submitting. Do not reset/delete them.

Submission prepares and verifies the cohort, then submits **one independent
single-node job per algorithm**, each with 8 CPUs, 32 GB RAM and a 24-hour Slurm
limit (23-hour internal timeout). It does not reserve entire nodes: Slurm may
place separate jobs on the same node. Runtime is not yet measured at this
cohort size, and a registry “fast” flag does not guarantee a short run.
Task logs, job IDs and statuses remain visible if anything fails; an incomplete
submission is not automatically repeated.

Check progress:

```bash
squeue -u "$USER"
python experiments/covid_positive_longitudinal_2026-12/pipeline.py status
```

Once it reports **21/21 validated successes**, submit fusion:

```bash
sbatch --partition=compute --account=maize_cpu \
  experiments/covid_positive_longitudinal_2026-12/combine.sbatch
```

Fusion refuses missing, failed, constant, malformed or changed predictions.
Nothing is silently removed from the member set. If a job is killed by Slurm,
its saved state can remain `running`; check `sacct` and the Slurm log. Inspect
`artifacts/tasks/METHOD/algorithm.log` for failures. Preserve the failed task
directory before any explicit rerun; the runner refuses to overwrite one.
Do not change source/inputs mid-run: hashes prevent mixed protocols.

Outputs under the ignored `artifacts/` directory:

- `cohort_summary.json`, `protocol.json`, `members.txt`, `jobs.tsv`, `status.csv`.
- `inputs/`: normalized expression, trajectories, gene map and selection audit.
- `tasks/METHOD/lists/GRN_METHOD.csv`, `record.json`, `algorithm.log`.
- `combined/filtered_raw_acat.csv.gz`: full ranked directed edge list.
- `combined/top1000.csv`, `members.txt`, `manifest.json`: review/provenance files.

Keep large expression/prediction artifacts out of Git. After the run, copy
results to the Mac with rsync, review the status/manifest, and commit only small
summary evidence. No server push is needed.
