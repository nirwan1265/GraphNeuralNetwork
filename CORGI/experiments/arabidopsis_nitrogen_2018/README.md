# Arabidopsis nitrogen response: individual algorithms, then filtered raw ACAT

This run uses the user-supplied Varala et al. (2018) counts and expression-derived DEG lists. Roots and shoots are analysed separately. No GCN, regulatory gold standard, inferred reference network or TF-target list enters inference, selection or ACAT.

## Frozen input decisions

| Tissue | DEG sheet | Listed DEGs | Usable DEGs | Samples | Exclusions |
|---|---|---:|---:|---:|---|
| Roots | Table S2 | 2,681 | 2,681 | 57 | None |
| Shoots | Table S1 | 2,173 | 2,166 | 56 | Entirely missing C90-2; seven all-zero genes |

The workbook contains 2,173 shoot DEG rows, rather than the 2,174 stated in the paper. We use the supplied identifiers without inventing a missing entry. The sheet titles report FDR < 1e-4 for shoots and FDR < 0.05 for roots. Both response directions are included; no new differential-expression selection is performed.

Excluded shoot genes: AT1G70780, AT1G64140, AT1G68550, AT5G64550, AT1G48600, AT3G62420 and AT1G36730. They have zero counts in every available sample. Sample and gene exclusions are recorded in `inputs/sample_selection.csv` and `inputs/gene_selection.csv`.

1. Check the SHA-256 hashes of all three source files. Read **only Table S1 and Table S2**, never the workbook's network/TF-target tables.
2. Remove the wholly missing shoot sample; reject other unexpected missing values or invalid counts.
3. Normalize the **full count matrix before DEG selection**, separately per tissue. Over genes positive in every retained sample, estimate size factors as `exp(median(log(count) - mean(log(count), across samples)), across genes)`. This is DESeq2's standard median-of-log-ratios size-factor estimator; no DESeq2 testing or fitting is performed. Use `log2(count / size_factor + 1)`, not TPM or a variance-stabilizing transformation.
4. Select the supplied tissue-specific DEGs; exclude and record constant-expression genes.
5. Give pooled methods all available baseline, control and nitrogen samples. These are condition-response association networks, not separate treatment/control networks.
6. For dynGENIE3, average **normalized counts** by condition/time before log transformation. Use two series (control and nitrogen), with actual minutes 0, 5, 10, 15, 20, 30, 45, 60, 90 and 120. Reuse the mean baseline to start each series, but include baseline samples only once in pooled data. At shoot control 90 minutes, use the two available replicates. Destructive sampling does not track individual plants; replicate suffixes are not longitudinal subjects.

Temporal inference describes transformed-expression changes, not physical transcription/decay rates. Candidate edges are **all ordered non-self pairs among usable DEGs**, without a TF list or edge priors. Undirected outputs are mirrored; directed outputs retain their orientation. This is not yet a TF-restricted benchmark.

Sources: [original study](https://doi.org/10.1073/pnas.1721487115), [size-factor definition](https://github.com/thelovelab/DESeq2/blob/devel/man/estimateSizeFactorsForMatrix.Rd). [Source hashes](input_provenance.json) freeze the user-supplied files, versioned under `data/Corruzi_2018_raw_counts_DEG/` so that `git pull` transfers them.

## Fixed algorithms and jobs

ANOVA, ARACNE, C3NET, CLR, CMI2NI, DYNGENIE3, ELASTICNET, GENIE3_ET, GENIE3_RF, GRNBOOST2, INFERELATOR, KBOOST, MRNET, MRNETB, NARROMI, PCACMI, PEARSON, PORTIA, PPCOR, TIGRESS_LITE, WGCNA.

These are the same 21 fast methods previously runnable on the server: **42 separate jobs**, one algorithm × one tissue per job, each with its own edge list and log. Slow/container-only methods are excluded, GENENET remains excluded by request, DYNUGENE/PCIT retain known dependency exclusions, and remaining temporal wrappers do not model these unequal sampling intervals. Every exclusion and parameter is recorded in each protocol before inference.

Each algorithm job requests one node allocation, eight CPUs, 64 GB and 24 hours (23-hour worker timeout), without requesting exclusive use of the node. The environment must already be active: scripts do not activate or change it. `DYNGENIE3_PATH` defaults to the established server installation and can be overridden.

Execution, validation and ACAT reuse `experiments/covid_positive_longitudinal_2026-12/pipeline.py`, **not its cohort preprocessing**. Both scripts and package sources are hashed. Do not edit or pull changed execution code during a run. Seeds and algorithm defaults match the existing harness.

## Run on the server

With your existing `corgi_env` already active:

```bash
cd /share/maize/ntanduk/GraphNeuralNetwork &&
git pull --ff-only origin main &&
cd CORGI &&
bash experiments/arabidopsis_nitrogen_2018/submit.sh \
  --partition=compute --account=maize_cpu
```

Preparation and submission are separate from inference: this command prepares the inputs and submits 42 jobs. Accepted IDs are retained in `artifacts/jobs.tsv`; duplicate submission is refused. If submission stops partway, inspect that file and the queue before manually submitting only missing jobs. Do not delete the record and blindly resubmit.

Check progress:

```bash
squeue -u "$USER"
python experiments/arabidopsis_nitrogen_2018/pipeline.py status
```

After **21/21 succeed for each tissue**, submit two separate ACAT jobs:

```bash
bash experiments/arabidopsis_nitrogen_2018/submit_combine.sh \
  --partition=compute --account=maize_cpu
```

The readiness check refuses unfinished members. Fusion verifies output hashes and refuses partial ensembles. It uses the unchanged equal-weight raw rank ACAT rule, with no tuning, GCN, binarization or permutation calibration. Scores are uncalibrated rankings, not biological probabilities or significance values.

## Outputs

Under each of `artifacts/roots/` and `artifacts/shoots/`:

- `protocol.json`, `cohort_summary.json`, `members.txt`, `python_environment.txt`.
- `inputs/`: expression, temporal inputs, sample metadata, size factors and inclusion audits.
- `tasks/ALGORITHM/lists/GRN_ALGORITHM.csv`: individual algorithm output.
- `tasks/ALGORITHM/algorithm.log`, `record.json`: execution record and output hash.
- `combined/filtered_raw_acat.csv.gz`, `top1000.csv`, `members.txt`, `manifest.json`.

Generated artifacts are ignored by Git. Retrieve them locally by rsync after completion; push reports from the Mac, not the server. Regulatory validation will be a separate analysis of frozen outputs.

## Cytoscape top-100 figures

The frozen filtered raw ACAT top 100 ordered edges are displayed separately for [roots](published/roots/top100_cytoscape.png) and [shoots](published/shoots/top100_cytoscape.png). Roots contain 107 genes and shoots 91. Orange arrows highlight exactly ranks 1–10; gray arrows show ranks 11–100. Teal nodes use the supplied gene symbols when available, otherwise the AT locus identifier. Reciprocal predictions remain separate edges. These are candidate associations; the visual cutoff and arrow direction do not establish significance or direct regulation.

Each tissue's published directory contains `top100_edges.csv`, the PNG, an editable `.cyjs` network with final node positions, and `top100_figure_manifest.json` linking the figure to the hashed frozen top-1,000 source. `published/top100_cytoscape_style.json` records the color and width mappings. Both networks were rendered in Cytoscape 3.10.2, using Kamada–Kawai component coordinates with spacing and packing to avoid overlapping labels, rendered and exported by Cytoscape. The figures are embedded directly beside each tissue's existing tables in both repository READMEs.

To reproduce with Cytoscape running locally and its CyREST service available on port 1234, from `CORGI/`:

```bash
python experiments/arabidopsis_nitrogen_2018/render_cytoscape.py
python experiments/arabidopsis_nitrogen_2018/publish_readme.py
```

No algorithm inference, ACAT recombination, ranking changes or regulatory gold standards are involved. The renderer creates its own networks and style; existing COVID networks are preserved.

## Focused nitrogen-associated module figures

The public READMEs show a combined figure of post hoc modules selected within each frozen top 100: 7 genes/15 edges in roots and 12 genes/26 edges in shoots. All top-100 edges between the stated module genes are retained. The original full top-100 figures and ranked edge lists remain available. Sources and the biological interpretation are in `published/ROOT_MODULE.md` and `published/SHOOT_MODULE.md`; interpretation caveats are at the end of the public README section.

With Cytoscape running locally (CyREST port 1234), reproduce the figures and refresh the README blocks from the repository root:

```bash
python CORGI/experiments/arabidopsis_nitrogen_2018/render_nitrogen_modules.py
python CORGI/experiments/arabidopsis_nitrogen_2018/render_combined_module.py
python CORGI/experiments/arabidopsis_nitrogen_2018/publish_readme.py
```

Each tissue's `module_figure_manifest.json` records the gene selection, frozen source hash, output hashes and Cytoscape version. These commands do not run inference or evaluate against regulatory labels.

The combined figure uses a schematic plant and manual node positions to distinguish the shared gene set from additional nodes in each selected organ module. Reciprocal predictions are merged into double-headed arrows only when their organ membership matches. The accompanying combined edge CSV and manifest retain exact organ ranks and source hashes; PNG, SVG and PDF exports are provided.
