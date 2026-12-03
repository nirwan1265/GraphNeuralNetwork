# Benchmarks (18 datasets)

Ready-to-run inputs for `hpc/run_dataset.sbatch`. Each folder has
`expression.csv` (genes x samples), `meta.json`, a gold standard (`gold.csv` /
`gold.tsv`, used **only** for scoring) and, where relevant, `regulators.txt`
(TF list) and `timeseries.csv`. Rebuild with `hpc/prepare_benchmarks.py`.

| Datasets | Source | Genes x samples |
|---|---|---|
| `dream4_ts10_1..5` | DREAM4 in silico, size 10, time series | 10 x 105 |
| `dream4_ts100_1..5` | DREAM4 in silico, size 100, time series | 100 x 210 |
| `dream4_mf100_1..5` | DREAM4 in silico, size 100, multifactorial | 100 x 100 |
| `dream5_net1_insilico` | DREAM5 network 1 (in silico) | 1,643 x 805 |
| `dream5_net3_ecoli` | DREAM5 network 3 (*E. coli*) | 4,511 x 805 |
| `dream5_net4_yeast` | DREAM5 network 4 (*S. cerevisiae*) | 5,950 x 536 |

Cite: Marbach D. et al. (2010) PNAS 107:6286 and Prill R.J. et al. (2010)
PLoS ONE 5:e9202 (DREAM4); Marbach D. et al. (2012) Nature Methods 9:796
(DREAM5).
