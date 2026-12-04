# Does repeating the GCN many times help? (2026-12-04)

**Question.** Does training each per-algorithm GCN 100 times, or keeping only edges
that appear in >= 80% of runs (stability selection), remove false positives?

**Setup.**
- Networks: 6 algorithms (PEARSON, CLR, PORTIA, PCACMI, GENIE3_ET, ARACNE).
- Datasets:
  - `dream4_mf100_1`, multifactorial. The GCN was **never tuned** on it.
  - `dream4_ts100_1`, time series. This is the **tuning set**: the GCN hyperparameters were chosen on DREAM4 100-gene time series.
- Model: the production per-algorithm GAE. It takes the top 10% of edges as 0/1 input, uses the normalised Laplacian, the 3-layer encoder, both the bilinear and distance decoders, and 300 epochs.
- Runs: 100 seeds per algorithm and decoder.
- Bagging: each run drops a random 20% of the input edges.
- Scoring: AUPR over all undirected pairs.

**Script:** `repeats.py`.
**Results:** `results.csv`, one row per dataset and algorithm.

| Mean AUPR over 6 algorithms | mf100_1 (held out) | ts100_1 (tuning set) |
|---|---|---|
| raw algorithm | **0.202** | 0.099 |
| GCN, mean of 10 runs (current HPC setting) | 0.132 | 0.115 |
| GCN, mean of 100 runs | 0.134 | 0.116 |
| GCN, fraction of 100 runs with the pair in that run's top k | 0.140 | **0.118** |
| bagged (80% of input edges), mean of 100 runs | 0.139 | 0.112 |
| bagged, top-k frequency | 0.141 | 0.114 |

**Findings.**
- **More runs barely help.** Going from 10 to 100 runs adds 0.001-0.002 AUPR; the seed variance is already averaged away at 10 runs.
- **The 80% vote adds nothing beyond a threshold.** Edges kept in >= 80% of runs have the same precision as the same number of top pairs from the plain mean. Examples: PEARSON mf100 0.242 vs 0.242; GENIE3_ET 0.237 vs 0.237. Taking the 80% set only trades recall for precision.
- **The GCN's errors are bias, not variance.**
  - On the held-out set the GCN lowers AUPR for **all 6** algorithms (0.202 -> 0.13-0.14).
  - On the tuning set it raises AUPR slightly (0.099 -> 0.115).
  - Repeats cannot fix this. A GCN that adds value has to come from a different input, model or objective, chosen without labels (`docs/PLAN_2026-12.md`).
- **Rejected:** 1000-run averaging and 80% stability selection on the GCN.
