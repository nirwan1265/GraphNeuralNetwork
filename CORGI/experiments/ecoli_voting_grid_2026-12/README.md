# E. coli: 7×7 score-cutoff / agreement voting graphs

## User request and fixed scope

Build voting graphs, not a union: an edge must be selected by at least the
specified fraction of algorithms. Check per-algorithm score cutoffs **0.2–0.8**
and required agreement **20%–80%**, in steps of 0.1 and 10 percentage points.
The full Cartesian product contains **49 graphs**. E. coli only, continuing
the preceding cutoff audit. No GCN training, biological labels, accuracy scoring,
threshold selection or package-default change is part of this construction run.

Use the same 28 frozen WP2 algorithms and 1,506,340 eligible directed TF→target
pairs (4,511 genes, 334 TFs). Candidate orientation and gene order never change.

For score cutoff c and required fraction q:

```
normalized_algorithm_score = (raw - min(raw)) / (max(raw) - min(raw))
algorithm_vote = 1 if normalized_algorithm_score >= c else 0
edge_votes = sum(algorithm_vote over the 28 methods)
consensus_edge = 1 if edge_votes >= ceil(q * 28) else 0
```

Min–max scaling is separate for each algorithm, over all eligible pairs, using
float64. Constant vectors map to zero. This is a score cutoff, not a percentile.
Every algorithm gets one vote and all 28 remain in the denominator, even when
an algorithm selects zero edges at a particular cutoff. No agreement weights,
method filtering or family correction. Original zero/negative scores admitted
by normalization, if any, are reported separately.

| Required agreement | Minimum integer votes | Actual minimum share |
|---|---:|---:|
| 20% | 6 / 28 | 21.43% |
| 30% | 9 / 28 | 32.14% |
| 40% | 12 / 28 | 42.86% |
| 50% | 14 / 28 | 50.00% |
| 60% | 17 / 28 | 60.71% |
| 70% | 20 / 28 | 71.43% |
| 80% | 23 / 28 | 82.14% |

PIDC's many selected edges give it only one vote per edge. It cannot admit an
edge to any of these voting graphs on its own. The preceding union's PIDC
coverage is therefore not a conclusion about these consensus graphs.

## Validation and artifacts

Verify the original raw-prediction hashes. At score cutoff 0.5, reproduce all
28 per-method edge counts and the entire vote histogram from the previous audit
exactly. Test ceiling/boundary behavior (13 votes fail 50%; 14 pass). Verify that
increasing either cutoff never adds edges or increases graph coverage. Empty
results are retained and reported, never padded with arbitrary edges.

Save all 49 graphs under ignored `artifacts/graph_score_<c>_agreement_<p>.npz`.
Each contains the full gene list plus selected candidate-pair IDs, source/target
indices, vote counts and thresholds. Listed edges define binary adjacency; vote
counts are metadata, not automatically graph weights. Also save the complete
candidate mapping and seven per-edge vote vectors. Protocol, source, input and
artifact hashes are recorded before any downstream fitting or scoring.

`results.csv` gives all 49 edge counts, TF/target coverage and isolated genes.
Separate 7×7 CSVs report edge counts, incident-gene coverage and outgoing-TF
coverage. `per_algorithm.csv` gives counts for all seven score cutoffs;
`vote_histograms.csv` gives all vote-count distributions. Counts measure graph
size/coverage, not biological accuracy. No winning threshold is selected here.

## Reproduction

From CORGI, activating the configured conda environment outside Python:

```bash
sbatch --partition=compute --account=maize_cpu --cpus-per-task=1 --mem=4G \
  --time=00:05:00 --output=experiments/ecoli_voting_grid_2026-12/run.log \
  experiments/ecoli_voting_grid_2026-12/run.sbatch
```

Package tests run first. The script refuses to silently overwrite a fixed
protocol. Original WP2 predictions and the previous 0.5 audit remain unchanged.

## Results

Completed all **49 voting graphs**. The 0.5-score/50%-agreement graph has
**92 directed edges**, requiring **14 of 28 algorithm votes**. No gold-standard
labels were read and no GCN was trained. All settings are reported, including
five empty graphs; no setting was selected using biological accuracy.

### Number of retained edges

Rows are the per-algorithm min–max score cutoff; columns are the required
algorithm agreement. Both tests use inclusive >= thresholds.

| Score cutoff | ≥20% (6 votes) | ≥30% (9) | ≥40% (12) | ≥50% (14) | ≥60% (17) | ≥70% (20) | ≥80% (23) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 49,927 | 6,747 | 2,771 | 1,632 | 563 | 185 | 72 |
| 0.3 | 15,836 | 1,676 | 724 | 426 | 195 | 65 | 28 |
| 0.4 | 7,029 | 626 | 281 | 185 | 78 | 34 | 11 |
| 0.5 | 3,155 | 325 | 153 | 92 | 45 | 16 | 0 |
| 0.6 | 1,408 | 198 | 85 | 44 | 21 | 7 | 0 |
| 0.7 | 551 | 102 | 30 | 17 | 6 | 2 | 0 |
| 0.8 | 191 | 55 | 18 | 10 | 1 | 0 | 0 |

### Genes with at least one selected incident edge

All 4,511 genes remain available as graph nodes. This table counts genes touched
by the selected algorithm-derived edges; the remainder have no such neighbours.

| Score cutoff | ≥20% | ≥30% | ≥40% | ≥50% | ≥60% | ≥70% | ≥80% |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 4,312 | 3,196 | 1,817 | 1,284 | 611 | 259 | 115 |
| 0.3 | 4,113 | 1,379 | 687 | 443 | 239 | 99 | 46 |
| 0.4 | 3,224 | 616 | 296 | 207 | 98 | 53 | 19 |
| 0.5 | 2,008 | 337 | 175 | 113 | 62 | 25 | 0 |
| 0.6 | 1,096 | 208 | 99 | 57 | 31 | 12 | 0 |
| 0.7 | 524 | 119 | 40 | 24 | 10 | 4 | 0 |
| 0.8 | 202 | 67 | 25 | 14 | 2 | 0 | 0 |

### Interpretation and limits

- **Voting fixes the earlier union concern.** PIDC supplies only one vote per
  pair. Even the least strict setting requires six methods, so no method can
  admit a pair alone. This does not establish statistical independence between
  algorithms or biological correctness of their shared predictions.
- **0.5 score + 50% agreement is a small shared subset:** 92 edges touch 113
  genes, with outgoing edges from 41 TFs and incoming edges to 88 targets.
  The other 4,398 genes have no selected incident edge. They remain nodes;
  a future model may add self-loops or sample negative pairs involving them.
- Lowering only the score cutoff to 0.2 while retaining 50% agreement gives
  1,632 edges touching 1,284 genes. Lowering both cutoffs to 0.2 and 20%
  gives 49,927 edges touching 4,312 genes. These are coverage comparisons,
  **not evidence that either setting improves accuracy**.
- Five settings produce zero edges: agreement 80% with score cutoffs 0.5,
  0.6, 0.7 or 0.8; and agreement 70% with score cutoff 0.8. They are saved
  as empty graphs. An ordinary positive-edge reconstruction loss cannot train
  on these without changing the objective; no such change was made.
- No original zero/negative score was admitted at any of the seven score
  cutoffs. The full 0.5 per-method counts and vote histogram match the prior
  audit exactly. All inclusion and monotonicity checks passed.

This completes graph construction and the requested ranges. Determining whether
the graphs train a useful GCN would be a separate experiment. Node coverage and
agreement alone cannot identify the best threshold or establish edge precision.
The binary graph candidates are already frozen so subsequent fitting can use
exactly these selections without changing their definition.

### Completion

Job **2328597**, script exit **0**. Construction and validation: **5.68 seconds**;
whole one-CPU job including tests/startup: **50 seconds**, excluding 15s queue
wait. Package tests: **137 passed, 1 skipped**. No package code or defaults
changed. `frozen.json` records all graph, vote-vector and report hashes.
