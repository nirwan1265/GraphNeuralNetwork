# Matched filtered per-algorithm GCN + ACAT — scored

This tests the per-algorithm GCN workflow on the same 13 datasets and member
sets as `filtered_acat_2026-12`. It does **not** test the separate voting-graph
GCN that previously ran on only two datasets.

The retained algorithms already have independent frozen GCN reconstructions.
Dropping LEAP does not change another algorithm's independently fitted model.
Reusing those outputs keeps encoder, decoder, features, graph, loss, training
settings, seeds and seed aggregation exactly matched. **There is no new GCN
training in this comparison.** The script recomputes ACAT over the K retained
raw outputs plus their K matched reconstructions, preserving the historical
fusion rule. It does not use reconstructed outputs from a joint model trained
across all the algorithms.

Before scoring, the script verifies the previous filtered-ACAT freeze and all
original raw/GCN vector hashes, requires bit-identical reproduction of both
the original GCN + ACAT fusion and the filtered raw baseline, then freezes
all 13 new predictions. Scoring is a separate command and refuses incomplete
or modified prediction sets. Gold standards are used only there, never to
choose members, settings, seeds or fusion weights.

DREAM4 uses the original undirected candidate pairs. DREAM5 preserves TF→target
direction and scores only explicitly labelled pairs. All 13 networks have
been examined previously; this is development evidence, not blind validation.

## Run on the server

```bash
cd /share/maize/ntanduk/GraphNeuralNetwork/CORGI
conda activate /usr/local/usrapps/maize/ntanduk/corgi_env
sbatch experiments/filtered_gcn_acat_2026-12/run.sbatch
```

The job freezes predictions, scores them, runs the full repository tests, then
updates the full tables inline in the repository README, package README and
benchmark documentation. It does not commit or push automatically.

Outputs:

- `comparison.csv`: filtered raw vs filtered GCN AUPR, individual-method rank,
  and TP/FP counts at the top 1,000 labelled pairs (capped by available pairs).
- `results.csv`: AUPR/AUROC and TP/FP/FN at 100/500/1,000/2,000.
- `edge_changes.csv`: true edges gained/lost and false edges added/removed.
- `rank_sums.csv`, `ranks.csv`: simultaneous 29-entry leaderboard across all
  13 datasets, including eligible individuals and the historical ensembles.
- `fixed_reference_rank_sums.csv`: insert either filtered candidate into the
  same 27 references, yielding a fixed 28-entry comparison. The raw baseline
  must reproduce the previous rank sum of 56. No mean-rank reporting.
- `protocol.json`, `records/`, `FROZEN_ALL.json`, `evaluation.json`: provenance.
- `TABLES.md`: generated tables. Prediction arrays stay under ignored `artifacts/`.

If scoring/tests/reporting stops after a complete freeze, run only the needed
later stage. Do not delete a seal to rerun after inspecting biological scores:

```bash
python experiments/filtered_gcn_acat_2026-12/experiment.py score
python -m pytest -q
python experiments/filtered_gcn_acat_2026-12/experiment.py report
```

Prepared at the user's request. No jobs, tests, training or scoring were run
by the assistant while preparing these scripts. Review the run log and tests
before committing or publishing results. The user-run evaluation is now in TABLES.md.
