"""Publish saved AUPR results and descriptive ranks. No gold/prediction readers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ranks(scores):
    """Descending AUPR, average rank for exact ties; use unrounded scores."""
    return {m: 1 + sum(v > s for v in scores.values())
            + (sum(v == s for v in scores.values()) - 1) / 2
            for m, s in scores.items()}


def label(dataset):
    for prefix, title in (("dream4_mf100_", "DREAM4 multifactorial 100"),
                          ("dream4_ts10_", "DREAM4 time series 10"),
                          ("dream4_ts100_", "DREAM4 time series 100 (tuning set)")):
        if dataset.startswith(prefix):
            return title + " — " + dataset.removeprefix(prefix)
    return {"dream5_net1_insilico": "DREAM5 simulated", "dream5_net3_ecoli": "DREAM5 E. coli",
            "dream5_net4_yeast": "DREAM5 yeast"}[dataset]


def collect(root, legacy_root, out):
    records, sources = [], []

    def load(path, source):
        sources.append({"path": source, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        return read_csv(path)

    def add(panel, dataset, method, score, kind):
        value = float(score)
        assert 0 <= value <= 1, (dataset, method, score)
        records.append(dict(panel=panel, dataset=dataset, method=method, aupr=value, kind=kind))

    source = "experiments/gcn_features_2026-12/results.csv"
    for r in load(root / source, source):
        if r["mode"] == "raw":
            add("earlier", r["dataset"], r["algorithm"], r["aupr"], "individual")
        elif r["mode"] == "acat" and r["algorithm"] in ("raw", "raw_plus_current"):
            add("earlier", r["dataset"], "Raw ACAT" if r["algorithm"] == "raw" else "GCN + ACAT",
                r["aupr"], "ensemble")

    for i in range(1, 6):
        source = f"results/dream4_ts100_{i}/scores.csv"
        for r in load(legacy_root / source, source):
            if r["kind"] == "algorithm":
                add("historical_tuning", r["dataset"], r["method"], r["aupr"], "individual")
            elif r["method"] in ("CORGI acat_gcn-none", "CORGI acat_gcn-joint"):
                add("historical_tuning", r["dataset"],
                    "Raw ACAT" if r["method"].endswith("none") else "GCN + ACAT", r["aupr"], "ensemble")

    for dataset, experiment, model_key in (
        ("dream5_net3_ecoli", "ecoli_voting_gcn_2026-12", "raw_plus_gcn_c04_a30"),
        ("dream5_net1_insilico", "voting_gcn_transfer_2026-12", "raw_plus_gcn"),
    ):
        source = f"experiments/{experiment}/individual_algorithms.csv"
        for r in load(root / source, source):
            # GLASSO is a reference only; it is not in the fixed 28-member model.
            if r["algorithm"] != "GLASSO":
                add("current", dataset, r["algorithm"], r["aupr"], "individual")
        source = f"experiments/{experiment}/results.csv"
        for r in load(root / source, source):
            if r["prediction"] in ("raw_acat", model_key):
                add("current", dataset, "Raw ACAT" if r["prediction"] == "raw_acat" else "GCN + ACAT",
                    r["aupr"], "ensemble")

    assert len({(r['panel'], r['dataset'], r['method']) for r in records}) == len(records)
    write_csv(out / "input_scores.csv", records)
    (out / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    return records


def leaderboard(matrices, output, details):
    members = set.intersection(*(set(s) for s in matrices.values()))
    assert members
    ds_ranks = {d: ranks({m: s[m] for m in members}) for d, s in matrices.items()}
    rows = []
    for m in members:
        total = sum(r[m] for r in ds_ranks.values())
        rows.append(dict(method=m, datasets=len(matrices), rank_sum=total,
                         mean_rank=total / len(matrices)))
    rows.sort(key=lambda r: (r["rank_sum"], r["method"]))
    positions = ranks({r["method"]: -r["rank_sum"] for r in rows})
    rows = [dict(position=positions[r['method']], **r) for r in rows]
    write_csv(output, rows)
    write_csv(details, [dict(dataset=d, method=m, aupr=matrices[d][m], rank=ds_ranks[d][m])
                        for d in sorted(matrices) for m in sorted(members)])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--legacy-root", type=Path)
    parser.add_argument("--from-snapshot", action="store_true")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent
    root = out.parents[1]
    records = read_csv(out / "input_scores.csv") if args.from_snapshot else collect(
        args.source_root, args.legacy_root or args.source_root, out)
    grouped = {}
    for r in records:
        grouped.setdefault((r["panel"], r["dataset"]), {})[r["method"]] = float(r["aupr"])
    individuals = {(p, d): {r['method']: float(r['aupr']) for r in records
                            if r['panel'] == p and r['dataset'] == d and r['kind'] == 'individual'}
                   for p, d in grouped}
    assert len([k for k in grouped if k[0] == 'earlier']) == 13
    assert len([k for k in grouped if k[0] == 'historical_tuning']) == 5
    current_members = [set(v) for (p, d), v in individuals.items() if p == 'current']
    assert len(current_members) == 2 and current_members[0] == current_members[1]
    assert len(current_members[0]) == 28

    summaries = []
    for (p, d), scores in sorted(grouped.items()):
        raw = individuals[p, d]
        best = max(raw, key=raw.get)
        model_rank = ranks({**raw, 'GCN + ACAT': scores['GCN + ACAT']})['GCN + ACAT']
        summaries.append(dict(panel=p, dataset=d, individual_algorithms=len(raw), raw_acat=scores['Raw ACAT'],
                              gcn_acat=scores['GCN + ACAT'], best_individual=best, best_aupr=raw[best],
                              model_rank=model_rank, rank_denominator=len(raw) + 1))
    write_csv(out / 'dataset_summary.csv', summaries)
    all_individual = {d: scores for (p, d), scores in individuals.items() if p != 'current'}
    assert len(all_individual) == 18
    overall = leaderboard(all_individual, out / 'individual_rank_sum_18.csv', out / 'individual_ranks_18.csv')
    # Separate the 13 development datasets from the five historical tuning datasets.
    development = leaderboard({d: s for d, s in all_individual.items() if not d.startswith('dream4_ts100_')},
                              out / 'individual_rank_sum_13.csv', out / 'individual_ranks_13.csv')
    current = leaderboard({d: s for (p, d), s in grouped.items() if p == 'current'},
                          out / 'current_rank_sum_2.csv', out / 'current_ranks_2.csv')

    lines = ['# GCN + ACAT benchmark results', '', 'Updated December 5, 2026.', '',
             'We used graph convolutional networks (GCNs) to reconstruct algorithm-derived gene networks, '
             'then combined the GCN and raw algorithm scores with ACAT. Training used algorithm predictions, '
             'not known regulatory edges. The tables summarize saved benchmark scores; no models were retrained.', '',
             'AUPR is average precision (higher is better). **Our rank** compares one GCN + ACAT model with '
             'the individual algorithms in that experiment, excluding other ensemble variants. '
             'Thus 3/29 means third among 28 individual algorithms plus our model. '
             'Counts vary with data type and available outputs; 40 competitors means 39 algorithms plus our model, '
             'not 40 input algorithms.', '',
             '## Current voting-graph GCN + ACAT', '',
             'Both runs use the same 28 algorithms, a 0.4 normalized-score cutoff, 30% algorithm agreement '
             '(9/28), three GCN layers, and averaged predictions from seeds 0/1/2. '
             'ACAT combines the 28 raw outputs and the one averaged GCN output. '
             'This setting was identified in the E. coli exploratory grid and transferred unchanged to simulated data; '
             'the E. coli result is not an independently validated configuration.', '']

    def table(rows, missing_yeast=False):
        lines.extend(['| Dataset | Individual algorithms | Raw ACAT | GCN + ACAT | Best individual (AUPR) | Our rank |',
                      '|---|---:|---:|---:|---|---:|'])
        for r in rows:
            lines.append(f"| {label(r['dataset'])} | {r['individual_algorithms']} | {r['raw_acat']:.4f} | "
                         f"{r['gcn_acat']:.4f} | {r['best_individual']}: {r['best_aupr']:.4f} | "
                         f"{r['model_rank']:g}/{r['rank_denominator']} |")
        if missing_yeast:
            r = next(r for r in summaries if r['panel'] == 'earlier' and r['dataset'] == 'dream5_net4_yeast')
            lines.append(f"| DREAM5 yeast | 26 (raw benchmark) | {r['raw_acat']:.4f} | Not tested | "
                         f"{r['best_individual']}: {r['best_aupr']:.4f} | — |")
        lines.append('')

    table(sorted([r for r in summaries if r['panel'] == 'current'], key=lambda r: r['dataset'], reverse=True), True)
    lines += ['DREAM5 scores use explicitly labelled directed TF→target pairs; unlabelled pairs are excluded. '
              'GLASSO was only a simulated-data reference and is excluded from this matched 28-member comparison.', '',
              '## Earlier per-algorithm GCN + ACAT', '',
              'These are saved earlier configurations, not tests of the current voting-graph model. '
              'The later multifactorial consensus-GCN pilot is a separate experiment '
              '([results](../experiments/consensus_acat_pilot_2026-12/README.md)).', '']
    table([r for r in summaries if r['panel'] == 'earlier' and
           (r['dataset'].startswith('dream4_') or r['dataset'] == 'dream5_net4_yeast')])
    lines += ['## Historical joint GCN + ACAT — tuning set', '',
              'These five 100-gene time-series networks were used for historical GCN tuning. '
              'They are not an independent test. These rows retain their original benchmark member sets. '
              'DREAM4 scores use undirected gene pairs.', '']
    table([r for r in summaries if r['panel'] == 'historical_tuning'])
    lines += ['## Ranking algorithms across datasets', '',
              'Rank algorithms by unrounded AUPR within each dataset (1 is best), then sum those ranks. '
              '**Lower rank sum or mean rank is better.** Exact ties receive the average of the occupied ranks. '
              'Each dataset has equal weight. Each leaderboard uses one fixed comparison set with complete results; '
              'missing results are not assigned good ranks or averaged over fewer datasets.', '',
              f'### Individual algorithms: all 18 datasets ({len(overall)} complete methods)', '',
              'This descriptive summary includes the five historical tuning networks. It excludes all ensemble '
              'variants and is not a model-selection rule or an independent validation claim. '
              'Time-series-only methods are excluded because they do not have results on all 18 datasets.', '']

    def rank_table(rows):
        lines.extend(['| Position | Method | Datasets | Rank sum | Mean rank |', '|---:|---|---:|---:|---:|'])
        for r in rows:
            lines.append(f"| {r['position']:g} | {r['method']} | {r['datasets']} | {r['rank_sum']:g} | {r['mean_rank']:.2f} |")
        lines.append('')

    rank_table(overall[:10])
    prefix = '../experiments/benchmark_summary_2026-12/'
    lines += [f'[Full {len(overall)}-method ranking]({prefix}individual_rank_sum_18.csv) · '
              f'[Per-dataset ranks]({prefix}individual_ranks_18.csv)', '',
              f'Excluding the historical tuning set, the separate 13-dataset table contains {len(development)} '
              f'complete methods: [rank sums]({prefix}individual_rank_sum_13.csv). '
              'These remaining datasets have also been inspected during development; they are not a new blind test.', '',
              '### Current GCN + ACAT: two matched DREAM5 datasets', '',
              'Here the comparison set contains 28 individual methods, raw ACAT and GCN + ACAT (30 entries). '
              'Because both ensembles appear together, these per-dataset ranks can differ from the 29-entry '
              'model-versus-individual ranks above. A two-dataset rank sum is descriptive, not evidence of universal superiority.', '']
    rank_table(current[:10])
    lines += [f'[All 30 entries]({prefix}current_rank_sum_2.csv) · [Per-dataset ranks]({prefix}current_ranks_2.csv)', '',
              'We do not assign the current GCN a rank across all 18 datasets: it has only been tested on two. '
              'Substituting older configurations or choosing the best model separately on each dataset would mix methods.', '',
              '## Reproduce the summary', '',
              f'[Saved scores and scripts]({prefix}README.md) contain full-precision results, source hashes, '
              'algorithm membership and all ranks. Rebuild from the committed score snapshot:', '',
              '```bash', 'cd CORGI', 'python experiments/benchmark_summary_2026-12/summarize.py --from-snapshot', '```', '']
    (root / 'docs' / 'BENCHMARK_RESULTS_2026-12.md').write_text('\n'.join(lines))
    print(json.dumps({'datasets': 18, 'overall_complete_methods': len(overall),
                      'overall_top5': overall[:5], 'current_top8': current[:8]}, indent=2))


if __name__ == '__main__':
    main()
