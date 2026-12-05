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
        rows.append(dict(method=m, datasets=len(matrices), rank_sum=total))
    rows.sort(key=lambda r: (r["rank_sum"], r["method"]))
    positions = {r['method']: 1 + sum(s['rank_sum'] < r['rank_sum'] for s in rows) for r in rows}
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

    model13 = leaderboard({d: scores for (p, d), scores in grouped.items() if p == 'earlier'},
                          out / 'gcn_acat_rank_sum_13.csv', out / 'gcn_acat_ranks_13.csv')
    assert len(model13) == 28 and all(r['datasets'] == 13 for r in model13)
    prefix = '../experiments/benchmark_summary_2026-12/'
    lines = ['# GCN + ACAT benchmark results', '', 'Updated December 5, 2026.', '',
             'We used GCNs to reconstruct algorithm-derived gene networks and ACAT to combine '
             'the raw and reconstructed scores. GCN training used algorithm predictions, not known regulatory edges. '
             'These are saved results; no models were retrained for this summary.', '',
             '## Per-algorithm GCN + ACAT — 13 datasets', '',
             'This workflow was tested on **five DREAM4 multifactorial networks, five DREAM4 10-gene '
             'time-series networks, and all three DREAM5 networks**. Each algorithm has its own GCN '
             'reconstruction; ACAT combines the raw and reconstructed scores. These rows use the saved '
             'per-algorithm reference configuration throughout, including DREAM5.', '',
             'AUPR is average precision (higher is better). **Our rank** compares this GCN + ACAT '
             'workflow against the individual algorithms available for that dataset. '
             'For example, 4/40 means fourth among 39 individual algorithms plus our model; '
             'it does not mean 40 input algorithms.', '']

    def table(rows):
        lines.extend(['| Dataset | Individual algorithms | Raw ACAT | GCN + ACAT | Best individual (AUPR) | Our rank |',
                      '|---|---:|---:|---:|---|---:|'])
        for r in rows:
            lines.append(f"| {label(r['dataset'])} | {r['individual_algorithms']} | {r['raw_acat']:.4f} | "
                         f"{r['gcn_acat']:.4f} | {r['best_individual']}: {r['best_aupr']:.4f} | "
                         f"{r['model_rank']:g}/{r['rank_denominator']} |")
        lines.append('')

    def rank_table(rows):
        lines.extend(['| Position | Method | Datasets | Rank sum |', '|---:|---|---:|---:|'])
        for r in rows:
            lines.append(f"| {r['position']:g} | {r['method']} | {r['datasets']} | {r['rank_sum']:g} |")
        lines.append('')

    table([r for r in summaries if r['panel'] == 'earlier'])
    lines += ['DREAM4 uses undirected gene pairs. DREAM5 uses explicitly labelled directed TF→target pairs; '
              'unlabelled pairs are excluded. These benchmarks have been examined during development.', '',
              '## Summed ranks — all 13 datasets', '',
              '**Rank sum = rank on dataset 1 + rank on dataset 2 + … + rank on dataset 13. Lower is better.** '
              'This table includes GCN + ACAT, raw ACAT and the 26 individual algorithms with results on '
              'every one of the 13 datasets (28 competitors). Each dataset is ranked against that same set '
              'before summing, so these ranks can differ from the full per-dataset comparisons above. '
              'Time-series-only algorithms do not have results on all 13 and are excluded from this sum.', '',
              'Every dataset contributes once. Exact AUPR ties split the occupied ranks; tied rank sums '
              'share the same integer position. No mean-rank column or per-dataset model switching is used.', '']
    rank_table(model13)
    lines += [f'[Per-dataset ranks behind these sums]({prefix}gcn_acat_ranks_13.csv)', '',
              '## Five additional DREAM4 100-gene networks — tuning set', '',
              'These five time-series networks were used for historical GCN tuning. '
              'They use the historical joint GCN configuration and are shown separately from the 13-dataset '
              'comparison above. They are not an independent test.', '']
    table([r for r in summaries if r['panel'] == 'historical_tuning'])
    lines += ['## Separate voting-graph GCN experiment', '',
              'This is a different configuration: one voting graph from 28 algorithms, a 0.4 normalized-score '
              'cutoff, 30% agreement (9/28), three GCN layers and seeds 0/1/2. ACAT combines the 28 raw '
              'outputs and the one seed-averaged GCN output. It was tested on E. coli and simulated DREAM5 only; '
              'yeast has not been tested with this configuration. The E. coli setting was exploratory and '
              'transferred unchanged to simulated data. Its scores are not substituted into the 13-dataset rank sum.', '']
    table(sorted([r for r in summaries if r['panel'] == 'current'], key=lambda r: r['dataset'], reverse=True))
    lines += ['The matched simulated voting experiment excludes GLASSO, explaining its 28 members '
              'versus the 29 members in the per-algorithm experiment.', '',
              '## Individual-algorithm rank sums — all 18 datasets', '',
              'This separate table ranks the 26 individual algorithms with complete results on all 18 networks. '
              'It includes the five historical tuning networks; 15 of the 18 datasets are DREAM4. '
              'GCN configurations are not mixed to invent an 18-dataset model rank. '
              'Lower rank sum is better. This is a descriptive comparison, not a training or selection rule.', '']
    rank_table(overall)
    lines += [f'[Per-dataset individual ranks]({prefix}individual_ranks_18.csv)', '',
              '## Reproduce the tables', '',
              f'[Saved scores and scripts]({prefix}README.md) contain full-precision scores, source hashes '
              'and all ranks. These summaries read saved scores only, never gold standards or prediction arrays.', '',
              '```bash', 'cd CORGI', 'python experiments/benchmark_summary_2026-12/summarize.py --from-snapshot', '```', '']
    document = '\n'.join(lines)
    (root / 'docs' / 'BENCHMARK_RESULTS_2026-12.md').write_text(document)
    # Keep full, visible tables on both GitHub landing pages; do not use collapsed details.
    for path, end_heading, link_prefix in (
        (root.parent / 'README.md', '## COVID-19 results', 'CORGI/experiments/'),
        (root / 'README.md', '## December 2026: label-free tuning and optional expression features', 'experiments/'),
    ):
        text = path.read_text()
        start = text.index('## Benchmark results')
        end = text.index(end_heading, start)
        block = document.replace('# GCN + ACAT benchmark results', '## Benchmark results', 1)
        block = block.replace('../experiments/', link_prefix)
        path.write_text(text[:start] + block + '\n' + text[end:])
    # Preserve the newer filtered comparison when regenerating historical tables.
    filtered = root / 'experiments/filtered_acat_2026-12'
    if (filtered / 'evaluation.json').exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(filtered / 'report.py')], check=True)
    print(json.dumps({'datasets': 18, 'model13_competitors': len(model13),
                      'model13_top5': model13[:5],
                      'model13_ensembles': [r for r in model13 if r['method'] in ('GCN + ACAT', 'Raw ACAT')]}, indent=2))


if __name__ == '__main__':
    main()
