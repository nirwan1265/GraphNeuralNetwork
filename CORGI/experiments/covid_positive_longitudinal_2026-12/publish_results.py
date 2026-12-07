"""Publish descriptive support for frozen COVID predictions; no inference or labels."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
REPO = PACKAGE.parent
PREFIX = 'experiments/covid_positive_longitudinal_2026-12/published/'
SUPPORT_TOP_K = 10


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rank_label(row):
    first, last = int(row['descending_min_rank']), int(row['descending_max_rank'])
    return str(first) if first == last else f'{first}–{last}'


def section(prefix=''):
    published = ROOT / 'published'
    report = json.loads((published / 'support_manifest.json').read_text())
    with (published / 'top10_algorithm_support.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (published / 'top10_algorithm_ranks.csv').open() as f:
        details = list(csv.DictReader(f))
    ranks = {(int(r['acat_rank']), r['algorithm']): r for r in details}
    lines = ['<!-- COVID_RESULTS_START -->', '## COVID-positive network', '',
        'Filtered raw ACAT combines **21 algorithms** on **1,682 genes** from COVID-positive day 0/3/7 samples. After study QC and averaging duplicate patient/day samples, this run uses **590 observations from 297 patients**. dynGENIE3 uses the 205 patients with repeated visits; the other methods use pooled expression. No GCN or known regulatory edges were used in this run.', '',
        '**Method selection:** these are 21 fast, available methods from the 48-entry registry, selected before inference using runtime, dependency and input-format constraints. This was not an exhaustive run of all potentially compatible methods. Each selected algorithm has equal weight in ACAT; no family weighting or GCN is applied. The top-10 support counts below describe the frozen ACAT edges and do not determine the network ranking.', '',
        f'![Top 50 ranked COVID network predictions: 42 genes and 50 directed edges. Orange marks the top 10; gray marks ranks 11–50.]({prefix}{PREFIX}top50_cytoscape.png)', '',
        '**Top 50 predictions, involving 42 genes.** Orange arrows are the top 10; gray arrows are ranks 11–50. Arrows show predicted orientation, not confirmed regulation.', '',
        '### Top 10 edges and algorithm support', '',
        '**Support means the edge is in an algorithm’s top 10 ordered non-self pairs with a positive score. All ties at the tenth position are included, so a tied list can contain more than 10 edges.** Ranks are calculated within each algorithm, not from ACAT. A range such as 1–2 gives the exact positions occupied by equal scores; no arbitrary ordering is imposed within ties. Undirected methods contribute the same association in both directions, so their support does not establish direction. Counts are out of all 21 methods, including correlated methods.', '',
        '| ACAT rank | Predicted edge | ACAT score | Algorithms with this edge in their top 10 (rank) | Total |',
        '|---:|---|---:|---|---:|']
    for r in rows:
        supporting = r['supporting_algorithms'].split(';') if r['supporting_algorithms'] else []
        labels = ', '.join(f"{method} ({rank_label(ranks[(int(r['acat_rank']), method)])})" for method in supporting) or 'None'
        lines.append(f"| {r['acat_rank']} | {r['source_symbol']} → {r['target_symbol']} | {float(r['acat_rank_score']):.4f} | {labels} | **{r['support_count']}/21** |")
    lines += ['', '### Exact ranks in every algorithm', '',
        'Columns refer to the ACAT edge numbers above. Lower ranks are better. Bold marks top-10 support, including boundary ties. A tied range is the first through last position for that score; average ranks are also saved in the CSV.', '',
        '| Algorithm | ' + ' | '.join('Edge ' + str(k) for k in range(1, 11)) + ' |',
        '|---|' + '---:|' * 10]
    for method in report['members']:
        cells = []
        for k in range(1, 11):
            r = ranks[(k, method)]
            label = rank_label(r)
            cells.append(f'**{label}**' if r['supports_top10'] == 'True' else label)
        lines.append('| ' + method + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', 'ACAT scores are uncalibrated rank-based scores. These networks are exploratory predictions within the preselected upregulated gene set; no COVID regulatory gold standard was used, and no COVID AUPR/AUROC or validated-edge claim is made.', '',
        f'[Top-10 support table]({prefix}{PREFIX}top10_algorithm_support.csv) · [Per-algorithm ranks and scores]({prefix}{PREFIX}top10_algorithm_ranks.csv) · [Top-50 edge list]({prefix}{PREFIX}top50_edges.csv) · [Run protocol]({prefix}experiments/covid_positive_longitudinal_2026-12/README.md)',
        '<!-- COVID_RESULTS_END -->', '']
    return '\n'.join(lines)


def update_readme(path, prefix, anchor):
    text = path.read_text()
    start, end = '<!-- COVID_RESULTS_START -->', '<!-- COVID_RESULTS_END -->'
    if start in text:
        before, rest = text.split(start, 1)
        _, after = rest.split(end, 1)
        text = before + section(prefix) + after.lstrip('\n')
    else:
        assert text.count(anchor) == 1
        text = text.replace(anchor, section(prefix) + '\n' + anchor, 1)
    path.write_text(text)


def main():
    spec = importlib.util.spec_from_file_location('covid_pipeline', ROOT / 'pipeline.py')
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    artifacts = ROOT / 'artifacts'
    protocol = pipeline.verify(artifacts)
    manifest = json.loads((artifacts / 'combined/manifest.json').read_text())
    assert sha(artifacts / 'protocol.json') == manifest['protocol_sha256']
    assert protocol['members'] == manifest['members'] and len(protocol['members']) == 21
    fullfile = artifacts / 'combined/filtered_raw_acat.csv.gz'
    assert sha(fullfile) == manifest['output_sha256']
    top = pd.read_csv(fullfile, nrows=50)
    saved = pd.read_csv(artifacts / 'combined/top1000.csv', nrows=50)
    pd.testing.assert_frame_equal(top, saved)
    assert len(top) == 50 and not top[['source', 'target']].duplicated().any()
    genes = pd.read_csv(artifacts / 'inputs/genes.csv')
    names = genes.gene_id.tolist()
    symbols = dict(zip(names, genes.source_symbol))
    position = {g: i for i, g in enumerate(names)}
    n = len(names); count = n * (n-1); cutoff = SUPPORT_TOP_K
    a = top.source.map(position).to_numpy(); b = top.target.map(position).to_numpy()
    indices = a * (n-1) + b - (b > a)
    detail = []
    selection_sizes = {}
    for method in protocol['members']:
        edgefile = artifacts / 'tasks' / method / 'lists' / f'GRN_{method}.csv'
        record = json.loads((edgefile.parent.parent / 'record.json').read_text())
        assert record['status'] == 'ok'
        assert record['protocol_sha256'] == manifest['protocol_sha256']
        assert sha(edgefile) == manifest['member_hashes'][method] == record['output']['sha256']
        symmetric = protocol['methods'][method]['symmetric']
        vector, _ = pipeline.read_edges(edgefile, names, symmetric)
        threshold = np.partition(vector, -cutoff)[-cutoff]
        selection_sizes[method] = int(np.count_nonzero((vector > 0) & (vector >= threshold)))
        for k, idx in enumerate(indices[:10]):
            score = vector[idx]
            first = 1 + int(np.count_nonzero(vector > score))
            last = first - 1 + int(np.count_nonzero(vector == score))
            detail.append(dict(acat_rank=k+1, source=top.iloc[k].source, target=top.iloc[k].target,
                algorithm=method, undirected_method=symmetric, score=float(vector[idx]),
                descending_min_rank=first, descending_max_rank=last,
                descending_average_rank=(first + last) / 2,
                supports_top10=bool(score > 0 and first <= cutoff)))
    report_rows = []
    for k, row in enumerate(top.head(10).itertuples(), 1):
        support = [r['algorithm'] for r in detail if r['acat_rank'] == k and r['supports_top10']]
        report_rows.append(dict(acat_rank=k, source=row.source, target=row.target,
            source_symbol=symbols[row.source], target_symbol=symbols[row.target],
            acat_rank_score=row.acat_rank_score, support_count=len(support),
            total_algorithms=len(protocol['members']), supporting_algorithms=';'.join(support)))
    published = ROOT / 'published'; published.mkdir(exist_ok=True)
    assert (published / 'top50_cytoscape.png').is_file()
    pd.DataFrame(report_rows).to_csv(published / 'top10_algorithm_support.csv', index=False)
    pd.DataFrame(detail).to_csv(published / 'top10_algorithm_ranks.csv', index=False)
    top.insert(0, 'rank', range(1,51))
    top['source_symbol'] = top.source.map(symbols); top['target_symbol'] = top.target.map(symbols)
    top.to_csv(published / 'top50_edges.csv', index=False)
    metadata = dict(candidate_pairs=count, rank_cutoff=cutoff, selected_edges_including_boundary_ties=selection_sizes,
        rule='positive score and descending minimum rank <= 10; include all ties at the tenth position',
        members=protocol['members'], source_protocol_sha256=sha(artifacts / 'protocol.json'),
        source_combination_manifest_sha256=sha(artifacts / 'combined/manifest.json'),
        member_hashes=manifest['member_hashes'], source_prediction_sha256=manifest['output_sha256'],
        generator_sha256=sha(Path(__file__)),
        files={p.name:sha(p) for p in published.iterdir() if p.suffix in ('.csv', '.png')},
        no_retraining=True, no_gold=True)
    (published / 'support_manifest.json').write_text(json.dumps(metadata, indent=2, sort_keys=True)+'\n')
    (published / 'README.md').write_text(section().replace(PREFIX, '').replace('](experiments/covid_positive_longitudinal_2026-12/README.md)', '](../README.md)'))
    update_readme(REPO / 'README.md', 'CORGI/', '[Installation and usage]')
    update_readme(PACKAGE / 'README.md', '', '## Use the raw ACAT combination\n')
    print(pd.DataFrame(report_rows)[['acat_rank','source_symbol','target_symbol','support_count']].to_string(index=False))


if __name__ == '__main__':
    main()
