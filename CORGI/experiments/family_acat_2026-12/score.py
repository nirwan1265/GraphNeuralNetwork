"""One evaluation after all 13 predictions are frozen; no training or tuning."""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from predict import ROOT, PACKAGE, baseline, module, sha, write_json, verify_all, OLD, NEW

BUDGETS = (100, 500, 1000, 2000)


def rank_values(scores):
    return pd.Series(scores).rank(ascending=False, method='average').to_dict()


def main():
    if (ROOT / 'results.csv').exists():
        raise RuntimeError('Evaluation already exists; refusing another evaluation')
    protocol = verify_all()  # Every dataset verified before importing the gold reader.
    verified_unix = time.time()
    sys.path.insert(0, str(baseline.ROOT))
    scorer = module('baseline_scoring', baseline.ROOT / 'score.py')
    reference = pd.read_csv(baseline.ROOT / 'results.csv')
    rows, changes = [], []
    for d in protocol['datasets']:
        entry = protocol['inputs'][d]
        work = baseline.WP2 / 'artifacts' / d / 'predictions'
        with np.load(work / 'pairs.npz') as z:
            genes = z['genes'].astype(str).tolist()
            src, dst = z['source'], z['target']
        assert len(np.unique(src * len(genes) + dst)) == len(src)
        assert np.all(np.diff(src * len(genes) + dst) > 0)
        y, take = scorer.labels(d, entry['directed'], genes, src, dst)
        paths = [(a, work / f'raw__{a}.npy', 'individual') for a in entry['members']]
        paths += [(OLD, ROOT / 'artifacts' / d / 'equal_acat.npy', 'ensemble'),
                  (NEW, ROOT / 'artifacts' / d / 'family_acat.npy', 'ensemble')]
        selected = {}
        for name, path, kind in paths:
            values = np.load(path, mmap_mode='r')[take]
            order = np.lexsort((take, -values))
            row = dict(dataset=d, method=name, kind=kind,
                       aupr=average_precision_score(y, values), auroc=roc_auc_score(y, values),
                       scored_pairs=len(y), positives=int(y.sum()))
            for budget in BUDGETS:
                k = min(budget, len(y))
                tp = int(y[order[:k]].sum())
                row.update({f'budget_{budget}': k, f'tp_{budget}': tp,
                            f'fp_{budget}': k-tp, f'fn_{budget}': int(y.sum())-tp})
            if name != NEW:
                prior = reference[(reference.dataset == d) & (reference.method == name)]
                assert len(prior) == 1, (d, name)
                for metric in ('aupr', 'auroc'):
                    assert abs(float(prior.iloc[0][metric]) - row[metric]) < 1e-12, (d, name, metric)
            rows.append(row)
            if kind == 'ensemble':
                selected[name] = order
        for budget in BUDGETS:
            gained = np.setdiff1d(selected[NEW][:budget], selected[OLD][:budget])
            lost = np.setdiff1d(selected[OLD][:budget], selected[NEW][:budget])
            changes.append(dict(dataset=d, budget=min(budget, len(y)),
                true_gained=int(y[gained].sum()), true_lost=int(y[lost].sum()),
                false_added=int((1-y[gained]).sum()), false_removed=int((1-y[lost]).sum())))
        print(f'{d}: scored frozen vectors; unchanged metrics reproduced', flush=True)
    df = pd.DataFrame(rows)
    common = set.intersection(*(set(protocol['inputs'][d]['members']) for d in protocol['datasets']))
    assert len(common) == 25
    comparisons, rank_rows, fixed = [], [], []
    for d in protocol['datasets']:
        part = df[df.dataset == d].set_index('method')
        scores = part.aupr.to_dict()
        best = max(protocol['inputs'][d]['members'], key=scores.get)
        row = dict(dataset=d, members=len(protocol['inputs'][d]['members']),
            families=len(set(w['family'] for w in protocol['inputs'][d]['weights'])),
            old_aupr=scores[OLD], family_aupr=scores[NEW], delta=scores[NEW]-scores[OLD],
            old_auroc=float(part.loc[OLD, 'auroc']), family_auroc=float(part.loc[NEW, 'auroc']),
            best_individual=best, best_individual_aupr=scores[best])
        for method, prefix in ((OLD, 'old'), (NEW, 'family')):
            for budget in BUDGETS:
                for metric in ('tp', 'fp', 'fn'):
                    row[f'{prefix}_{metric}_{budget}'] = int(part.loc[method, f'{metric}_{budget}'])
        comparisons.append(row)
        for metric in ('aupr', 'auroc'):
            values = part[metric].to_dict()
            matched = {m: values[m] for m in sorted(common | {OLD, NEW})}
            for m, rank in rank_values(matched).items():
                rank_rows.append(dict(dataset=d, metric=metric, method=m, value=values[m], rank=rank, competitors=len(matched)))
            for m in (OLD, NEW):
                fixed.append(dict(dataset=d, metric=metric, method=m,
                    rank=rank_values({**{a: values[a] for a in sorted(common)}, m: values[m]})[m], competitors=len(common)+1))
    df.to_csv(ROOT / 'results.csv', index=False)
    pd.DataFrame(changes).to_csv(ROOT / 'edge_changes.csv', index=False)
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(ROOT / 'comparison.csv', index=False)
    ranks = pd.DataFrame(rank_rows)
    ranks.to_csv(ROOT / 'ranks.csv', index=False)
    sums = ranks.groupby(['metric', 'method'], as_index=False).agg(datasets=('dataset', 'nunique'), rank_sum=('rank', 'sum'))
    sums['position'] = sums.groupby('metric').rank_sum.rank(method='min').astype(int)
    sums = sums.sort_values(['metric', 'rank_sum', 'method'])
    sums.to_csv(ROOT / 'rank_sums.csv', index=False)
    fixed_df = pd.DataFrame(fixed)
    fixed_df.to_csv(ROOT / 'fixed_reference_ranks.csv', index=False)
    fixed_df.groupby(['metric', 'method'], as_index=False).agg(datasets=('dataset', 'nunique'), rank_sum=('rank', 'sum')).to_csv(ROOT / 'fixed_reference_rank_sums.csv', index=False)
    write_json(ROOT / 'evaluation.json', dict(
        protocol_sha256=sha(ROOT / 'protocol.json'), seal_sha256=sha(ROOT / 'FROZEN_ALL.json'),
        verified_before_gold_unix=verified_unix, all_unchanged_metrics_reproduced=True,
        baseline_results_sha256=sha(baseline.ROOT / 'results.csv'), common_individuals=sorted(common),
        improved=int((comparison.delta > 0).sum()), decreased=int((comparison.delta < 0).sum()),
        tied=int((comparison.delta == 0).sum()),
        result_hashes={p.name: sha(p) for p in ROOT.glob('*.csv')}))
    lines = ['# Family-weighted ACAT: DREAM4 and DREAM5', '',
        'One fixed family map; identical eligible members and frozen input scores. No gold used for weights or tuning. All 13 predictions sealed before scoring. All unchanged AUPR/AUROC values reproduce the previous filtered-ACAT evaluation.', '',
        '**AUPR is average precision over the full ranking.** DREAM4 retains the existing undirected evaluation; DREAM5 retains directed eligible pairs and scores only explicit labels. These datasets have been examined in earlier experiments; this is a development comparison, not an untouched validation set.', '',
        '| Dataset | Filtered raw ACAT AUPR | Family ACAT AUPR | Difference | Raw AUROC | Family AUROC | Best individual AUPR |',
        '|---|---:|---:|---:|---:|---:|---|']
    for r in comparisons:
        lines.append(f"| {r['dataset']} | {r['old_aupr']:.6f} | {r['family_aupr']:.6f} | {r['delta']:+.6f} | {r['old_auroc']:.6f} | {r['family_auroc']:.6f} | {r['best_individual']} ({r['best_individual_aupr']:.6f}) |")
    lines += ['', '## AUPR rank sums', '',
        'The same 25 individual methods plus both ACAT variants compete in each of all 13 datasets (27 entries). Exact ties use average ranks. Lower rank sum is better. These sums cannot be compared directly with earlier tables that contained different competitors. The separate fixed-reference CSV inserts each ACAT variant alone against the same 25 individuals.', '',
        '| Position | Method | Datasets | Rank sum |', '|---:|---|---:|---:|']
    for r in sums[sums.metric == 'aupr'].itertuples():
        lines.append(f'| {r.position} | {r.method} | {r.datasets} | {r.rank_sum:g} |')
    lines += ['', '## Top-100 labelled pairs', '',
        'TP/FP use identical budgets. If fewer than 100 pairs exist, all are selected. All four budgets and FN counts are in results.csv; true edges gained/lost are in edge_changes.csv.', '',
        '| Dataset | Raw TP / FP | Family TP / FP | TP change |', '|---|---:|---:|---:|']
    for r in comparisons:
        lines.append(f"| {r['dataset']} | {r['old_tp_100']} / {r['old_fp_100']} | {r['family_tp_100']} / {r['family_fp_100']} | {r['family_tp_100']-r['old_tp_100']:+d} |")
    (ROOT / 'TABLES.md').write_text('\n'.join(lines) + '\n')
    print(comparison[['dataset', 'old_aupr', 'family_aupr', 'delta']].to_string(index=False), flush=True)
    print(sums[sums.metric == 'aupr'].head(8).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
