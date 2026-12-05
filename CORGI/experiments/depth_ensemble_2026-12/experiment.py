"""Label-free ensembles of frozen depths 0/1/2; no fitting or gold access."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
PRIOR = ROOT.parent / 'gcn_shallow_controls_2026-12'
spec = importlib.util.spec_from_file_location('shallow_controls', PRIOR / 'experiment.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
diag, sha, dump = previous.diag, previous.sha, previous.dump
DATASETS = previous.DATASETS
DEPTHS = [0, 1, 2]
REFERENCES = ['raw_acat', 'gcn0', 'gcn1', 'gcn2', 'gcn3']


def source_hash():
    h = hashlib.sha256(previous.source_hash().encode())
    for p in sorted(ROOT.glob('*.py')):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def combine(values, budget):
    """Average midranks; exact equal-budget member lists; majority membership."""
    n = len(values[0])
    assert len(values) == 3 and 0 < budget <= n
    ids = np.arange(n)
    ranks = []
    members = []
    for value in values:
        assert value.shape == (n,) and np.isfinite(value).all()
        ranks.append((rankdata(value, method='average') - 1) / max(n - 1, 1))
        selected = np.zeros(n, dtype=bool)
        selected[diag.order(value, ids)[:budget]] = True
        members.append(selected)
    mean_rank = np.mean(ranks, axis=0)
    votes = np.sum(members, axis=0).astype(np.uint8)
    # Rank by votes first, then average rank. The fractional part cannot cross tiers.
    vote_rank = votes.astype(float) + 0.5 * mean_rank
    return mean_rank, vote_rank, votes, np.asarray(members)


def save(folder, name, values):
    path = folder / f'{name}.npy'
    np.save(path, values)
    return dict(path=str(path.relative_to(PACKAGE)), sha256=sha(path))


def verify():
    previous.verify()
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    seal = json.loads((ROOT / 'FROZEN_ALL.json').read_text())
    assert protocol['source_sha256'] == source_hash()
    assert protocol['previous_seal_sha256'] == sha(PRIOR / 'FROZEN_ALL.json')
    assert seal['protocol_sha256'] == sha(ROOT / 'protocol.json')
    records = {}
    for dataset in DATASETS:
        path = ROOT / 'records' / f'{dataset}.json'
        assert sha(path) == seal['records'][dataset]
        record = json.loads(path.read_text())
        for item in list(record['predictions'].values()) + [record['votes']]:
            assert sha(PACKAGE / item['path']) == item['sha256']
        records[dataset] = record
    return protocol, records


def run():
    if (ROOT / 'protocol.json').exists():
        raise ValueError('Refusing to overwrite an existing frozen experiment')
    _, prior_records = previous.verify()
    inputs = {d: diag.load_inputs(d) for d in DATASETS}
    budgets = {d: len(data[3]) for d, data in inputs.items()}
    protocol = dict(
        datasets=DATASETS, depths=DEPTHS, source_sha256=source_hash(),
        previous_seal_sha256=sha(PRIOR / 'FROZEN_ALL.json'),
        budgets=budgets, inputs={d: data[-1] for d, data in inputs.items()},
        members='Frozen three-seed mean prediction for each of depths 0, 1 and 2',
        budget_rule='Each depth selects exactly the original voting graph edge count over ALL eligible directed TF-target pairs; no labels involved.',
        mean_rule='Mean of three percentile midranks; larger is better; rank ties retain equal values.',
        vote_rule='Select membership iff >=2 of 3 depth top-budget lists contain the edge; rank by 3/2/1/0 votes then mean percentile rank.',
        tie_rule='Break residual selection ties by original directed candidate index.',
        evaluation='Freeze both datasets before separate gold scorer. No training, tuning, thresholds or member selection from gold.',
        primary='Compare full rank-average and vote-tier rankings at top 100/500/1000/2000 labelled pairs; explicitly distinguish these from strict >=2-vote selection.',
        strict_comparison='For strict majority selection, report actual all-pair/labelled budgets and TP/FP/FN; compare all methods at the SAME all-candidate budget and separately at the SAME labelled budget.',
        caveat='Previously examined datasets; diagnostic fixed test, not fresh held-out validation. Zero/one-vote edges are excluded from strict network but included below it in full-ranking metrics.')
    dump(ROOT / 'protocol.json', protocol)
    for dataset, data in inputs.items():
        _, src, _, input_ids, _, provenance = data
        prior = prior_records[dataset]
        assert prior['input'] == provenance
        predictions = {name: prior['predictions'][name] for name in REFERENCES}
        values = [np.load(PACKAGE / predictions[f'gcn{depth}']['path']) for depth in DEPTHS]
        mean, vote_rank, votes, members = combine(values, budgets[dataset])
        folder = ROOT / 'artifacts' / dataset
        folder.mkdir(parents=True, exist_ok=True)
        predictions['mean_rank012'] = save(folder, 'mean_rank012', mean)
        predictions['vote_rank012'] = save(folder, 'vote_rank012', vote_rank)
        inside = np.zeros(len(src), dtype=bool); inside[input_ids] = True
        strict = votes >= 2
        report = dict(input=provenance, candidate_pairs=len(src), member_budget=budgets[dataset],
            member_counts=members.sum(axis=1).tolist(), vote_histogram=np.bincount(votes, minlength=4).tolist(),
            strict_selected=int(strict.sum()), strict_input=int((strict & inside).sum()),
            strict_outside_input=int((strict & ~inside).sum()),
            member_pair_intersections={f'{a}_{b}': int((members[a] & members[b]).sum()) for a,b in [(0,1),(0,2),(1,2)]},
            predictions=predictions, votes=save(folder, 'votes012', votes))
        assert report['member_counts'] == [budgets[dataset]] * 3
        dump(ROOT / 'records' / f'{dataset}.json', report)
        print(dataset, 'frozen', 'member budget', budgets[dataset], 'majority edges', report['strict_selected'], flush=True)
    dump(ROOT / 'FROZEN_ALL.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'),
        records={d: sha(ROOT / 'records' / f'{d}.json') for d in DATASETS}))
    verify()
    print('BOTH DATASETS FROZEN; no gold read.', flush=True)


if __name__ == '__main__':
    run()
