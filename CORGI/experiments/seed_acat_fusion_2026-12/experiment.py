"""Add each frozen 100-seed ensemble as ONE equally weighted ACAT member."""
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
PRIOR = ROOT.parent / 'seed_consensus_2026-12'
spec = importlib.util.spec_from_file_location('frozen_seed_consensus', PRIOR / 'experiment.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
diag, sha, dump = previous.diag, previous.sha, previous.dump
ref = previous.previous.ref
DATASETS = previous.DATASETS
EXTRAS = {'acat_plus_mean100': 'mean100', 'acat_plus_frequency100': 'frequency_rank'}


def source_hash():
    h = hashlib.sha256(previous.source_hash().encode())
    for p in sorted(ROOT.glob('*.py')):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def verify():
    previous.verify()
    protocol = json.loads((ROOT/'protocol.json').read_text())
    seal = json.loads((ROOT/'FROZEN_ALL.json').read_text())
    assert protocol['source_sha256'] == source_hash()
    assert protocol['previous_seal_sha256'] == sha(PRIOR/'FROZEN_ALL.json')
    assert seal['protocol_sha256'] == sha(ROOT/'protocol.json')
    records = {}
    for dataset in DATASETS:
        path = ROOT/'records'/f'{dataset}.json'
        assert sha(path) == seal['records'][dataset]
        record = json.loads(path.read_text())
        for item in list(record['predictions'].values()) + list(record['raw_members'].values()) + list(record['extra_members'].values()):
            assert sha(PACKAGE/item['path']) == item['sha256']
        records[dataset] = record
    return protocol, records


def run():
    if (ROOT/'protocol.json').exists():
        raise ValueError('Refusing to overwrite frozen protocol')
    _, old = previous.verify()
    inputs = {d: diag.load_inputs(d) for d in DATASETS}
    member_protocol = ROOT.parent/'ecoli_voting_gcn_2026-12'/'protocol.json'
    names = json.loads(member_protocol.read_text())['members']
    assert len(names) == len(set(names)) == 28
    protocol = dict(datasets=DATASETS, source_sha256=source_hash(),
        previous_seal_sha256=sha(PRIOR/'FROZEN_ALL.json'), member_protocol_sha256=sha(member_protocol),
        members=names, extras=EXTRAS, member_count=29, member_weight=1/29,
        inputs={d: data[-1] for d,data in inputs.items()},
        rule='Existing native rank-to-pvalue, Cauchy transform and equal-weight ACAT; 28 raw algorithms plus ONE frozen 100-seed ensemble. The 28-member ACAT output is not treated as a single input.',
        vote_rule='Use the exact frozen full 100-seed frequency ranking, breaking count ties by mean100 score; not the 80% subset or another threshold.',
        evaluation='Freeze both combinations on both datasets before separate gold scoring. No retraining, tuning, parameter/threshold selection or default change.',
        budgets=[100,500,1000,2000], primary='AUPR and TP/FP at top 1000 labelled directed pairs versus frozen raw ACAT.',
        caveat='Previously examined datasets; fixed diagnostic test, not fresh held-out validation.')
    dump(ROOT/'protocol.json',protocol)
    for dataset,data in inputs.items():
        _,src,_,_,_,provenance=data
        assert provenance == old[dataset]['input']
        total=np.zeros(len(src),dtype=np.float64); raw_members={}
        for name in names:
            path=ROOT.parent/'gcn_features_2026-12'/'artifacts'/dataset/'predictions'/f'raw__{name}.npy'
            v=np.asarray(np.load(path),dtype=np.float64)
            assert v.shape==total.shape and np.isfinite(v).all()
            total += ref._cauchy(ref._rank_pvalues(v))
            raw_members[name]=dict(path=str(path.relative_to(PACKAGE)),sha256=sha(path))
        baseline=old[dataset]['predictions']['raw_acat']
        raw=np.load(PACKAGE/baseline['path'])
        recomputed=ref.from_cauchy(total/len(names))
        np.testing.assert_allclose(recomputed,raw,rtol=1e-13,atol=1e-13)
        # Reproduce frozen two-/three-layer fusions before making new combinations.
        shallow=json.loads((previous.PRIOR/'records'/f'{dataset}.json').read_text())
        control_errors={}
        for depth in [2,3]:
            v=np.load(PACKAGE/shallow['predictions'][f'gcn{depth}']['path'])
            expected=np.load(PACKAGE/shallow['predictions'][f'combined{depth}']['path'])
            actual=ref.with_extra(total,len(names),v)
            np.testing.assert_allclose(actual,expected,rtol=1e-13,atol=1e-13)
            control_errors[str(depth)]=float(np.max(np.abs(actual-expected)))
        folder=ROOT/'artifacts'/dataset; folder.mkdir(parents=True,exist_ok=True)
        predictions={'raw_acat':baseline}; extras={}
        for name,source in EXTRAS.items():
            item=old[dataset]['predictions'][source]; extras[name]=item
            v=np.load(PACKAGE/item['path'])
            result=ref.with_extra(total,len(names),v)
            assert result.shape==raw.shape and np.isfinite(result).all()
            path=folder/f'{name}.npy'; np.save(path,result)
            predictions[name]=dict(path=str(path.relative_to(PACKAGE)),sha256=sha(path))
        dump(ROOT/'records'/f'{dataset}.json',dict(input=provenance,raw_members=raw_members,
            extra_members=extras,predictions=predictions,baseline_max_abs_error=float(np.max(np.abs(recomputed-raw))),
            frozen_single_depth_fusion_max_abs_errors=control_errors))
        print(dataset,'two 29-member combinations frozen',flush=True)
    dump(ROOT/'FROZEN_ALL.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),
        records={d:sha(ROOT/'records'/f'{d}.json') for d in DATASETS}))
    verify(); print('ALL COMBINATIONS FROZEN ON BOTH DATASETS; no gold read.',flush=True)


if __name__ == '__main__':
    run()
