"""Freeze consensus-GCN/ACAT pilot predictions without reading biological labels."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
WP2 = ROOT.parent / 'gcn_features_2026-12'
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(WP2))
from experiment import load_prepared, implementation_hash, sha, write_json
from corgi.fusion.combine import acat, agreement_weights, _from_pairs
from corgi.tuning.heldout import fit_graph, top_ids
from methods import weighted_acat, redundancy_weights, supported_members

DATASETS = [f'dream4_mf100_{i}' for i in range(1, 6)]
CONFIG = dict(top_x=.1, epochs=300, hidden=16, embedding_dim=16, dropout=.01,
              lr=.01, weight_decay=1e-8, feature_mode='identity',
              keep_weights=False, normalization='symmetric')
SEEDS = [0, 1, 2]
PRIMARY = ['raw_acat', 'agreement_acat', 'redundancy_acat', 'supported_acat',
           'consensus_only', 'raw_plus_consensus_gcn', 'raw_plus_acat_consensus']


def source_hash():
    h = hashlib.sha256()
    h.update(implementation_hash().encode())
    for f in sorted(ROOT.glob('*.py')):
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


def prepare_protocol():
    if (ROOT / 'protocol.json').exists():
        raise ValueError('Protocol already fixed; refusing to overwrite')
    inputs = {}
    for d in DATASETS:
        state = load_prepared(d, final=True)
        p = state['prepared']
        if p['directed'] or p['n'] != 100:
            raise ValueError('This pilot is restricted to undirected mf100 benchmarks')
        inputs[d] = dict(members=sorted(p['vectors']),
            preparation_sha256=sha(WP2/'records'/d/'preparation.json'),
            inputs_sha256=sha(WP2/'records'/d/'inputs.json'))
    protocol = dict(datasets=DATASETS, config=CONFIG, seeds=SEEDS, primary=PRIMARY,
        source_sha256=source_hash(), inputs=inputs,
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PACKAGE,text=True).strip(),
        agreement='Existing package agreement_weights(power=2), computed on raw inputs only',
        redundancy='w_i proportional to 1/(1+sum_j!=i max(Spearman(i,j),0)^2)',
        support='Keep iff any other member has rho>0; abs(rho)<1e-12 is numerical zero; all retained if none qualify',
        consensus='Raw ACAT top 10% graph; identity features; symmetric propagation; bilinear/distance decoder mean; mean of seeds 0,1,2',
        control='Raw algorithms plus untrained raw ACAT consensus, with one equal-weight extra member',
        claim='Development pilot only: mean AUPR and all five paired changes vs raw ACAT; consensus also vs untrained-consensus control; no grid or post-score selection',
        evaluation='Separate scorer only after all five datasets frozen; unordered DREAM4 pairs; no biological labels in fitting, weights or filtering')
    write_json(ROOT/'protocol.json', protocol)
    print('Fixed protocol for five datasets', flush=True)


def verify_protocol():
    protocol = json.loads((ROOT/'protocol.json').read_text())
    if protocol['source_sha256'] != source_hash():
        raise ValueError('Implementation changed after protocol freeze')
    if protocol['datasets'] != DATASETS or protocol['config'] != CONFIG or protocol['seeds'] != SEEDS:
        raise ValueError('Protocol mismatch')
    for d in DATASETS:
        for filename, key in [('preparation.json','preparation_sha256'), ('inputs.json','inputs_sha256')]:
            if sha(WP2/'records'/d/filename) != protocol['inputs'][d][key]:
                raise ValueError('Input provenance changed')
    return protocol


def run_all():
    protocol = verify_protocol()
    if (ROOT/'FROZEN_ALL.json').exists():
        raise ValueError('Predictions already frozen; refusing to rerun')
    all_frozen = {}
    for d in DATASETS:
        started = time.monotonic()
        out = ROOT/'artifacts'/d; out.mkdir(parents=True, exist_ok=True)
        record = ROOT/'records'/d; record.mkdir(parents=True, exist_ok=True)
        if (record/'frozen.json').exists():
            raise ValueError('Dataset already frozen; do not mix reruns')
        state = load_prepared(d, final=True); p = state['prepared']; p['panels'] = []
        names = sorted(p['vectors']); members = [p['vectors'][name] for name in names]
        if names != protocol['inputs'][d]['members']:
            raise ValueError('Algorithm member mismatch')
        raw = acat(members)
        old = WP2/'artifacts'/d/'predictions'/'acat__raw.npy'
        old_freeze = json.loads((WP2/'records'/d/'frozen.json').read_text())
        if sha(old) != old_freeze['files'][old.name] or not np.array_equal(raw, np.load(old)):
            raise ValueError('Raw baseline differs from frozen WP2 baseline')
        matrices = {name:_from_pairs(p['vectors'][name],p['n'],True,(p['src'],p['dst'])) for name in names}
        aw = agreement_weights(matrices, power=2, symmetric=True)
        rw, rho = redundancy_weights(members)
        keep, fallback = supported_members(rho)
        vectors = dict(raw_acat=raw,
            agreement_acat=weighted_acat(members, [aw[name] for name in names]),
            redundancy_acat=weighted_acat(members, rw),
            supported_acat=acat([m for m, k in zip(members, keep) if k]),
            raw_plus_acat_consensus=acat(members+[raw]))
        ids = top_ids(raw,p['n'],CONFIG)
        predictions = []
        for seed in SEEDS:
            M = fit_graph(p,raw,ids,CONFIG,seed)
            v = np.maximum(M[p['src'],p['dst']],M[p['dst'],p['src']])
            predictions.append(v)
            vectors[f'consensus_seed_{seed}'] = v
            vectors[f'raw_plus_consensus_seed_{seed}'] = acat(members+[v])
        consensus = np.mean(np.stack(predictions),axis=0)
        vectors['consensus_only'] = consensus
        vectors['raw_plus_consensus_gcn'] = acat(members+[consensus])
        files = {}
        for name, v in vectors.items():
            if v.shape != raw.shape or not np.isfinite(v).all():
                raise ValueError('Invalid predictions')
            np.save(out/f'{name}.npy',v); files[f'{name}.npy'] = sha(out/f'{name}.npy')
        np.savez(out/'pairs.npz',genes=np.asarray(p['genes']),source=p['src'],target=p['dst'])
        files['pairs.npz'] = sha(out/'pairs.npz')
        weights = dict(members=names,agreement=aw,redundancy=dict(zip(names,rw.tolist())),
            retained=[name for name,k in zip(names,keep) if k],
            dropped=[name for name,k in zip(names,keep) if not k],support_fallback=fallback,
            pairwise_rank_correlations=rho.tolist())
        write_json(record/'weights.json', weights)
        for variant in PRIMARY:
            used = weights['retained'] if variant == 'supported_acat' else names
            (record/f'{variant}.members.txt').write_text('\n'.join(used)+'\n')
        frozen = dict(dataset=d,files=files,protocol_sha256=sha(ROOT/'protocol.json'),
            weights_sha256=sha(record/'weights.json'),members=names,target_edges=len(ids),
            seconds=time.monotonic()-started)
        write_json(record/'frozen.json',frozen)
        all_frozen[d] = sha(record/'frozen.json')
        print(f'{d}: frozen {len(vectors)} rankings, {len(ids)} training pairs, {frozen["seconds"]:.1f}s',flush=True)
    write_json(ROOT/'FROZEN_ALL.json',all_frozen)
    print('ALL FIVE DATASETS FROZEN. Biological labels have not been opened.',flush=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','run']);args=ap.parse_args()
    torch.set_num_threads(1)
    prepare_protocol() if args.stage == 'prepare' else run_all()
