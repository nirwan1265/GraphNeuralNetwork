"""One fixed 0.4/30% voting-GCN transfer; no biological-label access."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.stats import rankdata
import torch

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
WP2=ROOT.parent/'gcn_features_2026-12'
REFERENCE=ROOT.parent/'ecoli_voting_gcn_2026-12'
sys.path.insert(0,str(PACKAGE))
spec=importlib.util.spec_from_file_location('ecoli_reference',REFERENCE/'experiment.py')
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
CONFIG=dict(reference.CONFIG)
SEEDS=list(reference.SEEDS)
DATASET='dream5_net1_insilico'
CUTOFF=.4
AGREEMENT=30


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n')


def source_hash():
    h=hashlib.sha256()
    files=sorted((PACKAGE/'corgi').rglob('*.py'))+sorted(ROOT.glob('*.py'))+[REFERENCE/'experiment.py']
    for p in files:h.update(str(p.relative_to(PACKAGE)).encode());h.update(p.read_bytes())
    return h.hexdigest()


def method_edges(raw):
    raw=np.asarray(raw,dtype=np.float64)
    if raw.ndim!=1 or not np.isfinite(raw).all():raise ValueError('Invalid raw scores')
    lo,hi=raw.min(),raw.max()
    scaled=np.zeros_like(raw) if hi==lo else (raw-lo)/(hi-lo)
    return scaled>=CUTOFF


def required_votes(members):
    return (AGREEMENT*members+99)//100


def save_vector(name,values,records,**meta):
    values=np.asarray(values)
    if values.ndim!=1 or not np.isfinite(values).all():raise ValueError('Invalid predictions')
    path=ROOT/'artifacts'/f'{name}.npy';np.save(path,values)
    records[name]=dict(path=str(path.relative_to(PACKAGE)),sha256=sha(path),**meta)


def verify_frozen():
    seal=json.loads((ROOT/'FROZEN_ALL.json').read_text())
    p=json.loads((ROOT/'protocol.json').read_text())
    f=json.loads((ROOT/'predictions.json').read_text())
    assert sha(ROOT/'protocol.json')==seal['protocol_sha256']
    assert sha(ROOT/'predictions.json')==seal['predictions_sha256']
    assert sha(ROOT/'PREPARED.json')==seal['prepared_sha256']
    assert p['source_sha256']==source_hash()
    assert p['config']==CONFIG and p['seeds']==SEEDS
    assert p['cutoff']==CUTOFF and p['agreement_percent']==AGREEMENT
    for name,digest in seal['artifacts_sha256'].items():
        assert sha(ROOT/'artifacts'/name)==digest
    for item in f['predictions'].values():
        assert sha(PACKAGE/item['path'])==item['sha256']
    return p,f


def run():
    if (ROOT/'protocol.json').exists():raise ValueError('Existing run; refusing overwrite')
    started=time.monotonic()
    reference.verify_protocol()
    prior=json.loads((REFERENCE/'protocol.json').read_text())
    prior_seal=json.loads((REFERENCE/'FROZEN_ALL.json').read_text())
    assert sha(REFERENCE/'protocol.json')==prior_seal['protocol_sha256']
    assert prior['config']==CONFIG and prior['seeds']==SEEDS
    names=prior['members'];assert len(names)==28 and required_votes(len(names))==9
    old_path=WP2/'records'/DATASET/'frozen.json'
    old=json.loads(old_path.read_text());old_seal=json.loads((WP2/'FROZEN_ALL.json').read_text())
    assert sha(old_path)==old_seal[DATASET] and old['directed']
    all_names=sorted(old['members'])
    assert set(all_names)-set(names)=={'GLASSO'} and set(names)<=set(all_names)
    source=WP2/'artifacts'/DATASET/'predictions'
    required=['pairs.npz','acat__raw.npy']+[f'raw__{name}.npy' for name in all_names]
    for name in required:assert sha(source/name)==old['files'][name]
    with np.load(source/'pairs.npz') as z:
        genes=z['genes'].astype(str);src=z['source'];dst=z['target']
    assert (src!=dst).all() and (np.diff(src*len(genes)+dst)>0).all()
    protocol=dict(dataset=DATASET,cutoff=CUTOFF,agreement_percent=AGREEMENT,
        required_votes=required_votes(len(names)),members=names,all_cached_algorithms=all_names,
        excluded_from_matched_ensemble=['GLASSO'],config=CONFIG,seeds=SEEDS,
        genes=len(genes),candidate_TFs=len(np.unique(src)),candidate_pairs=len(src),
        source_sha256=source_hash(),reference_protocol_sha256=sha(REFERENCE/'protocol.json'),
        wp2_frozen_sha256=sha(old_path),raw_input_sha256={f:old['files'][f] for f in required},
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PACKAGE,text=True).strip(),
        scaling='Same float64 per-method min-max over eligible ordered TF-target pairs; constants map to zero',
        training='All voted edges as binary positives/context; unchanged identity-feature GCN and pseudo-negatives; no labels or early stopping',
        comparison='Matched 28-method raw ACAT, vote/binary baselines, raw+binary control, GCN and raw+GCN. Original 29-method raw ACAT and GLASSO reported separately.',
        primary='Mean of seeds 0/1/2 added as one equal-weight ACAT member to the fixed 28 raw methods',
        pass_rule='Primary AUPR must exceed both matched raw ACAT and matched raw+binary. Also report raw+GCN versus existing 29-method ACAT; no significance claim from one network.',
        provenance='0.4/30% chosen from prior E. coli biological results. Fixed before this transfer; DREAM5 simulated was previously examined in other experiments, so it is not a pristine held-out benchmark.',
        empty_graph_policy='Record empty status and score only baselines; do not change thresholds',
        evaluation='Freeze all predictions before external scoring on explicitly labelled ordered pairs only; no sweep or retuning')
    write_json(ROOT/'protocol.json',protocol)
    (ROOT/'members.txt').write_text('\n'.join(names)+'\n')
    out=ROOT/'artifacts';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'pairs.npz',genes=genes,source=src,target=dst)
    votes=np.zeros(len(src),dtype=np.uint8);total=np.zeros(len(src),dtype=np.float64)
    total_all=np.zeros(len(src),dtype=np.float64);records={};method_counts=[]
    for name in all_names:
        path=source/f'raw__{name}.npy';raw=np.load(path,mmap_mode='r')
        assert raw.shape==(len(src),)
        transformed=reference._cauchy(reference._rank_pvalues(np.asarray(raw,dtype=np.float64)))
        total_all+=transformed
        if name in names:
            selected=method_edges(raw);votes+=selected;total+=transformed
            method_counts.append(dict(algorithm=name,edges=int(selected.sum())))
        records['algorithm__'+name]=dict(path=str(path.relative_to(PACKAGE)),sha256=sha(path),
            kind='algorithm',algorithm=name,ensemble_member=name in names)
    raw=reference.from_cauchy(total/len(names))
    original29,check=reference.frozen_baseline(total_all,len(all_names),source/'acat__raw.npy')
    save_vector('raw_acat',raw,records,kind='raw_acat')
    save_vector('raw_acat_29_reference',original29,records,kind='reference_29')
    save_vector('vote_count',votes,records,kind='vote_count')
    save_vector('vote_raw_tiebreak',votes.astype(float)+1e-3*rankdata(raw)/(len(raw)+1),records,kind='vote_raw_tiebreak')
    ids=np.flatnonzero(votes>=required_votes(len(names)))
    binary=np.zeros(len(src),dtype=np.uint8);binary[ids]=1
    save_vector('binary_graph',binary,records,kind='binary_graph')
    save_vector('raw_plus_binary',reference.with_extra(total,len(names),binary),records,kind='raw_plus_binary')
    np.savez_compressed(out/'graph.npz',selected_pair_ids=ids,source=src[ids],target=dst[ids],votes=votes[ids])
    write_json(ROOT/'graph.json',dict(edges=len(ids),required_votes=required_votes(len(names)),
        genes_with_incident_edge=len(np.unique(np.r_[src[ids],dst[ids]])),
        TFs_with_outgoing=len(np.unique(src[ids])),per_method=method_counts,
        positive_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),original_29_baseline_check=check))
    write_json(ROOT/'PREPARED.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),
        graph_sha256=sha(out/'graph.npz'),pairs_sha256=sha(out/'pairs.npz'),
        baseline_predictions=records.copy()))
    print(f'Fixed graph: {len(ids)} edges, {len(names)} members, nine votes required. No labels read.',flush=True)
    if len(ids):
        prepared=dict(n=len(genes),genes=genes.tolist(),src=src,dst=dst,directed=True)
        values=[]
        for seed in SEEDS:
            M=reference.fit_graph(prepared,votes,ids,CONFIG,seed)
            v=M[src,dst].copy();del M
            save_vector(f'gcn_seed{seed}',v,records,kind='gcn_seed',seed=seed);values.append(v)
        ensemble=np.mean(np.stack(values),axis=0)
        save_vector('gcn',ensemble,records,kind='gcn')
        save_vector('raw_plus_gcn',reference.with_extra(total,len(names),ensemble),records,kind='raw_plus_gcn')
    write_json(ROOT/'predictions.json',dict(status='trained' if len(ids) else 'empty_graph',
        predictions=records,seconds=time.monotonic()-started))
    write_json(ROOT/'FROZEN_ALL.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),
        predictions_sha256=sha(ROOT/'predictions.json'),prepared_sha256=sha(ROOT/'PREPARED.json'),
        artifacts_sha256={p.name:sha(p) for p in sorted(out.iterdir())}))
    verify_frozen()
    print(f'ALL {len(records)} PREDICTIONS FROZEN; no biological labels read.',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
