"""Matched three-layer experiment: ACAT-informed negative loss, no gold access."""
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import rankdata
import torch
from torch_geometric.nn import GAE
from torch_geometric.nn.models.autoencoder import EPS

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
PRIOR=ROOT.parent/'gcn_depth_control_2026-12'
spec=importlib.util.spec_from_file_location('frozen_depth_control',PRIOR/'experiment.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
diag,sha,dump=previous.diag,previous.sha,previous.dump
CONFIG=dict(previous.CONFIG);SEEDS=list(previous.SEEDS);DATASETS=list(previous.DATASETS)
START_PERCENTILE=.9
MIN_WEIGHT=.1


def source_hash():
    h=hashlib.sha256(previous.source_hash().encode())
    h.update(inspect.getsource(GAE.recon_loss).encode())
    for p in sorted(ROOT.glob('*.py')):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()


def support_weights(scores):
    ranks=(rankdata(scores,method='average')-1)/max(len(scores)-1,1)
    weights=1-(1-MIN_WEIGHT)*np.clip((ranks-START_PERCENTILE)/(1-START_PERCENTILE),0,1)
    return ranks,weights.astype(np.float32)


def weighted_loss(model,z,pos,neg,weights,mode):
    pos_loss=-torch.log(model.decoder(z,pos,sigmoid=True)+EPS).mean()
    negative_logs=torch.log(1-model.decoder(z,neg,sigmoid=True)+EPS)
    if mode=='confidence':negative_loss=-(weights*negative_logs).mean()
    elif mode=='uniform':negative_loss=-negative_logs.mean()*weights.mean()
    else:raise ValueError(mode)
    # No normalization by sum(weights): the requested penalty is genuinely reduced.
    return pos_loss+negative_loss


@contextmanager
def loss_override(codes,weights,n,mode,audit):
    original=GAE.recon_loss
    code_tensor=torch.as_tensor(codes,dtype=torch.long)
    weight_tensor=torch.as_tensor(weights,dtype=torch.float32)
    weight_hash=hashlib.sha256();means=[];reduced=[]
    def replacement(model,z,pos,neg=None):
        assert neg is not None and z.device.type=='cpu'
        keys=neg[0]*n+neg[1]
        indices=torch.searchsorted(code_tensor,keys)
        assert bool((indices<len(code_tensor)).all())
        assert torch.equal(code_tensor[indices],keys)
        w=weight_tensor[indices]
        weight_hash.update(w.numpy().tobytes());means.append(float(w.mean()));reduced.append(int((w<1).sum()))
        if mode=='native':return original(model,z,pos,neg)
        return weighted_loss(model,z,pos,neg,w,mode)
    GAE.recon_loss=replacement
    try:
        yield
        audit.update(negative_weight_batches_sha256=weight_hash.hexdigest(),weight_batches=len(means),
            mean_sampled_weight=float(np.mean(means)),min_batch_mean_weight=min(means),max_batch_mean_weight=max(means),
            downweighted_sample_occurrences=sum(reduced))
    finally:GAE.recon_loss=original


def fit(prepared,votes,ids,weights,seed,mode,config=None):
    config=CONFIG if config is None else config
    loss_audit={};codes=prepared['src']*prepared['n']+prepared['dst']
    with loss_override(codes,weights,prepared['n'],mode,loss_audit):
        prediction,audit=previous.paired_fit(prepared,votes,ids,config,seed,3)
    assert loss_audit['weight_batches']==config['epochs']
    return prediction,dict(**audit,**loss_audit,loss_mode=mode)


def save(folder,name,values):
    assert np.isfinite(values).all()
    path=folder/f'{name}.npy';np.save(path,values)
    return dict(path=str(path.relative_to(PACKAGE)),sha256=sha(path))


def verify():
    previous.verify()
    p=json.loads((ROOT/'protocol.json').read_text());seal=json.loads((ROOT/'FROZEN_ALL.json').read_text())
    assert seal['protocol_sha256']==sha(ROOT/'protocol.json')
    assert p['source_sha256']==source_hash() and p['config']==CONFIG and p['seeds']==SEEDS
    assert p['previous_seal_sha256']==sha(PRIOR/'FROZEN_ALL.json')
    records={}
    for d,h in seal['records'].items():
        path=ROOT/'records'/f'{d}.json';assert sha(path)==h;record=json.loads(path.read_text())
        assert record['input']==p['inputs'][d]
        for item in list(record['predictions'].values())+[record['weights'],record['percentiles']]:
            assert sha(PACKAGE/item['path'])==item['sha256']
        records[d]=record
    return p,records


def run():
    if (ROOT/'protocol.json').exists():raise ValueError('Existing protocol; refuse overwrite')
    _,old=previous.verify();inputs={d:diag.load_inputs(d) for d in DATASETS}
    p=dict(datasets=DATASETS,seeds=SEEDS,config=CONFIG,depth=3,source_sha256=source_hash(),
        previous_seal_sha256=sha(PRIOR/'FROZEN_ALL.json'),inputs={d:data[-1] for d,data in inputs.items()},
        weight_rule=dict(start_percentile=START_PERCENTILE,min_weight=MIN_WEIGHT,
            formula='r=(midrank(raw_acat)-1)/(N-1); w=1-0.9*clip((r-0.9)/0.1,0,1)',
            interpretation='Rank support, not calibrated probability. Only upper-decile support reduces penalty; same rule on both datasets.'),
        modes=['native','confidence','uniform'],
        uniform_control='For each identical sampled negative batch, multiply every negative log-loss by mean(w) from that batch. Matches total weight mass but removes edge-specific allocation.',
        invariant='Fixed 0.4/30% voting graph, positives, identity features, encoder, bilinear decoder, optimizer and 300 epochs. Match native initial states and all sampled negative indices for each seed. No hard-negative mining or extra random draws.',
        positive_loss='Native unchanged positive BCE; sampled negatives keep their original pool and count.',
        aggregation='Mean of the same three seeds per mode; equal-weight ACAT over 28 raw algorithms plus ONE model mean.',
        evaluation='Freeze every mode and seed on BOTH datasets before separate gold scorer. No gold in training/tuning, no threshold/weight sweep, no default changes.',
        primary='AUPR and TP/FP/FN at top 1000 labelled directed pairs, GCN-only and raw+GCN; compare confidence with native AND equal-mass uniform reduction.',
        secondary='100/500/2000 labelled budgets, seed results, input/outside-input TP/FP, gained/lost truths and false edges.',
        caveat='Previously examined benchmarks, fixed diagnostic test. Algorithm-derived positive edges are noisy; this is not standard PU learning.')
    dump(ROOT/'protocol.json',p)
    for dataset,data in inputs.items():
        start=time.monotonic();genes,src,dst,ids,scores,provenance=data
        assert old[dataset]['input']==provenance
        folder=ROOT/'artifacts'/dataset;folder.mkdir(parents=True,exist_ok=True)
        percentiles,weights=support_weights(scores['raw_acat'])
        weight_ref=save(folder,'negative_weights',weights);rank_ref=save(folder,'acat_percentiles',percentiles)
        prepared=dict(n=len(genes),genes=genes.tolist(),src=src,dst=dst,directed=True)
        predictions={'raw_acat':old[dataset]['predictions']['raw_acat'],
            'gcn_native':old[dataset]['predictions']['gcn3'],'combined_native':old[dataset]['predictions']['combined3']}
        values={m:[] for m in ['confidence','uniform']};audits=[];checks=[]
        for seed in SEEDS:
            paired={}
            for mode in ['native','confidence','uniform']:
                M,a=fit(prepared,scores['vote_count'],ids,weights,seed,mode);v=M[src,dst].copy();del M
                if mode=='native':
                    ref=old[dataset]['predictions'][f'gcn3_seed{seed}'];expected=np.load(PACKAGE/ref['path'])
                    np.testing.assert_allclose(v,expected,rtol=1e-5,atol=1e-6)
                    a.update(frozen_max_abs_error=float(np.max(np.abs(v-expected))),frozen_bit_identical=bool(np.array_equal(v,expected)))
                    original=next(b for b in old[dataset]['audits'] if b['depth']==3 and b['seed']==seed)
                    previous.assert_pair(a,original)
                else:values[mode].append(v)
                predictions[f'gcn_{mode}_seed{seed}']=save(folder,f'gcn_{mode}_seed{seed}',v)
                paired[mode]=a;audits.append(a)
                print(dataset,seed,mode,'frozen',flush=True)
            for mode in ['confidence','uniform']:
                previous.assert_pair(paired[mode],paired['native'])
                assert paired[mode]['negative_weight_batches_sha256']==paired['native']['negative_weight_batches_sha256']
            checks.append(dict(seed=seed,initialization_negative_indices_and_weight_batches_identical=True))
        names=json.loads((ROOT.parent/'ecoli_voting_gcn_2026-12'/'protocol.json').read_text())['members'];assert len(names)==28
        total=np.zeros(len(src),dtype=np.float64)
        for name in names:
            v=np.asarray(np.load(ROOT.parent/'gcn_features_2026-12'/'artifacts'/dataset/'predictions'/f'raw__{name}.npy'),dtype=np.float64)
            total+=previous.ref._cauchy(previous.ref._rank_pvalues(v))
        np.testing.assert_allclose(previous.ref.from_cauchy(total/28),scores['raw_acat'],rtol=1e-13,atol=1e-13)
        for mode in ['confidence','uniform']:
            mean=np.mean(np.stack(values[mode]),axis=0)
            predictions[f'gcn_{mode}']=save(folder,f'gcn_{mode}',mean)
            predictions[f'combined_{mode}']=save(folder,f'combined_{mode}',previous.ref.with_extra(total,28,mean))
        pool=np.ones(len(src),bool);pool[ids]=False
        dump(ROOT/'records'/f'{dataset}.json',dict(input=provenance,predictions=predictions,weights=weight_ref,percentiles=rank_ref,
            audits=audits,paired_checks=checks,mean_pool_weight=float(weights[pool].mean()),pool_fraction_downweighted=float((weights[pool]<1).mean()),seconds=time.monotonic()-start))
    dump(ROOT/'FROZEN_ALL.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),records={d:sha(ROOT/'records'/f'{d}.json') for d in DATASETS}))
    verify();print('ALL MODES, SEEDS AND BOTH DATASETS FROZEN; no gold read.',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);run()
