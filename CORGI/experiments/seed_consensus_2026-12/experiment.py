"""100 independently seeded two-layer fits; never reads biological labels."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import torch
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
PRIOR=ROOT.parent/'gcn_depth_control_2026-12'
spec=importlib.util.spec_from_file_location('frozen_depth_control',PRIOR/'experiment.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
diag,sha,dump=previous.diag,previous.sha,previous.dump
DATASETS=list(previous.DATASETS)
CONFIG=dict(previous.CONFIG)
SEEDS=list(range(2026,2126))
THRESHOLDS=[50,60,70,80,90]


def source_hash():
    h=hashlib.sha256(previous.source_hash().encode())
    for p in sorted(ROOT.glob('*.py')):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()


def item(path):return dict(path=str(path.relative_to(PACKAGE)),sha256=sha(path))


def read_protocol():
    p=json.loads((ROOT/'protocol.json').read_text())
    assert p['source_sha256']==source_hash() and p['seeds']==SEEDS and p['config']==CONFIG
    return p


def cached_input(dataset,p):
    ref=p['cached_inputs'][dataset];path=PACKAGE/ref['path'];assert sha(path)==ref['sha256']
    with np.load(path) as z:return {k:z[k] for k in z.files}


def selected_ids(scores,k):return diag.order(scores,np.arange(len(scores)))[:k]


def consensus_score(counts,mean):
    return counts.astype(float)+.5*(rankdata(mean,method='average')-1)/max(len(mean)-1,1)


def prepare():
    if (ROOT/'protocol.json').exists():raise ValueError('Existing protocol; refuse overwrite')
    _,old=previous.verify()
    inputs={d:diag.load_inputs(d) for d in DATASETS}
    refs={};preflight={}
    for dataset,data in inputs.items():
        genes,src,dst,ids,scores,provenance=data
        assert provenance==old[dataset]['input']
        folder=ROOT/'artifacts'/dataset;folder.mkdir(parents=True,exist_ok=True)
        path=folder/'input.npz'
        np.savez(path,genes=genes,src=src,dst=dst,ids=ids,votes=scores['vote_count'])
        refs[dataset]=item(path)
    protocol=dict(datasets=DATASETS,seeds=SEEDS,thresholds_percent=THRESHOLDS,depth=2,config=CONFIG,
        source_sha256=source_hash(),previous_seal_sha256=sha(PRIOR/'FROZEN_ALL.json'),cached_inputs=refs,
        inputs={d:data[-1] for d,data in inputs.items()},budgets={d:len(data[3]) for d,data in inputs.items()},
        references={d:{k:old[d]['predictions'][k] for k in ['raw_acat','gcn2']} for d in DATASETS},
        graph='Unchanged 0.4 score / 30% algorithm-agreement voting graph; all 28 raw outputs frozen; no edge dropout or resampling.',
        training='Same two-layer implementation, 300 epochs, directed bilinear decoder, identity features and original reconstruction loss. Seed changes initialization, dropout and sampled negatives.',
        selection='Each run selects exactly the original input-graph edge budget from ALL eligible directed TF-target pairs; stable candidate-index ties. Keep edges selected in at least 50/60/70/80/90 of 100 runs.',
        aggregation='Arithmetic mean of 100 normalized score vectors; vote count and full ranking by vote count then mean score. Thresholds define nested subsets of one ranking, not five different full rankings.',
        evaluation='All 200 fits, both means, counts and all 10 strict subsets must freeze before external scorer reads gold. No gold in training/tuning; report every requested threshold; no best-threshold selection.',
        comparison='AUPR and TP/FP/FN at top 100/500/1000/2000 labelled pairs; strict subset coverage/precision/recall and same all-candidate and labelled budgets versus raw ACAT, mean100 and frozen 3-seed two-layer mean.',
        caveat='Previously examined benchmarks, diagnostic only. Seed stability is not biological correctness. Earlier repeated-fit DREAM4 experiment used a different architecture/input design.')
    dump(ROOT/'protocol.json',protocol)
    for dataset,data in inputs.items():
        genes,src,dst,ids,scores,_=data
        prepared=dict(n=len(genes),genes=genes.tolist(),src=src,dst=dst,directed=True)
        M,audit=previous.paired_fit(prepared,scores['vote_count'],ids,CONFIG,2,2)
        expected=np.load(PACKAGE/old[dataset]['predictions']['gcn2_seed2']['path'])
        actual=M[src,dst];np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)
        oldaudit=next(a for a in old[dataset]['audits'] if a['depth']==2 and a['seed']==2)
        previous.assert_pair(audit,oldaudit)
        preflight[dataset]=dict(max_abs_error=float(np.max(np.abs(actual-expected))),bit_identical=bool(np.array_equal(actual,expected)),audit=audit)
    dump(ROOT/'PREFLIGHT.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),checks=preflight))
    print('Preflight complete; frozen two-layer control reproduced before 100 new seeds.',flush=True)


def fit_shard(index):
    p=read_protocol();pre=json.loads((ROOT/'PREFLIGHT.json').read_text())
    assert pre['protocol_sha256']==sha(ROOT/'protocol.json')
    assert 0<=index<8
    dataset=DATASETS[index//4];chunk=index%4;seeds=SEEDS[chunk*25:(chunk+1)*25]
    manifest=ROOT/'shards'/f'{index}.json'
    if manifest.exists():raise ValueError('Existing shard; refuse overwrite')
    data=cached_input(dataset,p)
    prepared=dict(n=len(data['genes']),genes=data['genes'].tolist(),src=data['src'],dst=data['dst'],directed=True)
    fits=[];started=time.monotonic()
    for seed in seeds:
        path=ROOT/'artifacts'/dataset/f'seed_{seed}.npy'
        if path.exists():raise ValueError(f'Existing prediction {path}')
        before=time.monotonic()
        M,audit=previous.paired_fit(prepared,data['votes'],data['ids'],CONFIG,seed,2)
        v=M[data['src'],data['dst']].copy();del M
        assert np.isfinite(v).all();np.save(path,v)
        audit.update(seconds=time.monotonic()-before)
        record=dict(seed=seed,prediction=item(path),audit=audit)
        dump(ROOT/'fits'/dataset/f'{seed}.json',record);fits.append(record)
        print(dataset,seed,'frozen',round(audit['seconds'],2),'seconds',flush=True)
    dump(manifest,dict(dataset=dataset,seeds=seeds,protocol_sha256=sha(ROOT/'protocol.json'),fits=fits,seconds=time.monotonic()-started))


def aggregate():
    p=read_protocol();previous.verify()
    assert p['previous_seal_sha256']==sha(PRIOR/'FROZEN_ALL.json')
    if (ROOT/'FROZEN_ALL.json').exists():raise ValueError('Already frozen')
    shards={}
    for i in range(8):
        path=ROOT/'shards'/f'{i}.json';s=json.loads(path.read_text())
        assert s['protocol_sha256']==sha(ROOT/'protocol.json')
        assert s['dataset']==DATASETS[i//4] and s['seeds']==SEEDS[(i%4)*25:(i%4+1)*25]
        shards[i]=s
    for dataset in DATASETS:
        data=cached_input(dataset,p);n=len(data['src']);k=p['budgets'][dataset]
        fits=sorted([f for s in shards.values() if s['dataset']==dataset for f in s['fits']],key=lambda f:f['seed'])
        assert [f['seed'] for f in fits]==SEEDS
        for field in ['initial_encoder_sha256','initial_decoder_sha256','negative_indices_sha256']:
            assert len({f['audit'][field] for f in fits})==100,field
        total=np.zeros(n,dtype=np.float64);counts=np.zeros(n,dtype=np.uint16)
        top_lists=[]
        for f in fits:
            path=PACKAGE/f['prediction']['path'];assert sha(path)==f['prediction']['sha256']
            v=np.load(path);assert v.shape==(n,) and np.isfinite(v).all()
            ids=selected_ids(v,k);assert len(ids)==k
            counts[ids]+=1;total+=v;top_lists.append(ids)
        assert int(counts.sum())==100*k and counts.max()<=100
        mean=total/100;ranking=consensus_score(counts,mean)
        folder=ROOT/'artifacts'/dataset;predictions=dict(p['references'][dataset])
        for name,v in [('mean100',mean),('frequency_rank',ranking),('frequency',counts/100)]:
            path=folder/f'{name}.npy';np.save(path,v);predictions[name]=item(path)
        path=folder/'top_ids100.npy';np.save(path,np.stack(top_lists));top_ref=item(path)
        path=folder/'vote_counts.npy';np.save(path,counts);count_ref=item(path)
        masks={};inside=np.zeros(n,bool);inside[data['ids']]=True
        for t in THRESHOLDS:
            mask=counts>=t;path=folder/f'selected_{t}.npy';np.save(path,mask)
            masks[str(t)]=dict(**item(path),selected=int(mask.sum()),input_edges=int((mask&inside).sum()),outside_input=int((mask&~inside).sum()))
        dump(ROOT/'records'/f'{dataset}.json',dict(input=p['inputs'][dataset],fits=fits,predictions=predictions,
            vote_counts=count_ref,top_ids=top_ref,subsets=masks,vote_histogram=np.bincount(counts,minlength=101).tolist()))
        print(dataset,'all 100 seeds aggregated', {t:m['selected'] for t,m in masks.items()},flush=True)
    dump(ROOT/'FROZEN_ALL.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),preflight_sha256=sha(ROOT/'PREFLIGHT.json'),
        shards={str(i):sha(ROOT/'shards'/f'{i}.json') for i in range(8)},
        records={d:sha(ROOT/'records'/f'{d}.json') for d in DATASETS}))
    verify();print('ALL 200 FITS AND ALL THRESHOLDS FROZEN BEFORE GOLD ACCESS.',flush=True)


def verify():
    p=read_protocol();seal=json.loads((ROOT/'FROZEN_ALL.json').read_text())
    assert seal['protocol_sha256']==sha(ROOT/'protocol.json')
    assert seal['preflight_sha256']==sha(ROOT/'PREFLIGHT.json')
    previous.verify();assert p['previous_seal_sha256']==sha(PRIOR/'FROZEN_ALL.json')
    for i,h in seal['shards'].items():assert sha(ROOT/'shards'/f'{i}.json')==h
    records={}
    for d,h in seal['records'].items():
        path=ROOT/'records'/f'{d}.json';assert sha(path)==h;r=json.loads(path.read_text())
        all_items=list(r['predictions'].values())+list(r['subsets'].values())+[r['vote_counts'],r['top_ids']]+[f['prediction'] for f in r['fits']]
        for ref in all_items:assert sha(PACKAGE/ref['path'])==ref['sha256']
        records[d]=r
    return p,records


if __name__=='__main__':
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','fit','aggregate']);parser.add_argument('--index',type=int)
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='fit':fit_shard(args.index)
    else:aggregate()
