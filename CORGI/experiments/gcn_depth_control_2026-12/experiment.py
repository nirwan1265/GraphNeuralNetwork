"""Paired two/three propagation-layer control; training never reads gold."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
sys.path.insert(0,str(PACKAGE))
from corgi.models.encoders import GCNEncoder
from corgi.tuning.heldout import fit_graph
import corgi.training.train as training


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


DIAG_ROOT=ROOT.parent/'frozen_path_diagnostics_2026-12'
diag=load_module(DIAG_ROOT/'diagnostics.py','frozen_paths')
ref=load_module(ROOT.parent/'ecoli_voting_gcn_2026-12'/'experiment.py','original_gcn')
DATASETS=list(diag.DATASETS)
CONFIG=dict(ref.CONFIG)
SEEDS=list(ref.SEEDS)


def sha(path):return diag.sha(path)
def dump(path,obj):diag.dump(path,obj)


def source_hash():
    h=hashlib.sha256()
    paths=sorted((PACKAGE/'corgi').rglob('*.py'))+sorted(ROOT.glob('*.py'))+[
        DIAG_ROOT/'diagnostics.py',ROOT.parent/'ecoli_voting_gcn_2026-12'/'experiment.py',
        ROOT.parent/'voting_gcn_transfer_2026-12'/'experiment.py']
    for p in paths:h.update(str(p.relative_to(PACKAGE)).encode());h.update(p.read_bytes())
    return h.hexdigest()


def tensor_hash(items):
    h=hashlib.sha256()
    for name,value in items:
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class TwoLayerEncoder(GCNEncoder):
    """Bypass conv2 only; keep the normalizer, dropout and residual block.

    conv2 is allocated but never used, solely to preserve original initializer
    RNG consumption and hence conv3/decoder initialization and sampled negatives.
    Its gradient stays None and Adam never updates it. Two active GCNConv calls.
    """
    def forward(self,x,edge_index,edge_weight=None):
        x1=F.relu(self.conv1(x,edge_index,edge_weight))
        x2=F.relu(self.bn1(x1))
        x2=self.dropout(x2)+x1
        return F.relu(self.conv3(x2,edge_index,edge_weight))


@contextmanager
def instrument(depth,audit):
    original_encoder=training.GCNEncoder
    original_decoder=training.build_decoder
    original_randint=torch.randint
    base=original_encoder if depth==3 else TwoLayerEncoder
    negative_hash=hashlib.sha256();holders={};calls=[]

    class CapturedEncoder(base):
        def forward(self,*args,**kwargs):
            if 'initial_encoder_sha256' not in audit:
                audit['initial_encoder_sha256']=tensor_hash(self.state_dict().items())
                audit['initial_middle_sha256']=tensor_hash(self.conv2.state_dict().items())
                holders['encoder']=self
            return super().forward(*args,**kwargs)

    def captured_decoder(*args,**kwargs):
        decoder=original_decoder(*args,**kwargs)
        audit['initial_decoder_sha256']=tensor_hash(decoder.state_dict().items())
        return decoder

    def captured_randint(*args,**kwargs):
        result=original_randint(*args,**kwargs)
        negative_hash.update(result.detach().cpu().numpy().tobytes());calls.append(result.numel())
        return result

    training.GCNEncoder=CapturedEncoder
    training.build_decoder=captured_decoder
    torch.randint=captured_randint
    try:
        yield
        encoder=holders['encoder']
        audit.update(negative_indices_sha256=negative_hash.hexdigest(),negative_sample_calls=len(calls),
            negative_samples_per_epoch=calls[0],all_negative_batches_same_size=len(set(calls))==1,
            middle_gradient_absent=all(p.grad is None for p in encoder.conv2.parameters()),
            middle_parameters_unchanged=tensor_hash(encoder.conv2.state_dict().items())==audit['initial_middle_sha256'],
            allocated_encoder_parameters=sum(p.numel() for p in encoder.parameters()),
            active_encoder_parameters=sum(p.numel() for name,p in encoder.named_parameters() if depth==3 or not name.startswith('conv2.')))
        if depth==2:assert audit['middle_gradient_absent'] and audit['middle_parameters_unchanged']
    finally:
        training.GCNEncoder=original_encoder
        training.build_decoder=original_decoder
        torch.randint=original_randint


def paired_fit(prepared,votes,ids,config,seed,depth):
    audit=dict(seed=seed,depth=depth)
    with instrument(depth,audit):M=fit_graph(prepared,votes,ids,config,seed)
    assert audit['negative_sample_calls']==config['epochs']
    assert audit['negative_samples_per_epoch']==len(ids) and audit['all_negative_batches_same_size']
    return M,audit


def assert_pair(a,b):
    for key in ['initial_encoder_sha256','initial_decoder_sha256','negative_indices_sha256',
                'negative_sample_calls','negative_samples_per_epoch']:
        assert a[key]==b[key],f'Unmatched {key}'


def historical_seed(dataset,seed):
    if dataset=='dream5_net3_ecoli':
        path=ROOT.parent/'ecoli_voting_gcn_2026-12'/'fits'/'c04_a30.json'
        item=json.loads(path.read_text())['predictions'][f'gcn_c04_a30_seed{seed}']
    else:
        path=ROOT.parent/'voting_gcn_transfer_2026-12'/'predictions.json'
        item=json.loads(path.read_text())['predictions'][f'gcn_seed{seed}']
    p=PACKAGE/item['path'];assert sha(p)==item['sha256']
    return np.load(p)


def save_vector(folder,name,values,records,**meta):
    assert values.ndim==1 and np.isfinite(values).all()
    path=folder/f'{name}.npy';np.save(path,values)
    records[name]=dict(path=str(path.relative_to(PACKAGE)),sha256=sha(path),**meta)


def verify():
    p=json.loads((ROOT/'protocol.json').read_text());seal=json.loads((ROOT/'FROZEN_ALL.json').read_text())
    assert sha(ROOT/'protocol.json')==seal['protocol_sha256'] and p['source_sha256']==source_hash()
    assert p['config']==CONFIG and p['seeds']==SEEDS
    records={}
    for dataset in DATASETS:
        path=ROOT/'records'/f'{dataset}.json';assert sha(path)==seal['records'][dataset]
        r=json.loads(path.read_text());assert r['input']==p['inputs'][dataset]
        for item in r['predictions'].values():assert sha(PACKAGE/item['path'])==item['sha256']
        records[dataset]=r
    return p,records


def run():
    if (ROOT/'protocol.json').exists():raise ValueError('Existing run; refuse overwrite')
    inputs={d:diag.load_inputs(d) for d in DATASETS}
    protocol=dict(datasets=DATASETS,config=CONFIG,seeds=SEEDS,depths=[3,2],
        inputs={d:data[-1] for d,data in inputs.items()},source_sha256=source_hash(),
        graph='Unchanged 0.4 cutoff / 30% agreement; nine of the same 28 methods; all selected positives',
        architecture='Three layers unchanged. Two layers bypass conv2 while retaining BatchNorm/ReLU/dropout/residual; conv1 and conv3 active, widths 32->16.',
        pairing='Original constructor retained, including inactive conv2, to preserve shared initializer RNG. Verify initial encoder/decoder hashes and all 300 negative batches match per seed.',
        baseline_check='Fresh depth-3 per-seed predictions must reproduce frozen per-seed predictions within rtol=1e-5, atol=1e-6, before any labels; report exactness and maximum errors.',
        primary_metric='FP at top 1000 labelled pairs, separately GCN-only and raw+GCN on each dataset; lower FP at fixed K implies higher TP.',
        secondary='AUPR/AUROC; FP/TP/FN at 100/500/2000; path-stratified non-input false positives; fixed 0.5 operating points with selected budgets.',
        evaluation='Freeze both depths, all seeds, both datasets, then external labelled ordered TF-target scoring. No gold in training or tuning, no sweep or defaults change.')
    dump(ROOT/'protocol.json',protocol)
    for dataset,data in inputs.items():
        start=time.monotonic();genes,src,dst,ids,scores,provenance=data
        folder=ROOT/'artifacts'/dataset;folder.mkdir(parents=True,exist_ok=True)
        preds={};audits=[];values={3:[],2:[]};agreement=[]
        for name,key in [('raw_acat','raw_acat'),('historical_gcn3','gcn'),('historical_combined3','raw_plus_gcn')]:
            save_vector(folder,name,scores[key],preds,kind=name)
        prepared=dict(n=len(genes),genes=genes.tolist(),src=src,dst=dst,directed=True)
        for seed in SEEDS:
            pair={}
            for depth in [3,2]:
                M,a=paired_fit(prepared,scores['vote_count'],ids,CONFIG,seed,depth)
                v=M[src,dst].copy();del M
                if depth==3:
                    old=historical_seed(dataset,seed)
                    a['historical_max_abs_error']=float(np.max(np.abs(v-old)))
                    a['historical_bit_identical']=bool(np.array_equal(v,old))
                    np.testing.assert_allclose(v,old,rtol=1e-5,atol=1e-6)
                save_vector(folder,f'gcn{depth}_seed{seed}',v,preds,kind='seed',depth=depth,seed=seed)
                values[depth].append(v);pair[depth]=a;audits.append(a)
            assert_pair(pair[3],pair[2]);agreement.append(dict(seed=seed,initialization_and_negatives_matched=True))
        # Matched equal-weight ACAT over the same 28 raw methods plus one ensemble.
        wp2=ROOT.parent/'gcn_features_2026-12'/'artifacts'/dataset/'predictions'
        names=json.loads((ROOT.parent/'ecoli_voting_gcn_2026-12'/'protocol.json').read_text())['members']
        total=np.zeros(len(src),dtype=np.float64)
        for name in names:total+=ref._cauchy(ref._rank_pvalues(np.asarray(np.load(wp2/f'raw__{name}.npy'),dtype=np.float64)))
        np.testing.assert_allclose(ref.from_cauchy(total/len(names)),scores['raw_acat'],rtol=1e-13,atol=1e-13)
        for depth in [3,2]:
            ensemble=np.mean(np.stack(values[depth]),axis=0)
            save_vector(folder,f'gcn{depth}',ensemble,preds,kind='gcn',depth=depth)
            save_vector(folder,f'combined{depth}',ref.with_extra(total,len(names),ensemble),preds,kind='combined',depth=depth)
        dump(ROOT/'records'/f'{dataset}.json',dict(input=provenance,predictions=preds,
            paired_checks=agreement,audits=audits,seconds=time.monotonic()-start))
        print(f'{dataset}: both depths, all seeds frozen; exact initializations and negatives matched.',flush=True)
    dump(ROOT/'FROZEN_ALL.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),
        records={d:sha(ROOT/'records'/f'{d}.json') for d in DATASETS}))
    verify();print('ALL PREDICTIONS FROZEN FOR BOTH DATASETS. No biological labels read.',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
