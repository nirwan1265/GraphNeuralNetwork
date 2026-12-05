"""Fixed one-layer and no-message-passing controls; training never reads gold."""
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


PREVIOUS_ROOT=ROOT.parent/'gcn_depth_control_2026-12'
previous=load_module(PREVIOUS_ROOT/'experiment.py','frozen_depth_control')
diag=previous.diag
DIAG_ROOT=previous.DIAG_ROOT
ref=previous.ref
CONFIG=dict(previous.CONFIG)
SEEDS=list(previous.SEEDS)
DATASETS=list(previous.DATASETS)
sha=previous.sha
dump=previous.dump
tensor_hash=previous.tensor_hash
save_vector=previous.save_vector


def source_hash():
    h=hashlib.sha256()
    h.update(previous.source_hash().encode())
    h.update(sha(PREVIOUS_ROOT/'experiment.py').encode())
    for p in sorted(ROOT.glob('*.py')):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()


def local_transform(conv,x):
    # The learned GCN channel transform, without any adjacency/degree information.
    out=conv.lin(x)
    if conv.bias is not None:out=out+conv.bias
    return out


class OneLayerEncoder(GCNEncoder):
    message_steps=1

    def forward(self,x,edge_index,edge_weight=None):
        x1=F.relu(self.conv1(x,edge_index,edge_weight) if self.message_steps else local_transform(self.conv1,x))
        x2=self.dropout(F.relu(self.bn1(x1)))+x1
        return F.relu(local_transform(self.conv3,x2))


class NoMessageEncoder(OneLayerEncoder):
    message_steps=0


@contextmanager
def instrument(depth,audit):
    original_encoder=training.GCNEncoder
    original_decoder=training.build_decoder
    original_randint=torch.randint
    base={3:original_encoder,2:previous.TwoLayerEncoder,1:OneLayerEncoder,0:NoMessageEncoder}[depth]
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
        if depth<3:assert audit['middle_gradient_absent'] and audit['middle_parameters_unchanged']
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


def verify():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    seal=json.loads((ROOT/'FROZEN_ALL.json').read_text())
    assert sha(ROOT/'protocol.json')==seal['protocol_sha256']
    assert protocol['source_sha256']==source_hash()
    assert protocol['config']==CONFIG and protocol['seeds']==SEEDS
    previous.verify()
    assert sha(PREVIOUS_ROOT/'FROZEN_ALL.json')==protocol['previous_seal_sha256']
    records={}
    for dataset in DATASETS:
        path=ROOT/'records'/f'{dataset}.json'
        assert sha(path)==seal['records'][dataset]
        r=json.loads(path.read_text());assert r['input']==protocol['inputs'][dataset]
        for item in r['predictions'].values():assert sha(PACKAGE/item['path'])==item['sha256']
        records[dataset]=r
    return protocol,records


def run():
    if (ROOT/'protocol.json').exists():raise ValueError('Existing run; refuse overwrite')
    prior_protocol,prior_records=previous.verify()
    inputs={d:diag.load_inputs(d) for d in DATASETS}
    for d,data in inputs.items():assert data[-1]==prior_protocol['inputs'][d]
    protocol=dict(datasets=DATASETS,config=CONFIG,seeds=SEEDS,new_depths=[1,0],frozen_depths=[2,3],
        inputs={d:data[-1] for d,data in inputs.items()},source_sha256=source_hash(),
        previous_seal_sha256=sha(PREVIOUS_ROOT/'FROZEN_ALL.json'),
        graph='Same 0.4/30% directed voting graphs, same 28 members, positives and eligible pseudo-negative pools',
        architecture='Both bypass conv2 like the frozen 2-layer control. One layer retains conv1 aggregation and replaces conv3 aggregation with its node-wise linear transform. Zero replaces conv1 aggregation too. Widths 32->16, BN/ReLU/dropout/residual and decoder unchanged.',
        no_message_meaning='No graph-neighbour or degree aggregation. Graph edges still supervise reconstruction loss; batchnorm still shares global batch statistics. Node-wise identity-feature encoder, not unconstrained free 16-dimensional vectors.',
        pairing='Keep original constructor including inactive conv2; exact initial encoder and decoder hashes and 300 negative batches must match frozen 2/3-layer audit for every seed.',
        primary='TP/FP/FN at top 1000 labelled ordered pairs, GCN-only and raw+model separately. Compare both new arms with BOTH frozen depths, not a selected winner.',
        secondary='AUPR/AUROC, 100/500/2000 budgets, input-edge vs non-input TP/FP and directed path categories, gains/losses, >=0.5 operating points with budgets.',
        evaluation='Freeze both new arms and all seeds on both datasets before gold access by external scorer. No gold in training or tuning; no threshold/seed/model selection or defaults change.',
        caveat='Previously examined benchmarks; one fixed diagnostic ablation, not pristine held-out validation.')
    dump(ROOT/'protocol.json',protocol)
    for dataset,data in inputs.items():
        start=time.monotonic();genes,src,dst,ids,scores,provenance=data
        folder=ROOT/'artifacts'/dataset;folder.mkdir(parents=True,exist_ok=True)
        prior=prior_records[dataset]
        predictions={k:v for k,v in prior['predictions'].items() if not k.startswith('historical_')}
        audits=[];checks=[];values={1:[],0:[]}
        prepared=dict(n=len(genes),genes=genes.tolist(),src=src,dst=dst,directed=True)
        for seed in SEEDS:
            old=next(a for a in prior['audits'] if a['seed']==seed and a['depth']==2)
            for depth in [1,0]:
                M,audit=paired_fit(prepared,scores['vote_count'],ids,CONFIG,seed,depth)
                assert_pair(audit,old)
                assert audit['active_encoder_parameters']==old['active_encoder_parameters']
                v=M[src,dst].copy();del M
                save_vector(folder,f'gcn{depth}_seed{seed}',v,predictions,kind='seed',depth=depth,seed=seed)
                values[depth].append(v);audits.append(audit)
                checks.append(dict(seed=seed,depth=depth,matched_frozen_initialization_negatives_and_active_parameter_count=True))
        names=json.loads((ROOT.parent/'ecoli_voting_gcn_2026-12'/'protocol.json').read_text())['members']
        wp2=ROOT.parent/'gcn_features_2026-12'/'artifacts'/dataset/'predictions'
        total=np.zeros(len(src),dtype=np.float64)
        for name in names:total+=ref._cauchy(ref._rank_pvalues(np.asarray(np.load(wp2/f'raw__{name}.npy'),dtype=np.float64)))
        np.testing.assert_allclose(ref.from_cauchy(total/len(names)),scores['raw_acat'],rtol=1e-13,atol=1e-13)
        for depth in [1,0]:
            ensemble=np.mean(np.stack(values[depth]),axis=0)
            save_vector(folder,f'gcn{depth}',ensemble,predictions,kind='gcn',depth=depth)
            save_vector(folder,f'combined{depth}',ref.with_extra(total,len(names),ensemble),predictions,kind='combined',depth=depth)
        dump(ROOT/'records'/f'{dataset}.json',dict(input=provenance,predictions=predictions,
            audits=audits,paired_checks=checks,seconds=time.monotonic()-start))
        print(f'{dataset}: new 1/0-layer predictions frozen; paired hashes match frozen controls.',flush=True)
    dump(ROOT/'FROZEN_ALL.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),
        records={d:sha(ROOT/'records'/f'{d}.json') for d in DATASETS}))
    verify();print('ALL NEW PREDICTIONS FROZEN ON BOTH DATASETS; no biological labels read.',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
