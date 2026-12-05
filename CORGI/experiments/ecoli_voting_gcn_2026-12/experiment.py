"""Fixed GCN fits on all frozen E. coli voting graphs. Never reads biological labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.stats import rankdata
import torch

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
GRID=ROOT.parent/'ecoli_voting_grid_2026-12'
WP2=ROOT.parent/'gcn_features_2026-12'
sys.path.insert(0,str(PACKAGE))
from corgi.fusion.combine import acat,_cauchy,_rank_pvalues
from corgi.tuning.heldout import fit_graph

DATASET='dream5_net3_ecoli'
CONFIG=dict(epochs=300,hidden=16,embedding_dim=16,dropout=.01,lr=.01,
            weight_decay=1e-8,feature_mode='identity',keep_weights=False,
            normalization='symmetric',decoder='bilinear')
SEEDS=[0,1,2]
PRIMARY='c05_a50'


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
    for path in sorted((PACKAGE/'corgi').rglob('*.py'))+sorted(ROOT.glob('*.py')):
        h.update(str(path.relative_to(PACKAGE)).encode());h.update(path.read_bytes())
    return h.hexdigest()


def from_cauchy(total):
    total=np.asarray(total,dtype=np.float64)
    p=np.empty_like(total);positive=total>0
    p[positive]=np.arctan(1/total[positive])/np.pi
    p[~positive]=.5-np.arctan(total[~positive])/np.pi
    return -np.log10(np.maximum(p,1e-300))


def with_extra(raw_sum,members,extra):
    return from_cauchy((raw_sum+_cauchy(_rank_pvalues(extra)))/(members+1))


def frozen_baseline(total,members,path):
    """Check cached arithmetic, but preserve the original frozen scores exactly."""
    expected=np.load(path)
    recomputed=from_cauchy(total/members)
    # Same tolerance as the existing cached-ACAT equivalence test. Different
    # compute-node floating-point implementations need not be bit-identical.
    np.testing.assert_allclose(recomputed,expected,rtol=1e-13,atol=1e-13)
    return expected,dict(max_absolute_difference=float(np.max(np.abs(recomputed-expected))),
                         rtol=1e-13,atol=1e-13,baseline_source='original frozen WP2 scores')


def save_vector(name,values,records,**meta):
    values=np.asarray(values)
    if values.ndim!=1 or not np.isfinite(values).all():raise ValueError('Invalid prediction vector')
    path=ROOT/'artifacts'/f'{name}.npy';path.parent.mkdir(parents=True,exist_ok=True)
    np.save(path,values)
    records[name]=dict(path=str(path.relative_to(PACKAGE)),sha256=sha(path),**meta)


def prepare():
    if (ROOT/'protocol.json').exists():raise ValueError('Protocol exists; refusing overwrite')
    grid=json.loads((GRID/'frozen.json').read_text())
    if sha(GRID/'protocol.json')!=grid['protocol_sha256']:raise ValueError('Changed graph protocol')
    for filename,digest in grid['report_sha256'].items():
        if sha(GRID/filename)!=digest:raise ValueError('Changed graph report')
    for filename,digest in grid['artifacts_sha256'].items():
        if sha(GRID/'artifacts'/filename)!=digest:raise ValueError('Changed graph artifact')
    with (GRID/'results.csv').open() as f:rows=list(csv.DictReader(f))
    graphs=[]
    for index,row in enumerate(rows):
        c=float(row['score_cutoff']);a=int(row['agreement_percent'])
        graphs.append(dict(index=index,key=f'c{round(c*10):02d}_a{a}',score_cutoff=c,
            agreement_percent=a,edges=int(row['edges']),required_votes=int(row['required_votes']),
            filename=f'graph_score_{c:.1f}_agreement_{a}.npz'))
    if len(graphs)!=49 or len({g['key'] for g in graphs})!=49:raise ValueError('Incomplete grid')
    old_record=WP2/'records'/DATASET
    old=json.loads((old_record/'frozen.json').read_text())
    old_seal=json.loads((WP2/'FROZEN_ALL.json').read_text())
    if sha(old_record/'frozen.json')!=old_seal[DATASET] or not old['directed']:raise ValueError('Changed WP2 input')
    names=sorted(old['members']);m=len(names)
    if m!=28:raise ValueError('Expected original 28 members')
    source=WP2/'artifacts'/DATASET/'predictions'
    required=['pairs.npz','acat__raw.npy']+[f'raw__{a}.npy' for a in names]
    for filename in required:
        if sha(source/filename)!=old['files'][filename]:raise ValueError('Changed frozen raw score')
    with np.load(GRID/'artifacts'/'candidate_pairs.npz') as z,np.load(source/'pairs.npz') as original:
        for field in ['genes','source','target']:
            if not np.array_equal(z[field],original[field]):raise ValueError('Candidate mapping differs')
        genes=z['genes'];src=z['source'];dst=z['target']
    if (src==dst).any() or (np.diff(src*len(genes)+dst)<=0).any():raise ValueError('Invalid candidate pairs')
    write_json(ROOT/'protocol.json',dict(dataset=DATASET,graphs=graphs,config=CONFIG,seeds=SEEDS,
        primary_graph=PRIMARY,members=names,genes=len(genes),candidate_pairs=len(src),
        source_sha256=source_hash(),grid_frozen_sha256=sha(GRID/'frozen.json'),
        wp2_frozen_sha256=sha(old_record/'frozen.json'),
        raw_input_sha256={filename:old['files'][filename] for filename in required},
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PACKAGE,text=True).strip(),
        training='All selected graph edges, no additional cutoff; binary ordered positives; uniformly sampled other eligible TF-target pairs as pseudo-negatives; no biological labels or early stopping',
        direction='Directed propagation and asymmetric bilinear decoder; never symmetrize predictions',
        averaging='Mean predictions over seeds 0,1,2; no best seed selection',
        empty_graphs='Record not_trainable_empty_graph; retain no-GCN baselines, no fabricated GCN prediction',
        baselines=['raw ACAT','28 raw algorithms','binary voting graph at every setting','vote count for each score cutoff','vote count with raw-ACAT tie break','raw algorithms plus binary graph as one ACAT member'],
        model_outputs=['GCN only','raw algorithms plus one GCN ensemble as an ACAT member','individual seed predictions as diagnostics'],
        evaluation='Freeze ALL planned outputs before external scoring on labelled ordered TF-target pairs only; AUPR/AUROC; fixed labelled budgets and actual binary operating points',
        fixed_gcn_binary_threshold=.5,
        interpretation='Primary 0.5/50% setting fixed before evaluation. Report all settings; any observed maximum across grid is post-hoc descriptive, not label-free model selection or independent validation. No defaults changed.'))
    out=ROOT/'artifacts';out.mkdir(exist_ok=True)
    shutil.copyfile(GRID/'artifacts'/'candidate_pairs.npz',out/'pairs.npz')
    (ROOT/'members.txt').write_text('\n'.join(names)+'\n')
    records={};total=np.zeros(len(src),dtype=np.float64)
    for name in names:
        path=source/f'raw__{name}.npy'
        v=np.load(path,mmap_mode='r')
        total+=_cauchy(_rank_pvalues(v))
        records[f'algorithm__{name}']=dict(path=str(path.relative_to(PACKAGE)),sha256=sha(path),kind='algorithm',algorithm=name)
    raw,baseline_check=frozen_baseline(total,m,source/'acat__raw.npy')
    save_vector('raw_acat',raw,records,kind='raw_acat')
    np.save(out/'raw_cauchy_sum.npy',total)
    raw_rank=rankdata(raw)/(len(raw)+1)
    for t in range(2,9):
        votes=np.load(GRID/'artifacts'/f'votes_score_{t/10:.1f}.npy',mmap_mode='r')
        save_vector(f'vote_count_c{t:02d}',votes,records,kind='vote_count',score_cutoff=t/10)
        save_vector(f'vote_raw_tiebreak_c{t:02d}',votes.astype(np.float64)+1e-3*raw_rank,
                    records,kind='vote_raw_tiebreak',score_cutoff=t/10)
    for g in graphs:
        with np.load(GRID/'artifacts'/g['filename']) as z:ids=z['selected_pair_ids']
        binary=np.zeros(len(src),dtype=np.uint8);binary[ids]=1
        if int(binary.sum())!=g['edges']:raise ValueError('Graph edge-count mismatch')
        save_vector(f"binary_{g['key']}",binary,records,kind='binary_graph',graph_key=g['key'])
        save_vector(f"raw_plus_binary_{g['key']}",with_extra(total,m,binary),records,
                    kind='raw_plus_binary',graph_key=g['key'])
    write_json(ROOT/'baselines.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),predictions=records,
        baseline_numerical_check=baseline_check,
        pairs_sha256=sha(out/'pairs.npz'),raw_cauchy_sum_sha256=sha(out/'raw_cauchy_sum.npy')))
    print(f'Prepared {len(graphs)} fixed graphs, {len(records)} frozen no-GCN baselines; no biological labels read.',flush=True)


def verify_protocol():
    p=json.loads((ROOT/'protocol.json').read_text())
    if p['source_sha256']!=source_hash() or p['config']!=CONFIG or p['seeds']!=SEEDS:raise ValueError('Changed fixed training protocol/source')
    if p['grid_frozen_sha256']!=sha(GRID/'frozen.json'):raise ValueError('Changed grid manifest')
    if p['wp2_frozen_sha256']!=sha(WP2/'records'/DATASET/'frozen.json'):raise ValueError('Changed raw manifest')
    b=json.loads((ROOT/'baselines.json').read_text())
    if b['protocol_sha256']!=sha(ROOT/'protocol.json'):raise ValueError('Changed baseline protocol')
    return p,b


def require_exit(stage,index='single'):
    path=ROOT/'logs'/f'{stage}_{index}.exit'
    if not path.exists() or path.read_text().strip()!='0':raise ValueError(f'Prerequisite did not complete successfully: {stage}/{index}')


def validate_fit(index,verify_files=True,protocol=None):
    p=protocol if protocol is not None else verify_protocol()[0];g=p['graphs'][index]
    path=ROOT/'fits'/f'{g["key"]}.json'
    record=json.loads(path.read_text())
    if record['protocol_sha256']!=sha(ROOT/'protocol.json') or record['graph']!=g:raise ValueError('Changed fit provenance')
    expected='not_trainable_empty_graph' if g['edges']==0 else 'trained'
    if record['status']!=expected:raise ValueError('Unexpected fit status')
    if expected=='trained':
        if record['seeds']!=SEEDS or record['config']!=CONFIG:raise ValueError('Changed model configuration')
        if len(record['predictions'])!=5:raise ValueError('Incomplete fit predictions')
        if verify_files:
            for item in record['predictions'].values():
                if sha(PACKAGE/item['path'])!=item['sha256']:raise ValueError('Changed model prediction')
    return record


def fit(index):
    require_exit('prepare')
    p,b=verify_protocol();g=p['graphs'][index]
    target=ROOT/'fits'/f"{g['key']}.json"
    if target.exists():raise ValueError('Fit already recorded; refusing rerun')
    if index!=0:
        require_exit('fit',0);validate_fit(0)
    started=time.monotonic()
    grid_manifest=json.loads((GRID/'frozen.json').read_text())
    graph_path=GRID/'artifacts'/g['filename']
    if sha(graph_path)!=grid_manifest['artifacts_sha256'][g['filename']]:raise ValueError('Changed voting graph')
    if g['edges']==0:
        write_json(target,dict(graph=g,status='not_trainable_empty_graph',protocol_sha256=sha(ROOT/'protocol.json'),
            predictions={},seconds=time.monotonic()-started))
        print(f"{g['key']}: empty graph, no GCN fitted",flush=True);return
    if sha(ROOT/'artifacts'/'pairs.npz')!=b['pairs_sha256']:raise ValueError('Changed candidate mapping')
    with np.load(ROOT/'artifacts'/'pairs.npz') as z:
        genes=z['genes'];src=z['source'];dst=z['target']
    with np.load(graph_path) as z:
        ids=z['selected_pair_ids']
        if not np.array_equal(z['genes'],genes) or not np.array_equal(z['source'],src[ids]) or not np.array_equal(z['target'],dst[ids]):raise ValueError('Graph pair mapping differs')
    if len(ids)!=g['edges']:raise ValueError('Positive count mismatch')
    # Passing the fixed IDs directly avoids any additional top-x or degree cutoff.
    prepared=dict(n=len(genes),genes=genes.tolist(),src=src,dst=dst,directed=True)
    votes=np.load(GRID/'artifacts'/f"votes_score_{g['score_cutoff']:.1f}.npy",mmap_mode='r')
    if sha(GRID/'artifacts'/f"votes_score_{g['score_cutoff']:.1f}.npy")!=grid_manifest['artifacts_sha256'][f"votes_score_{g['score_cutoff']:.1f}.npy"]:raise ValueError('Changed votes')
    predictions={};seed_values=[]
    for seed in SEEDS:
        M=fit_graph(prepared,votes,ids,CONFIG,seed)
        values=M[src,dst].copy();del M
        if not np.isfinite(values).all():raise ValueError('Non-finite GCN prediction')
        seed_values.append(values)
        save_vector(f"gcn_{g['key']}_seed{seed}",values,predictions,kind='gcn_seed',graph_key=g['key'],seed=seed)
    ensemble=np.mean(np.stack(seed_values),axis=0)
    save_vector(f"gcn_{g['key']}",ensemble,predictions,kind='gcn',graph_key=g['key'])
    total_path=ROOT/'artifacts'/'raw_cauchy_sum.npy'
    if sha(total_path)!=b['raw_cauchy_sum_sha256']:raise ValueError('Changed raw combination input')
    total=np.load(total_path,mmap_mode='r')
    save_vector(f"raw_plus_gcn_{g['key']}",with_extra(total,len(p['members']),ensemble),predictions,
                kind='raw_plus_gcn',graph_key=g['key'])
    write_json(target,dict(graph=g,status='trained',protocol_sha256=sha(ROOT/'protocol.json'),
        config=CONFIG,seeds=SEEDS,positive_pair_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        positive_count=len(ids),negative_pool_count=len(src)-len(ids),predictions=predictions,
        constant_seed_predictions=[bool(v.max()==v.min()) for v in seed_values],seconds=time.monotonic()-started))
    print(f"{g['key']}: {len(ids)} ordered positives; 3 seeds frozen in {time.monotonic()-started:.1f}s",flush=True)


def seal():
    require_exit('prepare');p,b=verify_protocol()
    if (ROOT/'FROZEN_ALL.json').exists():raise ValueError('Already sealed')
    for item in b['predictions'].values():
        if sha(PACKAGE/item['path'])!=item['sha256']:raise ValueError('Changed baseline prediction')
    fits={}
    for g in p['graphs']:
        require_exit('fit',g['index']);validate_fit(g['index'],protocol=p)
        fits[g['key']]=sha(ROOT/'fits'/f"{g['key']}.json")
    write_json(ROOT/'FROZEN_ALL.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),
        baselines_sha256=sha(ROOT/'baselines.json'),fits=fits))
    print('ALL 49 SETTINGS ACCOUNTED FOR AND ALL PREDICTIONS FROZEN. No biological labels read.',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','fit','seal']);ap.add_argument('--index',type=int)
    a=ap.parse_args();torch.set_num_threads(1)
    if a.stage=='fit':fit(a.index)
    else:globals()[a.stage]()
