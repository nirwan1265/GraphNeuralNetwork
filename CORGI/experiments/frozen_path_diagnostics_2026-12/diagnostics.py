"""Read-only structural features and external diagnostics of frozen predictions."""
import argparse
from collections import deque
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
sys.path.insert(0,str(PACKAGE))
DATASETS=['dream5_net3_ecoli','dream5_net1_insilico']
BUDGETS=[100,500,1000,2000]
CUTS=np.array([.5,.8,.9,.95,.98,.99,.995,.999])
BIN_NAMES=['0-50','50-80','80-90','90-95','95-98','98-99','99-99.5','99.5-99.9','99.9-100']


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def dump(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,indent=2)+'\n')


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def load_inputs(dataset):
    if dataset=='dream5_net1_insilico':
        base=ROOT.parent/'voting_gcn_transfer_2026-12'
        m=module(base/'experiment.py','transfer_frozen')
        p,record=m.verify_frozen()
        predictions={key:record['predictions'][key] for key in ['raw_acat','gcn','raw_plus_gcn','vote_count']}
        graph=base/'artifacts'/'graph.npz'
        pairs=base/'artifacts'/'pairs.npz'
        provenance={'seal':sha(base/'FROZEN_ALL.json'),'protocol':sha(base/'protocol.json')}
    else:
        base=ROOT.parent/'ecoli_voting_gcn_2026-12'
        m=module(base/'experiment.py','ecoli_frozen')
        p,b=m.verify_protocol();seal=json.loads((base/'FROZEN_ALL.json').read_text())
        assert sha(base/'protocol.json')==seal['protocol_sha256']
        assert sha(base/'baselines.json')==seal['baselines_sha256']
        f=m.validate_fit(15,protocol=p)
        assert f['graph']['key']=='c04_a30'
        assert sha(base/'fits'/'c04_a30.json')==seal['fits']['c04_a30']
        predictions={'raw_acat':b['predictions']['raw_acat'],
            'gcn':f['predictions']['gcn_c04_a30'],
            'raw_plus_gcn':f['predictions']['raw_plus_gcn_c04_a30'],
            'vote_count':b['predictions']['vote_count_c04']}
        grid=ROOT.parent/'ecoli_voting_grid_2026-12'
        frozen=json.loads((grid/'frozen.json').read_text())
        assert sha(grid/'frozen.json')==p['grid_frozen_sha256']
        graph=grid/'artifacts'/'graph_score_0.4_agreement_30.npz'
        assert sha(graph)==frozen['artifacts_sha256'][graph.name]
        pairs=base/'artifacts'/'pairs.npz';assert sha(pairs)==b['pairs_sha256']
        provenance={'seal':sha(base/'FROZEN_ALL.json'),'protocol':sha(base/'protocol.json'),
            'fit':sha(base/'fits'/'c04_a30.json')}
    assert len(p['members'])==28
    scores={}
    for key,item in predictions.items():
        path=PACKAGE/item['path'];assert sha(path)==item['sha256']
        scores[key]=np.load(path)
    with np.load(pairs) as z:genes=z['genes'].astype(str);src=z['source'];dst=z['target']
    with np.load(graph) as z:
        ids=z['selected_pair_ids']
        assert np.array_equal(z['source'],src[ids]) and np.array_equal(z['target'],dst[ids])
    assert np.array_equal(ids,np.flatnonzero(scores['vote_count']>=9))
    assert (src!=dst).all() and (np.diff(src*len(genes)+dst)>0).all()
    provenance.update(graph=sha(graph),pairs=sha(pairs),predictions={k:v['sha256'] for k,v in predictions.items()})
    return genes,src,dst,ids,scores,provenance


def bfs(adjacency,start,excluded=None):
    distance=np.full(len(adjacency),-1,dtype=np.int16)
    distance[start]=0;q=deque([int(start)])
    while q:
        u=q.popleft()
        for v in adjacency[u]:
            if excluded==(u,v) or distance[v]>=0:continue
            distance[v]=distance[u]+1;q.append(v)
    return distance


def path_features(n,src,dst,ids):
    adjacency=[[] for _ in range(n)]
    for u,v in zip(src[ids],dst[ids]):adjacency[int(u)].append(int(v))
    distances=np.full(len(src),-1,dtype=np.int16)
    for u in np.unique(src):
        take=np.flatnonzero(src==u);distances[take]=bfs(adjacency,int(u))[dst[take]]
    # Leave-one-edge-out paths for existing input edges; prediction scores stay frozen.
    for i in ids:
        u,v=int(src[i]),int(dst[i]);distances[i]=bfs(adjacency,u,(u,v))[v]
    assert not (distances==1).any() and not (distances==0).any()
    A=sparse.csr_matrix((np.ones(len(ids),dtype=np.int32),(src[ids],dst[ids])),shape=(n,n))
    _,components=connected_components(A,directed=True,connection='weak')
    same=components[src]==components[dst]
    common_parent=np.asarray((A.T@A)[src,dst]).ravel()>0
    inside=np.zeros(len(src),dtype=bool);inside[ids]=True
    return distances,inside,same,common_parent


def within_support_groups(scores,votes,bins):
    # Full candidate universe; no biological-label mask used to set quartiles.
    strata=votes.astype(np.int32)*len(BIN_NAMES)+bins
    groups=np.zeros(len(scores),dtype=np.int8)
    for s in np.unique(strata):
        take=np.flatnonzero(strata==s)
        percentile=(rankdata(scores[take],method='average')-.5)/len(take)
        groups[take[percentile<=.25]]=-1
        groups[take[percentile>=.75]]=1
        if np.ptp(scores[take])==0:groups[take]=0
    return groups


def prepare():
    if (ROOT/'protocol.json').exists():raise ValueError('Existing diagnostics; refuse overwrite')
    protocol=dict(datasets=DATASETS,graph='Frozen 0.4/30%, nine of 28 votes',budgets=BUDGETS,
        raw_percentile_bin_boundaries=CUTS.tolist(),support='Exact vote count AND raw-ACAT percentile bin over all eligible pairs',
        paths='Shortest directed input-graph path; remove candidate edge for input positives. Paths 2, 3, 4+, absent. No biological edges used for topology.',
        comparison='Top/bottom GCN-score quartiles within support strata, defined using ALL candidate pairs before label access; report input and non-input separately',
        standardization='Within each eligible stratum compare high/low precision; weight both by min(labelled high count,labelled low count). Report coverage; no inferential p-values.',
        limitations='Approximate support matching, not causal isolation. E. coli setting selected post-hoc; both networks previously evaluated. No layer selection/retraining.',
        source_sha256={x.name:sha(x) for x in sorted(ROOT.glob('*.py'))})
    dump(ROOT/'protocol.json',protocol);out=ROOT/'artifacts';out.mkdir(exist_ok=True)
    metadata={}
    for dataset in DATASETS:
        genes,src,dst,ids,scores,provenance=load_inputs(dataset)
        distance,inside,weak,parent=path_features(len(genes),src,dst,ids)
        raw_pct=rankdata(scores['raw_acat'])/len(src)
        bins=np.searchsorted(CUTS,raw_pct,side='right').astype(np.int8)
        groups={key:within_support_groups(scores[key],scores['vote_count'],bins) for key in ['gcn','raw_plus_gcn']}
        path=out/f'{dataset}.npz'
        np.savez_compressed(path,distance=distance,inside=inside,same_weak_component=weak,
            common_parent=parent,raw_percentile=raw_pct,raw_bin=bins,
            gcn_group=groups['gcn'],raw_plus_gcn_group=groups['raw_plus_gcn'])
        metadata[dataset]=dict(input=provenance,features_sha256=sha(path),genes=len(genes),
            candidate_pairs=len(src),input_edges=len(ids),
            directed_paths_2=int((distance==2).sum()),directed_paths_3=int((distance==3).sum()),
            directed_paths_4plus=int((distance>=4).sum()),no_directed_path=int((distance<0).sum()))
        print(dataset,metadata[dataset],flush=True)
    dump(ROOT/'FEATURES_FROZEN.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),datasets=metadata))
    print('ALL PATH AND RAW-SUPPORT FEATURES FROZEN BEFORE LABEL ACCESS.',flush=True)


def labelled_view(genes,src,dst,labels):
    gp={g:i for i,g in enumerate(genes)};n=len(genes);codes=src*n+dst
    t=labels[labels.source.isin(gp)&labels.target.isin(gp)&labels.label.isin([0,1])]
    c=t.source.map(gp).to_numpy()*n+t.target.map(gp).to_numpy()
    keep=np.isin(c,codes);c=c[keep];y=t.label.to_numpy(dtype=int)[keep]
    if len(np.unique(c))!=len(c):raise ValueError('Duplicate labelled pairs')
    take=np.searchsorted(codes,c);assert np.array_equal(codes[take],c)
    return take,y


def order(v,ids):return np.lexsort((ids,-np.asarray(v,dtype=np.float64)))


def counts(y,mask):
    n=int(mask.sum());tp=int(y[mask].sum())
    return dict(n=n,tp=tp,fp=n-tp,precision=tp/n if n else np.nan)


def score():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    frozen=json.loads((ROOT/'FEATURES_FROZEN.json').read_text())
    assert sha(ROOT/'protocol.json')==frozen['protocol_sha256']
    for name,digest in protocol['source_sha256'].items():assert sha(ROOT/name)==digest
    # Verify BOTH datasets fully before the first gold access.
    inputs={}
    for dataset in DATASETS:
        inputs[dataset]=load_inputs(dataset)
        assert inputs[dataset][-1]==frozen['datasets'][dataset]['input']
        assert sha(ROOT/'artifacts'/f'{dataset}.npz')==frozen['datasets'][dataset]['features_sha256']
    path_rows=[];changes=[];support_rows=[];matched=[];matched_paths=[];overall=[]
    for dataset in DATASETS:
        genes,src,dst,ids,scores,_=inputs[dataset]
        features=dict(np.load(ROOT/'artifacts'/f'{dataset}.npz'))
        gold=next(p for p in (PACKAGE/'benchmarks'/dataset).iterdir() if p.stem=='gold')
        labels=pd.read_csv(gold,sep='\t',header=None,names=['source','target','label'])
        take,y=labelled_view(genes,src,dst,labels)
        f={k:v[take] for k,v in features.items()};v={k:s[take] for k,s in scores.items()}
        paths=np.where(f['distance']<0,'no_path',np.where(f['distance']==2,'2_hops',np.where(f['distance']==3,'3_hops','4plus')))
        raw_order=order(v['raw_acat'],take)
        for model in ['raw_acat','gcn','raw_plus_gcn']:
            ranked=order(v[model],take)
            overall.append(dict(dataset=dataset,model=model,aupr=average_precision_score(y,v[model]),scored_pairs=len(y),positives=int(y.sum())))
            selections={'all_labelled':np.ones(len(y),bool)}
            for k in BUDGETS:
                mask=np.zeros(len(y),bool);mask[ranked[:k]]=True;selections[f'top_{k}']=mask
                if model!='raw_acat':
                    base=np.zeros(len(y),bool);base[raw_order[:k]]=True
                    for state,chosen in [('promoted',mask&~base),('removed',base&~mask)]:
                        for inside in [False,True]:
                            for path in ['2_hops','3_hops','4plus','no_path']:
                                sel=chosen&(f['inside']==inside)&(paths==path)
                                changes.append(dict(dataset=dataset,model=model,budget=k,state=state,input_edge=inside,path=path,**counts(y,sel)))
                        for vote in np.unique(v['vote_count']):
                            for b in range(len(BIN_NAMES)):
                                sel=chosen&(v['vote_count']==vote)&(f['raw_bin']==b)
                                if sel.any():support_rows.append(dict(dataset=dataset,model=model,budget=k,state=state,votes=int(vote),raw_percentile_bin=BIN_NAMES[b],**counts(y,sel)))
            for name,chosen in selections.items():
                for inside in [False,True]:
                    for path in ['2_hops','3_hops','4plus','no_path']:
                        sel=chosen&(f['inside']==inside)&(paths==path)
                        path_rows.append(dict(dataset=dataset,model=model,selection=name,input_edge=inside,path=path,
                            same_weak_component=int((sel&f['same_weak_component']).sum()),
                            common_input_parent=int((sel&f['common_parent']).sum()),**counts(y,sel)))
        for model in ['gcn','raw_plus_gcn']:
            groups=f[model+'_group']
            for vote in np.unique(v['vote_count']):
                for b in range(len(BIN_NAMES)):
                    stratum=(v['vote_count']==vote)&(f['raw_bin']==b)
                    if not stratum.any():continue
                    row=dict(dataset=dataset,model=model,votes=int(vote),input_edge=bool(vote>=9),raw_percentile_bin=BIN_NAMES[b])
                    for name,g in [('high',1),('low',-1)]:
                        sel=stratum&(groups==g);c=counts(y,sel)
                        row.update({name+'_'+k:val for k,val in c.items()})
                        row[name+'_mean_raw_percentile']=float(f['raw_percentile'][sel].mean()) if sel.any() else np.nan
                    matched.append(row)
                    for path in ['2_hops','3_hops','4plus','no_path']:
                        pr={k:row[k] for k in ['dataset','model','votes','input_edge','raw_percentile_bin']};pr['path']=path
                        for name,g in [('high',1),('low',-1)]:
                            c=counts(y,stratum&(groups==g)&(paths==path));pr.update({name+'_'+k:val for k,val in c.items()})
                        matched_paths.append(pr)
    tables={'path_counts':path_rows,'promotions_by_path':changes,'promotions_by_support':support_rows,
        'matched_support':matched,'matched_support_and_path':matched_paths,'overall':overall}
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(ROOT/f'{name}.csv',index=False)
    summaries=[]
    for name,rows in [('support',matched),('support_and_path',matched_paths)]:
        frame=pd.DataFrame(rows)
        keys=['dataset','model','input_edge']+(['path'] if name=='support_and_path' else [])
        for region in ['all_raw_support','raw_top_1percent']:
            region_frame=frame if region=='all_raw_support' else frame[frame.raw_percentile_bin.isin(BIN_NAMES[-3:])]
            for key,group in region_frame.groupby(keys):
                valid=group[(group.high_n>0)&(group.low_n>0)]
                w=np.minimum(valid.high_n,valid.low_n).to_numpy()
                row=dict(zip(keys,key));row.update(raw_region=region,matching=name,available_strata=len(group),matched_strata=len(valid),
                    high_labelled_covered=int(valid.high_n.sum()),low_labelled_covered=int(valid.low_n.sum()),
                    high_labelled_total=int(group.high_n.sum()),low_labelled_total=int(group.low_n.sum()),weight=float(w.sum()))
                for label in ['high','low']:
                    row[label+'_precision_standardized']=float(np.average(valid[label+'_precision'],weights=w)) if w.sum() else np.nan
                row['difference']=row['high_precision_standardized']-row['low_precision_standardized'];summaries.append(row)
    pd.DataFrame(summaries).to_csv(ROOT/'matched_summary.csv',index=False)
    dump(ROOT/'RESULTS_FROZEN.json',dict(features_seal_sha256=sha(ROOT/'FEATURES_FROZEN.json'),
        tables_sha256={p.name:sha(p) for p in sorted(ROOT.glob('*.csv'))}))
    print(pd.DataFrame(summaries).query("matching=='support'").to_string(index=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','score']);a=ap.parse_args()
    globals()[a.stage]()
