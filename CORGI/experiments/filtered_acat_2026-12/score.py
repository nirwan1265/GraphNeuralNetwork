"""Separate biological scoring; verifies every frozen prediction before any gold read."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from common import ROOT, PACKAGE, WP2, DATASETS, verify_all, sha, write_json
sys.path.insert(0, str(PACKAGE))
from hpc.score_benchmarks import load_gold_standard

OLD = 'Original raw ACAT'
NEW = 'Filtered raw ACAT'
GCN = 'GCN + ACAT (historical)'


def ranks(scores):
    return {m:1+sum(v>s for v in scores.values())+(sum(v==s for v in scores.values())-1)/2
            for m,s in scores.items()}


def rank_sum(matrices, prefix):
    common = set.intersection(*(set(v) for v in matrices.values()))
    by_dataset = {d:ranks({m:v[m] for m in common}) for d,v in matrices.items()}
    rows = [dict(method=m, datasets=len(matrices), rank_sum=sum(r[m] for r in by_dataset.values())) for m in common]
    rows.sort(key=lambda r:(r['rank_sum'],r['method']))
    rows = [dict(position=1+sum(s['rank_sum']<r['rank_sum'] for s in rows),**r) for r in rows]
    pd.DataFrame(rows).to_csv(ROOT/f'{prefix}_rank_sums.csv',index=False)
    pd.DataFrame([dict(dataset=d,method=m,aupr=matrices[d][m],rank=r[m])
                  for d,r in by_dataset.items() for m in sorted(common)]).to_csv(ROOT/f'{prefix}_ranks.csv',index=False)
    return rows


def labels(dataset, directed, genes, source, target):
    n=len(genes); gp={g:i for i,g in enumerate(genes)}
    gold=next(p for p in (PACKAGE/'benchmarks'/dataset).iterdir() if p.stem=='gold')
    if not directed:
        G=load_gold_standard(gold,genes)
        return (np.maximum(G,G.T)[source,target]>0).astype(int),np.arange(len(source))
    table=pd.read_csv(gold,sep='\t',header=None,names=['source','target','label'])
    table=table[table.source.isin(gp)&table.target.isin(gp)&table.label.isin([0,1])].copy()
    si=table.source.map(gp).to_numpy();ti=table.target.map(gp).to_numpy()
    codes=source*n+target; labelled=si*n+ti
    keep=np.isin(labelled,codes)&(si!=ti)
    labelled=labelled[keep]; y=table.label.to_numpy(dtype=int)[keep]
    assert len(np.unique(labelled))==len(labelled), 'Duplicate labelled pairs'
    take=np.searchsorted(codes,labelled)
    assert np.array_equal(codes[take],labelled), 'Candidate mismatch'
    return y,take


def main():
    if (ROOT/'results.csv').exists(): raise RuntimeError('Scores already exist; no repeat evaluation')
    protocol=verify_all()   # Mandatory global verification before opening any gold standard.
    rows=[]; changes=[]
    for d in DATASETS:
        entry=protocol['inputs'][d]; out=ROOT/'artifacts'/d
        original=WP2/'artifacts'/d/'predictions'
        with np.load(out/'pairs.npz') as z:
            genes=z['genes'].astype(str).tolist();src=z['source'];dst=z['target']
        y,take=labels(d,entry['directed'],genes,src,dst)
        paths=[(a,original/f'raw__{a}.npy','individual',a in entry['kept']) for a in entry['original_members']]
        paths += [(OLD,out/'original_raw_acat.npy','ensemble',False),
                  (NEW,out/'filtered_raw_acat.npy','ensemble',True),
                  (GCN,out/'historical_gcn_acat.npy','historical_reference',False)]
        selected={}
        for name,path,kind,eligible in paths:
            v=np.load(path,mmap_mode='r')[take]
            order=np.lexsort((take,-v))
            row=dict(dataset=d,method=name,kind=kind,eligible=eligible,
                     aupr=average_precision_score(y,v),auroc=roc_auc_score(y,v),
                     positives=int(y.sum()),scored_pairs=len(y))
            for budget in (100,500,1000,2000):
                k=min(budget,len(y));tp=int(y[order[:k]].sum())
                row.update({f'budget_{budget}':k,f'tp_{budget}':tp,f'fp_{budget}':k-tp,f'fn_{budget}':int(y.sum())-tp})
            rows.append(row)
            if name in (OLD,NEW): selected[name]=order
        for budget in (100,500,1000,2000):
            gained=np.setdiff1d(selected[NEW][:budget],selected[OLD][:budget])
            lost=np.setdiff1d(selected[OLD][:budget],selected[NEW][:budget])
            changes.append(dict(dataset=d,budget=min(budget,len(y)),true_gained=int(y[gained].sum()),
                true_lost=int(y[lost].sum()),false_added=int((1-y[gained]).sum()),false_removed=int((1-y[lost]).sum())))
    df=pd.DataFrame(rows)
    # Scores of every unchanged vector must reproduce the published results.
    old_results=pd.read_csv(WP2/'results.csv')
    for r in rows:
        if r['method']==NEW: continue
        mode,algorithm=('raw',r['method']) if r['kind']=='individual' else ('acat','raw' if r['method']==OLD else 'raw_plus_current')
        reference=old_results[(old_results.dataset==r['dataset'])&(old_results['mode']==mode)&(old_results.algorithm==algorithm)]
        assert len(reference)==1,(r['dataset'],r['method'])
        for metric in ('aupr','auroc'):
            assert abs(float(reference.iloc[0][metric])-r[metric])<1e-12,(r['dataset'],r['method'],metric)
    df.to_csv(ROOT/'results.csv',index=False)
    pd.DataFrame(changes).to_csv(ROOT/'edge_changes.csv',index=False)
    comparisons=[];primary={};original_individual={};fixed_ref={}
    for d in DATASETS:
        part=df[df.dataset==d]; scores=dict(zip(part.method,part.aupr));entry=protocol['inputs'][d]
        individuals={a:scores[a] for a in entry['original_members']}
        eligible={a:scores[a] for a in entry['kept']}
        best=max(eligible,key=eligible.get)
        comparisons.append(dict(dataset=d,old_members=len(individuals),filtered_members=len(eligible),
            old_aupr=scores[OLD],filtered_aupr=scores[NEW],delta=scores[NEW]-scores[OLD],
            best_individual=best,best_individual_aupr=eligible[best],
            original_rank=ranks({**individuals,OLD:scores[OLD]})[OLD],
            filtered_rank=ranks({**individuals,NEW:scores[NEW]})[NEW],
            reference_rank_denominator=len(individuals)+1,
            filtered_eligible_rank=ranks({**eligible,NEW:scores[NEW]})[NEW],
            eligible_rank_denominator=len(eligible)+1))
        primary[d]={**eligible,OLD:scores[OLD],NEW:scores[NEW],GCN:scores[GCN]}
        original_individual[d]=individuals
    primary_rows=rank_sum(primary,'primary')
    eligible_common=set.intersection(*(set(protocol['inputs'][d]['kept']) for d in DATASETS))
    original_common=set.intersection(*(set(v) for v in original_individual.values()))
    assert len(eligible_common)==25 and len(original_common)==26
    fixed_rows=[];fixed_details=[]
    for method in (OLD,NEW):
        total=0
        for d in DATASETS:
            scores=dict(zip(df[df.dataset==d].method,df[df.dataset==d].aupr))
            reference={a:scores[a] for a in original_common}
            reference[GCN]=scores[GCN]; reference[method]=scores[method]
            rank=ranks(reference)[method];total+=rank
            fixed_details.append(dict(dataset=d,method=method,rank=rank,competitors=len(reference)))
        fixed_rows.append(dict(method=method,datasets=13,rank_sum=total,competitors=len(original_common)+2))
    prior=pd.read_csv(ROOT.parent/'benchmark_summary_2026-12/gcn_acat_rank_sum_13.csv')
    assert fixed_rows[0]['rank_sum']==float(prior.loc[prior.method=='Raw ACAT','rank_sum'].iloc[0]), 'Original rank sum must reproduce'
    pd.DataFrame(comparisons).to_csv(ROOT/'comparison.csv',index=False)
    pd.DataFrame(fixed_rows).to_csv(ROOT/'fixed_reference_rank_sums.csv',index=False)
    pd.DataFrame(fixed_details).to_csv(ROOT/'fixed_reference_ranks.csv',index=False)
    rank_sum(original_individual,'original_individuals')
    write_json(ROOT/'evaluation.json',dict(
        protocol_sha256=sha(ROOT/'protocol.json'),freeze_seal_sha256=sha(ROOT/'FROZEN_ALL.json'),
        original_scores_sha256=sha(WP2/'results.csv'),original_rank_table_sha256=sha(ROOT.parent/'benchmark_summary_2026-12/gcn_acat_rank_sum_13.csv'),
        all_original_metrics_reproduced=True,eligible_common_individuals=sorted(eligible_common),
        improved=sum(r['delta']>0 for r in comparisons),decreased=sum(r['delta']<0 for r in comparisons),
        unchanged=sum(r['delta']==0 for r in comparisons),
        result_hashes={p.name:sha(p) for p in ROOT.glob('*.csv')}))
    print(pd.DataFrame(comparisons)[['dataset','old_aupr','filtered_aupr','delta','original_rank','filtered_rank']].to_string(index=False),flush=True)
    print('PRIMARY RANK SUMS',json.dumps(primary_rows[:6]),flush=True)
    print('FIXED ORIGINAL REFERENCE',json.dumps(fixed_rows),flush=True)


if __name__=='__main__':main()
