"""Biological scoring ONLY, after every planned WP2 prediction has been frozen."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hpc.score_benchmarks import load_gold_standard
from experiment import ROOT, PACKAGE, DATASETS, locations, sha


def score_all():
    seal=json.loads((ROOT/'FROZEN_ALL.json').read_text())
    if set(seal)!=set(DATASETS): raise ValueError('Incomplete planned dataset seal')
    # Verify every dataset before opening the first gold standard.
    for d in DATASETS:
        work,record=locations(d)
        if sha(record/'frozen.json')!=seal[d]: raise ValueError('Changed freeze manifest')
        freeze=json.loads((record/'frozen.json').read_text())
        if sha(record/'selection.json')!=freeze['selection_sha256']:
            raise ValueError('Changed configuration after freezing')
        for name,h in freeze['files'].items():
            if sha(work/'predictions'/name)!=h: raise ValueError(f'Changed prediction {d}/{name}')
    rows=[]
    for d in DATASETS:
        work,record=locations(d); out=work/'predictions'
        freeze=json.loads((record/'frozen.json').read_text())
        with np.load(out/'pairs.npz') as z:
            genes=z['genes'].astype(str).tolist(); src=z['source']; dst=z['target']
        n=len(genes); gp={g:i for i,g in enumerate(genes)}
        gold=next(p for p in (PACKAGE/'benchmarks'/d).iterdir() if p.stem=='gold')
        if freeze['directed']:
            table=pd.read_csv(gold,sep='\t',header=None,names=['source','target','label'])
            table=table[table.source.isin(gp)&table.target.isin(gp)&table.label.isin([0,1])].copy()
            si=table.source.map(gp).to_numpy(); ti=table.target.map(gp).to_numpy()
            codes=src*n+dst; labelled=si*n+ti
            keep=np.isin(labelled,codes)&(si!=ti)
            labelled=labelled[keep]; y=table.label.to_numpy(dtype=int)[keep]
            if len(np.unique(labelled))!=len(labelled): raise ValueError('Duplicate gold pairs')
            take=np.searchsorted(codes,labelled)
            if not np.array_equal(codes[take],labelled): raise ValueError('Candidate mismatch')
        else:
            G=load_gold_standard(gold,genes)
            y=(np.maximum(G,G.T)[src,dst]>0).astype(int); take=np.arange(len(src))
        for path in sorted(out.glob('*.npy')):
            scores=np.load(path,mmap_mode='r')[take]
            mode,algorithm=path.stem.split('__',1)
            row=dict(dataset=d,mode=mode,algorithm=algorithm,members=len(freeze['members']),
                aupr=average_precision_score(y,scores),auroc=roc_auc_score(y,scores),
                positives=int(y.sum()),scored_pairs=len(y),status='previously examined development benchmark')
            # Deterministic candidate-order tie break; rankings use no labels.
            order=np.lexsort((take,-scores))
            for budget in (100,500,1000,2000):
                k=min(budget,len(y)); tp=int(y[order[:k]].sum())
                row.update({f'budget_{budget}':k,f'tp_{budget}':tp,f'fp_{budget}':k-tp,
                            f'fn_{budget}':int(y.sum())-tp})
            rows.append(row)
    df=pd.DataFrame(rows); df.to_csv(ROOT/'results.csv',index=False)
    combined=df[df['mode']=='acat'].copy()
    combined.pivot(index='dataset',columns='algorithm',values='aupr').to_csv(ROOT/'acat_aupr.csv')
    combined['family']=combined.dataset.str.replace(r'_\d+$','',regex=True)
    summary=combined.groupby(['family','algorithm']).agg(aupr=('aupr','mean'),auroc=('auroc','mean'),
                                                       networks=('dataset','nunique')).reset_index()
    summary.to_csv(ROOT/'family_means.csv',index=False)
    print(combined.pivot(index='dataset',columns='algorithm',values='aupr').round(4).to_string())


if __name__=='__main__': score_all()
