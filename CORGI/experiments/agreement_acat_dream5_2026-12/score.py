"""External biological scoring, only after all three DREAM5 predictions freeze."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from run_comparison import ROOT,PACKAGE,DATASETS,VARIANTS,verify_protocol,sha


def main():
    verify_protocol()
    seal=json.loads((ROOT/'FROZEN_ALL.json').read_text())
    if set(seal)!=set(DATASETS):raise ValueError('Incomplete planned experiment')
    for d in DATASETS:
        record=ROOT/'records'/d;out=ROOT/'artifacts'/d
        if sha(record/'frozen.json')!=seal[d]:raise ValueError('Changed freeze manifest')
        frozen=json.loads((record/'frozen.json').read_text())
        if not frozen['directed']:raise ValueError('DREAM5 must remain directed')
        if frozen['protocol_sha256']!=sha(ROOT/'protocol.json'):raise ValueError('Changed protocol')
        if frozen['weights_sha256']!=sha(record/'weights.json'):raise ValueError('Changed weights')
        for name,digest in frozen['files'].items():
            if sha(out/name)!=digest:raise ValueError('Changed frozen predictions')
    rows=[];changes=[]
    for d in DATASETS:
        out=ROOT/'artifacts'/d
        frozen=json.loads((ROOT/'records'/d/'frozen.json').read_text())
        with np.load(out/'pairs.npz') as z:
            genes=z['genes'].astype(str).tolist();src=z['source'];dst=z['target']
        n=len(genes);gp={g:i for i,g in enumerate(genes)}
        codes=src*n+dst
        if (np.diff(codes)<=0).any():raise ValueError('Candidates must be sorted and unique')
        gold=next(p for p in (PACKAGE/'benchmarks'/d).iterdir() if p.stem=='gold')
        labels=pd.read_csv(gold,sep='\t',header=None,names=['source','target','label'])
        labels=labels[labels.source.isin(gp)&labels.target.isin(gp)&labels.label.isin([0,1])].copy()
        si=labels.source.map(gp).to_numpy();ti=labels.target.map(gp).to_numpy()
        labelled=si*n+ti;keep=np.isin(labelled,codes)&(si!=ti)
        labelled=labelled[keep];y=labels.label.to_numpy(dtype=int)[keep]
        if len(np.unique(labelled))!=len(labelled):raise ValueError('Duplicate labelled pairs')
        take=np.searchsorted(codes,labelled)
        if not np.array_equal(codes[take],labelled):raise ValueError('Candidate mismatch')
        ranked={}
        for name in VARIANTS:
            v=np.load(out/f'{name}.npy',mmap_mode='r')[take]
            order=np.lexsort((take,-v));ranked[name]=order
            row=dict(dataset=d,variant=name,members=len(frozen['members']),
                aupr=average_precision_score(y,v),auroc=roc_auc_score(y,v),
                scored_pairs=len(y),positives=int(y.sum()))
            for budget in (100,500,1000,2000):
                k=min(budget,len(y));tp=int(y[order[:k]].sum())
                row.update({f'budget_{budget}':k,f'tp_{budget}':tp,f'fp_{budget}':k-tp,f'fn_{budget}':int(y.sum())-tp})
            rows.append(row)
        for budget in (100,500,1000,2000):
            baseline=ranked['raw_acat'][:budget];weighted=ranked['agreement_acat'][:budget]
            gained=np.setdiff1d(weighted,baseline);lost=np.setdiff1d(baseline,weighted)
            changes.append(dict(dataset=d,budget=min(budget,len(y)),
                true_gained=int(y[gained].sum()),true_lost=int(y[lost].sum()),
                false_added=int((1-y[gained]).sum()),false_removed=int((1-y[lost]).sum())))
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results.csv',index=False)
    pd.DataFrame(changes).to_csv(ROOT/'edge_changes.csv',index=False)
    table=df.pivot(index='dataset',columns='variant',values='aupr')
    table['delta']=table.agreement_acat-table.raw_acat
    table.to_csv(ROOT/'aupr.csv');print(table.round(6).to_string(),flush=True)


if __name__=='__main__':main()
