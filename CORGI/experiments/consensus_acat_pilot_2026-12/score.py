"""Biological scoring only: verify every frozen pilot output before opening gold."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from run_pilot import ROOT, PACKAGE, DATASETS, PRIMARY, verify_protocol, sha
sys.path.insert(0,str(PACKAGE))
from hpc.score_benchmarks import load_gold_standard


def main():
    verify_protocol()
    seal = json.loads((ROOT/'FROZEN_ALL.json').read_text())
    if set(seal) != set(DATASETS):
        raise ValueError('All five datasets must be frozen before scoring')
    for d in DATASETS:
        record=ROOT/'records'/d; out=ROOT/'artifacts'/d
        if sha(record/'frozen.json') != seal[d]:
            raise ValueError('Changed freeze manifest')
        frozen=json.loads((record/'frozen.json').read_text())
        if frozen['protocol_sha256'] != sha(ROOT/'protocol.json'):
            raise ValueError('Changed protocol')
        if frozen['weights_sha256'] != sha(record/'weights.json'):
            raise ValueError('Changed weights')
        for filename,digest in frozen['files'].items():
            if sha(out/filename) != digest:
                raise ValueError(f'Changed prediction {d}/{filename}')
    rows=[]
    for d in DATASETS:
        out=ROOT/'artifacts'/d
        with np.load(out/'pairs.npz') as z:
            genes=z['genes'].astype(str).tolist();src=z['source'];dst=z['target']
        gold=next(p for p in (PACKAGE/'benchmarks'/d).iterdir() if p.stem=='gold')
        G=load_gold_standard(gold,genes)
        y=(np.maximum(G,G.T)[src,dst]>0).astype(int)
        for f in sorted(out.glob('*.npy')):
            v=np.load(f)
            row=dict(dataset=d,variant=f.stem,primary=f.stem in PRIMARY,
                     aupr=average_precision_score(y,v),auroc=roc_auc_score(y,v),
                     positives=int(y.sum()),scored_pairs=len(y))
            order=np.lexsort((np.arange(len(v)),-v))
            for k in (100,500,1000,2000):
                budget=min(k,len(y));tp=int(y[order[:budget]].sum())
                row.update({f'tp_{k}':tp,f'fp_{k}':budget-tp,f'fn_{k}':int(y.sum())-tp})
            rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results.csv',index=False)
    primary=df[df.primary]
    table=primary.pivot(index='dataset',columns='variant',values='aupr').reindex(columns=PRIMARY)
    table.to_csv(ROOT/'aupr.csv')
    summary=primary.groupby('variant').agg(mean_aupr=('aupr','mean'),mean_auroc=('auroc','mean'))
    for name in PRIMARY:
        delta=table[name]-table.raw_acat
        summary.loc[name,'mean_delta_vs_raw']=delta.mean()
        summary.loc[name,'wins_vs_raw']=int((delta>1e-12).sum())
    summary=summary.reindex(PRIMARY);summary.to_csv(ROOT/'summary.csv')
    print(table.round(6).to_string(),flush=True)
    print(summary.round(6).to_string(),flush=True)
    print('Consensus vs untrained-consensus control mean delta:',
          (table.raw_plus_consensus_gcn-table.raw_plus_acat_consensus).mean(),flush=True)


if __name__=='__main__':main()
