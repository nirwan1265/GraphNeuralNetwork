"""External evaluation after both datasets and both combinations freeze."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from experiment import ROOT,PACKAGE,PRIOR,DATASETS,diag,sha,dump,verify


def main():
    protocol,records=verify()
    inputs={d:diag.load_inputs(d) for d in DATASETS}
    for d,data in inputs.items(): assert data[-1]==protocol['inputs'][d]==records[d]['input']
    rows=[];changes=[];comparisons=[]
    for dataset in DATASETS:
        genes,src,dst,_,_,_=inputs[dataset]
        # First gold access, after all combination/input seals have been verified.
        gold=next(p for p in (PACKAGE/'benchmarks'/dataset).iterdir() if p.stem=='gold')
        labels=pd.read_csv(gold,sep='\t',header=None,names=['source','target','label'])
        take,y=diag.labelled_view(genes,src,dst,labels)
        selections={};dataset_rows={}
        for name,item in records[dataset]['predictions'].items():
            v=np.load(PACKAGE/item['path'])[take]
            order=diag.order(v,take)
            row=dict(dataset=dataset,prediction=name,scored_pairs=len(y),positives=int(y.sum()),
                aupr=average_precision_score(y,v),auroc=roc_auc_score(y,v))
            for k in protocol['budgets']:
                mask=np.zeros(len(y),dtype=bool);mask[order[:k]]=True;selections[(name,k)]=mask
                c=diag.counts(y,mask)
                row.update({f'tp_{k}':c['tp'],f'fp_{k}':c['fp'],f'fn_{k}':int(y.sum())-c['tp'],
                    f'precision_{k}':c['precision'],f'recall_{k}':c['tp']/int(y.sum())})
            rows.append(row);dataset_rows[name]=row
        baseline=dataset_rows['raw_acat']
        for name in protocol['extras']:
            row=dataset_rows[name]
            comparison=dict(dataset=dataset,prediction=name,aupr=row['aupr'],raw_aupr=baseline['aupr'],aupr_delta=row['aupr']-baseline['aupr'])
            for k in protocol['budgets']:
                a,b=selections[(name,k)],selections[('raw_acat',k)]
                comparison[f'tp_delta_{k}']=row[f'tp_{k}']-baseline[f'tp_{k}']
                comparison[f'fp_delta_{k}']=row[f'fp_{k}']-baseline[f'fp_{k}']
                for state,chosen in [('gained',a&~b),('lost',b&~a)]:
                    changes.append(dict(dataset=dataset,prediction=name,budget=k,state=state,**diag.counts(y,chosen)))
            comparisons.append(comparison)
    result=pd.DataFrame(rows);result.to_csv(ROOT/'results.csv',index=False)
    pd.DataFrame(changes).to_csv(ROOT/'changes_vs_raw.csv',index=False)
    pd.DataFrame(comparisons).to_csv(ROOT/'comparisons.csv',index=False)
    old=pd.read_csv(PRIOR/'results.csv').set_index(['dataset','prediction'])
    for row in rows:
        if row['prediction']=='raw_acat':
            for field in ['aupr','auroc','tp_1000','fp_1000']:
                assert np.isclose(row[field],old.loc[(row['dataset'],'raw_acat'),field],rtol=0,atol=1e-14)
    dump(ROOT/'RESULTS_FROZEN.json',dict(predictions_seal_sha256=sha(ROOT/'FROZEN_ALL.json'),
        files_sha256={p.name:sha(p) for p in sorted(ROOT.glob('*.csv'))}))
    print(result[['dataset','prediction','aupr','tp_1000','fp_1000']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
