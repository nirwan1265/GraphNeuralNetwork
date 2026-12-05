"""Gold is accessed only here, after the complete both-dataset prediction freeze."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from experiment import ROOT,PACKAGE,PRIOR,DATASETS,diag,sha,dump,verify


def main():
    p,records=verify();inputs={d:diag.load_inputs(d) for d in DATASETS}
    for d,data in inputs.items():assert data[-1]==p['inputs'][d]==records[d]['input']
    results=[];changes=[];parts=[];comparisons=[]
    for dataset in DATASETS:
        genes,src,dst,ids,_,_=inputs[dataset]
        # First gold access, after verifying all modes/seeds/inputs on BOTH datasets.
        gold=next(f for f in (PACKAGE/'benchmarks'/dataset).iterdir() if f.stem=='gold')
        labels=pd.read_csv(gold,sep='\t',header=None,names=['source','target','label'])
        take,y=diag.labelled_view(genes,src,dst,labels)
        inside=np.zeros(len(src),bool);inside[ids]=True;inside=inside[take]
        selected={};metrics={}
        for name,item in records[dataset]['predictions'].items():
            v=np.load(PACKAGE/item['path'])[take];order=diag.order(v,take)
            row=dict(dataset=dataset,prediction=name,scored_pairs=len(y),positives=int(y.sum()),aupr=average_precision_score(y,v),auroc=roc_auc_score(y,v))
            for k in diag.BUDGETS:
                mask=np.zeros(len(y),bool);mask[order[:k]]=True;selected[(name,k)]=mask;c=diag.counts(y,mask)
                row.update({f'tp_{k}':c['tp'],f'fp_{k}':c['fp'],f'fn_{k}':int(y.sum())-c['tp'],f'precision_{k}':c['precision'],f'recall_{k}':c['tp']/int(y.sum())})
                for flag in [True,False]:
                    parts.append(dict(dataset=dataset,prediction=name,budget=k,input_edge=flag,**diag.counts(y,mask&(inside==flag))))
            results.append(row);metrics[name]=row
        for family in ['gcn','combined']:
            for mode,reference in [('confidence','native'),('uniform','native'),('confidence','uniform')]:
                name=f'{family}_{mode}';baseline=f'{family}_{reference}'
                a,b=metrics[name],metrics[baseline]
                row=dict(dataset=dataset,family=family,mode=mode,reference=reference,aupr=a['aupr'],reference_aupr=b['aupr'],aupr_delta=a['aupr']-b['aupr'])
                for k in diag.BUDGETS:
                    row[f'tp_delta_{k}']=a[f'tp_{k}']-b[f'tp_{k}'];row[f'fp_delta_{k}']=a[f'fp_{k}']-b[f'fp_{k}']
                    new,old=selected[(name,k)],selected[(baseline,k)]
                    for state,mask in [('gained',new&~old),('lost',old&~new)]:
                        for flag in [True,False]:
                            changes.append(dict(dataset=dataset,family=family,mode=mode,reference=reference,budget=k,state=state,input_edge=flag,**diag.counts(y,mask&(inside==flag))))
                comparisons.append(row)
    for name,rows in dict(results=results,comparisons=comparisons,input_vs_noninput=parts,changes=changes).items():
        pd.DataFrame(rows).to_csv(ROOT/f'{name}.csv',index=False)
    # Old baselines and their per-seed outputs should score exactly as before.
    old=pd.read_csv(PRIOR/'results.csv').set_index(['dataset','prediction'])
    for row in results:
        name=row['prediction'].replace('gcn_native','gcn3').replace('combined_native','combined3')
        if (row['dataset'],name) in old.index:
            for field in ['aupr','auroc','tp_1000','fp_1000']:
                assert np.isclose(row[field],old.loc[(row['dataset'],name),field],atol=1e-14,rtol=0)
    dump(ROOT/'RESULTS_FROZEN.json',dict(predictions_seal_sha256=sha(ROOT/'FROZEN_ALL.json'),files_sha256={f.name:sha(f) for f in sorted(ROOT.glob('*.csv'))}))
    frame=pd.DataFrame(results)
    print(frame[~frame.prediction.str.contains('_seed')][['dataset','prediction','aupr','tp_1000','fp_1000']].to_string(index=False),flush=True)


if __name__=='__main__':main()
