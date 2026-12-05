"""External evaluation after both datasets and both depths have frozen."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from experiment import ROOT,PACKAGE,DATASETS,DIAG_ROOT,diag,sha,dump,verify


def main():
    protocol,records=verify()
    feature_seal=json.loads((DIAG_ROOT/'FEATURES_FROZEN.json').read_text())
    inputs={}
    for dataset in DATASETS:
        inputs[dataset]=diag.load_inputs(dataset)
        assert inputs[dataset][-1]==protocol['inputs'][dataset]
        assert feature_seal['datasets'][dataset]['input']==protocol['inputs'][dataset]
        assert sha(DIAG_ROOT/'artifacts'/f'{dataset}.npz')==feature_seal['datasets'][dataset]['features_sha256']
    rows=[];paths=[];changes=[]
    for dataset in DATASETS:
        genes,src,dst,ids,old,_=inputs[dataset]
        # FIRST gold access, after all models, inputs and path features verified.
        gold=next(p for p in (PACKAGE/'benchmarks'/dataset).iterdir() if p.stem=='gold')
        labels=pd.read_csv(gold,sep='\t',header=None,names=['source','target','label'])
        take,y=diag.labelled_view(genes,src,dst,labels)
        with np.load(DIAG_ROOT/'artifacts'/f'{dataset}.npz') as z:
            inside=z['inside'][take];distance=z['distance'][take]
        path=np.where(distance<0,'no_path',np.where(distance==2,'2_hops',np.where(distance==3,'3_hops','4plus')))
        selections={}
        for name,item in records[dataset]['predictions'].items():
            full=np.load(PACKAGE/item['path']);v=full[take];order=diag.order(v,take)
            row=dict(dataset=dataset,prediction=name,kind=item['kind'],depth=item.get('depth',np.nan),seed=item.get('seed',np.nan),
                scored_pairs=len(y),positives=int(y.sum()),aupr=average_precision_score(y,v),auroc=roc_auc_score(y,v))
            for k in diag.BUDGETS:
                selected=np.zeros(len(y),bool);selected[order[:k]]=True;selections[(name,k)]=selected
                c=diag.counts(y,selected)
                row.update({f'tp_{k}':c['tp'],f'fp_{k}':c['fp'],f'fn_{k}':int(y.sum())-c['tp'],
                    f'precision_{k}':c['precision'],f'recall_{k}':c['tp']/int(y.sum())})
                if item['kind'] in ['gcn','combined','raw_acat']:
                    for is_input in [False,True]:
                        for hops in ['2_hops','3_hops','4plus','no_path']:
                            paths.append(dict(dataset=dataset,prediction=name,budget=k,input_edge=is_input,path=hops,
                                **diag.counts(y,selected&(inside==is_input)&(path==hops))))
            if item['kind']=='gcn':
                c=diag.counts(y,v>=.5)
                row.update(selected_all_pairs=int((full>=.5).sum()),selected_labelled=c['n'],selected_tp=c['tp'],selected_fp=c['fp'],
                    selected_precision=c['precision'],selected_recall=c['tp']/int(y.sum()),threshold=.5)
            rows.append(row)
        for family in ['gcn','combined']:
            for k in diag.BUDGETS:
                a=selections[(family+'2',k)];b=selections[(family+'3',k)]
                for state,selected in [('gained',a&~b),('lost',b&~a)]:
                    for is_input in [False,True]:
                        for hops in ['2_hops','3_hops','4plus','no_path']:
                            changes.append(dict(dataset=dataset,family=family,budget=k,state=state,input_edge=is_input,path=hops,
                                **diag.counts(y,selected&(inside==is_input)&(path==hops))))
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results.csv',index=False)
    pd.DataFrame(paths).to_csv(ROOT/'path_counts.csv',index=False)
    pd.DataFrame(changes).to_csv(ROOT/'changes_2_vs_3.csv',index=False)
    comparisons=[]
    for dataset in DATASETS:
        indexed=df[df.dataset==dataset].set_index('prediction')
        for family in ['gcn','combined']:
            a=indexed.loc[family+'2'];b=indexed.loc[family+'3']
            r=dict(dataset=dataset,family=family,aupr_2=float(a.aupr),aupr_3=float(b.aupr),aupr_delta=float(a.aupr-b.aupr),
                fp1000_2=int(a.fp_1000),fp1000_3=int(b.fp_1000),fp1000_delta=int(a.fp_1000-b.fp_1000),
                tp1000_2=int(a.tp_1000),tp1000_3=int(b.tp_1000),raw_acat_aupr=float(indexed.loc['raw_acat','aupr']))
            comparisons.append(r)
    pd.DataFrame(comparisons).to_csv(ROOT/'comparison.csv',index=False)
    dump(ROOT/'summary.json',dict(comparisons=comparisons,interpretation='Single fixed paired control; no gold used in training or tuning; all three seeds averaged; no defaults changed'))
    dump(ROOT/'RESULTS_FROZEN.json',dict(predictions_seal_sha256=sha(ROOT/'FROZEN_ALL.json'),
        files_sha256={p.name:sha(p) for p in sorted(ROOT.glob('*.csv'))}|{'summary.json':sha(ROOT/'summary.json')}))
    print(pd.DataFrame(comparisons).to_string(index=False),flush=True)


if __name__=='__main__':main()
