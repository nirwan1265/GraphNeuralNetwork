"""External evaluation of new 0/1 and frozen 2/3 message-passing controls."""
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
            for new_depth in [1,0]:
                for reference_depth in [2,3]:
                    for k in diag.BUDGETS:
                        a=selections[(family+str(new_depth),k)];b=selections[(family+str(reference_depth),k)]
                        for state,selected in [('gained',a&~b),('lost',b&~a)]:
                            for is_input in [False,True]:
                                for hops in ['2_hops','3_hops','4plus','no_path']:
                                    changes.append(dict(dataset=dataset,family=family,new_depth=new_depth,reference_depth=reference_depth,
                                        budget=k,state=state,input_edge=is_input,path=hops,
                                        **diag.counts(y,selected&(inside==is_input)&(path==hops))))
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results.csv',index=False)
    pd.DataFrame(paths).to_csv(ROOT/'path_counts.csv',index=False)
    pd.DataFrame(changes).to_csv(ROOT/'changes_vs_frozen.csv',index=False)
    pf=pd.DataFrame(paths)
    pf.groupby(['dataset','prediction','budget','input_edge'])[['n','tp','fp']].sum().reset_index().to_csv(ROOT/'input_vs_noninput.csv',index=False)
    comparisons=[];matrix=[]
    for dataset in DATASETS:
        indexed=df[df.dataset==dataset].set_index('prediction')
        for family in ['gcn','combined']:
            for depth in [3,2,1,0]:
                a=indexed.loc[family+str(depth)]
                matrix.append(dict(dataset=dataset,family=family,depth=depth,aupr=float(a.aupr),auroc=float(a.auroc),
                    tp1000=int(a.tp_1000),fp1000=int(a.fp_1000),raw_acat_aupr=float(indexed.loc['raw_acat','aupr'])))
            for new_depth in [1,0]:
                for reference_depth in [2,3]:
                    a=indexed.loc[family+str(new_depth)];b=indexed.loc[family+str(reference_depth)]
                    comparisons.append(dict(dataset=dataset,family=family,new_depth=new_depth,reference_depth=reference_depth,
                        aupr_new=float(a.aupr),aupr_reference=float(b.aupr),aupr_delta=float(a.aupr-b.aupr),
                        fp1000_new=int(a.fp_1000),fp1000_reference=int(b.fp_1000),fp1000_delta=int(a.fp_1000-b.fp_1000),
                        tp1000_new=int(a.tp_1000),tp1000_reference=int(b.tp_1000)))
    pd.DataFrame(comparisons).to_csv(ROOT/'comparisons.csv',index=False)
    pd.DataFrame(matrix).to_csv(ROOT/'depth_matrix.csv',index=False)
    dump(ROOT/'summary.json',dict(matrix=matrix,interpretation='Fixed diagnostic ablation. All new predictions frozen before scoring; no gold in training/tuning, no defaults changed.'))
    dump(ROOT/'RESULTS_FROZEN.json',dict(predictions_seal_sha256=sha(ROOT/'FROZEN_ALL.json'),
        files_sha256={p.name:sha(p) for p in sorted(ROOT.glob('*.csv'))}|{'summary.json':sha(ROOT/'summary.json')}))
    print(pd.DataFrame(matrix).to_string(index=False),flush=True)


if __name__=='__main__':main()
