"""External scoring only after every seed and requested subset freezes."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from experiment import ROOT,PACKAGE,DATASETS,THRESHOLDS,diag,sha,dump,verify


def stats(y,mask):
    c=diag.counts(y,mask)
    return dict(**c,fn=int(y.sum())-c['tp'],recall=c['tp']/int(y.sum()))


def choose(order,n,size):
    selected=np.zeros(size,bool);selected[order[:n]]=True;return selected


def main():
    p,records=verify()
    inputs={d:diag.load_inputs(d) for d in DATASETS}
    for d,data in inputs.items():assert data[-1]==p['inputs'][d]==records[d]['input']
    results=[];subsets=[];matched=[];seeds=[];changes=[]
    for dataset in DATASETS:
        genes,src,dst,ids,_,_=inputs[dataset];record=records[dataset]
        full={name:np.load(PACKAGE/ref['path']) for name,ref in record['predictions'].items()}
        # FIRST gold access after all 200 models and every requested selection are frozen.
        gold=next(f for f in (PACKAGE/'benchmarks'/dataset).iterdir() if f.stem=='gold')
        labels=pd.read_csv(gold,sep='\t',header=None,names=['source','target','label'])
        take,y=diag.labelled_view(genes,src,dst,labels)
        inside=np.zeros(len(src),bool);inside[ids]=True;in_label=inside[take]
        global_orders={name:diag.order(v,np.arange(len(v))) for name,v in full.items() if name!='frequency'}
        label_orders={name:diag.order(v[take],take) for name,v in full.items()}
        selections={}
        for name,v in full.items():
            row=dict(dataset=dataset,prediction=name,positives=int(y.sum()),scored_pairs=len(y),
                aupr=average_precision_score(y,v[take]),auroc=roc_auc_score(y,v[take]))
            for k in diag.BUDGETS:
                selected=choose(label_orders[name],k,len(y));selections[(name,k)]=selected
                c=stats(y,selected);row.update({f'{key}_{k}':val for key,val in c.items()})
                for flag in [True,False]:
                    cc=diag.counts(y,selected & (in_label==flag));prefix='input' if flag else 'outside'
                    row.update({f'{prefix}_tp_{k}':cc['tp'],f'{prefix}_fp_{k}':cc['fp']})
            results.append(row)
        for t in THRESHOLDS:
            mask=np.load(PACKAGE/record['subsets'][str(t)]['path']);selected=mask[take]
            n_all,n_lab=int(mask.sum()),int(selected.sum())
            row=dict(dataset=dataset,threshold_percent=t,selected_all=n_all,selected_labelled=n_lab,
                unlabelled=n_all-n_lab,**stats(y,selected))
            for flag in [True,False]:
                c=diag.counts(y,selected & (in_label==flag));prefix='input' if flag else 'outside'
                row.update({f'{prefix}_tp':c['tp'],f'{prefix}_fp':c['fp']})
            subsets.append(row)
            for name in global_orders:
                chosen_all=choose(global_orders[name],n_all,len(src))
                chosen_lab=choose(label_orders[name],n_lab,len(y))
                if name=='frequency_rank':
                    np.testing.assert_array_equal(chosen_all,mask)
                    np.testing.assert_array_equal(chosen_lab,selected)
                matched.append(dict(dataset=dataset,threshold_percent=t,prediction=name,
                    comparison='same_all_candidate_budget',budget=n_all,selected_all=n_all,**stats(y,chosen_all[take])))
                matched.append(dict(dataset=dataset,threshold_percent=t,prediction=name,
                    comparison='same_labelled_budget',budget=n_lab,selected_all=np.nan,**stats(y,chosen_lab)))
        for f in record['fits']:
            v=np.load(PACKAGE/f['prediction']['path'])[take]
            order=diag.order(v,take);selected=choose(order,1000,len(y))
            seeds.append(dict(dataset=dataset,seed=f['seed'],aupr=average_precision_score(y,v),**stats(y,selected)))
        for name in ['mean100','frequency_rank']:
            for reference in ['raw_acat','gcn2']:
                for k in diag.BUDGETS:
                    a,b=selections[(name,k)],selections[(reference,k)]
                    for state,mask in [('gained',a&~b),('lost',b&~a)]:
                        changes.append(dict(dataset=dataset,prediction=name,reference=reference,budget=k,state=state,**diag.counts(y,mask)))
    for name,rows in dict(results=results,strict_subsets=subsets,matched_budgets=matched,per_seed=seeds,changes_vs_references=changes).items():
        pd.DataFrame(rows).to_csv(ROOT/f'{name}.csv',index=False)
    dump(ROOT/'RESULTS_FROZEN.json',dict(predictions_seal_sha256=sha(ROOT/'FROZEN_ALL.json'),
        files_sha256={f.name:sha(f) for f in sorted(ROOT.glob('*.csv'))}))
    print(pd.DataFrame(results)[['dataset','prediction','aupr','tp_1000','fp_1000']].to_string(index=False),flush=True)
    print(pd.DataFrame(subsets).to_string(index=False),flush=True)


if __name__=='__main__':main()
