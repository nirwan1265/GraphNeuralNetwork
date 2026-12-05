"""External scorer: first verify the full freeze, then read biological labels."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from experiment import ROOT,PACKAGE,DATASET,verify_frozen


def labelled_view(genes,src,dst,labels):
    n=len(genes);gp={str(g):i for i,g in enumerate(genes)}
    codes=src*n+dst
    if (np.diff(codes)<=0).any():raise ValueError('Candidate pairs must be unique and ordered')
    table=labels[labels.source.isin(gp)&labels.target.isin(gp)&labels.label.isin([0,1])].copy()
    si=table.source.map(gp).to_numpy();ti=table.target.map(gp).to_numpy()
    labelled=si*n+ti;keep=np.isin(labelled,codes)&(si!=ti)
    labelled=labelled[keep];y=table.label.to_numpy(dtype=int)[keep]
    if len(np.unique(labelled))!=len(labelled):raise ValueError('Duplicate labelled pairs')
    take=np.searchsorted(codes,labelled)
    if not np.array_equal(codes[take],labelled):raise ValueError('Labelled pair mapping mismatch')
    return take,y


def descending_order(scores,pair_ids):
    # uint8 negation wraps 1 to 255: cast before negating voting/binary scores.
    return np.lexsort((pair_ids,-np.asarray(scores,dtype=np.float64)))


def main():
    protocol,manifest=verify_frozen()
    predictions=manifest['predictions']
    with np.load(ROOT/'artifacts'/'pairs.npz') as z:
        genes=z['genes'].astype(str);src=z['source'];dst=z['target']
    # FIRST biological-label access: every model and baseline is already frozen.
    gold=next(p for p in (PACKAGE/'benchmarks'/DATASET).iterdir() if p.stem=='gold')
    labels=pd.read_csv(gold,sep='\t',header=None,names=['source','target','label'])
    take,y=labelled_view(genes,src,dst,labels)
    raw=np.load(PACKAGE/predictions['raw_acat']['path'],mmap_mode='r')[take]
    raw_order=descending_order(raw,take);rows=[];changes=[]
    for name,item in sorted(predictions.items()):
        full=np.load(PACKAGE/item['path'],mmap_mode='r');v=full[take]
        row=dict(prediction=name,kind=item['kind'],graph_key=item.get('graph_key',''),
                 algorithm=item.get('algorithm',''),score_cutoff=item.get('score_cutoff',np.nan),
                 seed=item.get('seed',np.nan),aupr=average_precision_score(y,v),
                 auroc=roc_auc_score(y,v),scored_pairs=len(y),positives=int(y.sum()))
        order=descending_order(v,take)
        for budget in (100,500,1000,2000):
            k=min(budget,len(y));tp=int(y[order[:k]].sum())
            row.update({f'budget_{budget}':k,f'tp_{budget}':tp,f'fp_{budget}':k-tp,f'fn_{budget}':int(y.sum())-tp})
        if item['kind'] in ('binary_graph','gcn'):
            selected=v>=.5;tp=int(y[selected].sum());fp=int(selected.sum())-tp
            row.update(fixed_threshold=.5,selected_all_pairs=int((full>=.5).sum()),
                selected_labelled_pairs=int(selected.sum()),selected_tp=tp,selected_fp=fp,
                selected_fn=int(y.sum())-tp,
                selected_precision=tp/int(selected.sum()) if selected.any() else np.nan,
                selected_recall=tp/int(y.sum()))
        if item['kind'] in ('gcn','raw_plus_gcn'):
            for budget in (100,500,1000,2000):
                gained=np.setdiff1d(order[:budget],raw_order[:budget]);lost=np.setdiff1d(raw_order[:budget],order[:budget])
                changes.append(dict(prediction=name,kind=item['kind'],graph_key='c04_a30',budget=min(budget,len(y)),
                    true_gained=int(y[gained].sum()),true_lost=int(y[lost].sum()),
                    false_added=int((1-y[gained]).sum()),false_removed=int((1-y[lost]).sum())))
        rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results.csv',index=False)
    pd.DataFrame(changes).to_csv(ROOT/'edge_changes_vs_raw.csv',index=False)
    algorithms=df[df.kind=='algorithm'].sort_values('aupr',ascending=False)
    algorithms.to_csv(ROOT/'individual_algorithms.csv',index=False)
    by=df.set_index('prediction')
    summary=dict(dataset=DATASET,status=manifest['status'],cutoff=protocol['cutoff'],
        agreement_percent=protocol['agreement_percent'],members=len(protocol['members']),
        scored_pairs=len(y),positives=int(y.sum()),
        raw_acat_aupr=float(by.loc['raw_acat','aupr']),
        original_29_acat_aupr=float(by.loc['raw_acat_29_reference','aupr']),
        binary_aupr=float(by.loc['binary_graph','aupr']),
        vote_raw_tiebreak_aupr=float(by.loc['vote_raw_tiebreak','aupr']),
        raw_plus_binary_aupr=float(by.loc['raw_plus_binary','aupr']),
        best_individual_algorithm=algorithms.iloc[0]['algorithm'],
        best_individual_aupr=float(algorithms.iloc[0]['aupr']),
        interpretation='One fixed transfer from E. coli; this benchmark has been examined before. No retuning or statistical significance claim.')
    if manifest['status']=='trained':
        combined=float(by.loc['raw_plus_gcn','aupr'])
        summary.update(gcn_aupr=float(by.loc['gcn','aupr']),combined_aupr=combined,
            combined_minus_raw=combined-summary['raw_acat_aupr'],
            primary_pass=bool(combined>summary['raw_acat_aupr'] and combined>summary['raw_plus_binary_aupr']),
            beats_original_29=bool(combined>summary['original_29_acat_aupr']))
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    print(df[df.kind!='algorithm'][['prediction','aupr','auroc','tp_100','tp_500','tp_1000','tp_2000']].to_string(index=False),flush=True)


if __name__=='__main__':main()
