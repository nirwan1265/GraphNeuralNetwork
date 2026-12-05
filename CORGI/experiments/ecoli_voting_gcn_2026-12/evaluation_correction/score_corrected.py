"""External biological evaluation only, after every planned voting-GCN output freezes."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from experiment import ROOT,PACKAGE,DATASET,PRIMARY,sha,verify_protocol,validate_fit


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
    protocol,baselines=verify_protocol()
    seal=json.loads((ROOT/'FROZEN_ALL.json').read_text())
    if seal['protocol_sha256']!=sha(ROOT/'protocol.json') or seal['baselines_sha256']!=sha(ROOT/'baselines.json'):
        raise ValueError('Changed sealed protocol/baselines')
    if set(seal['fits'])!={g['key'] for g in protocol['graphs']}:raise ValueError('Incomplete planned model set')
    predictions=dict(baselines['predictions']);fit_records={}
    for g in protocol['graphs']:
        if sha(ROOT/'fits'/f"{g['key']}.json")!=seal['fits'][g['key']]:raise ValueError('Changed fit manifest')
        record=validate_fit(g['index'],protocol=protocol)
        fit_records[g['key']]=record;predictions.update(record['predictions'])
    for name,item in predictions.items():
        if sha(PACKAGE/item['path'])!=item['sha256']:raise ValueError(f'Changed prediction: {name}')
    pairs_path=ROOT/'artifacts'/'pairs.npz'
    if sha(pairs_path)!=baselines['pairs_sha256']:raise ValueError('Changed candidates')
    with np.load(pairs_path) as z:genes=z['genes'].astype(str);src=z['source'];dst=z['target']
    # FIRST biological-label access occurs only after the complete verification above.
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
                changes.append(dict(prediction=name,kind=item['kind'],graph_key=item['graph_key'],budget=min(budget,len(y)),
                    true_gained=int(y[gained].sum()),true_lost=int(y[lost].sum()),
                    false_added=int((1-y[gained]).sum()),false_removed=int((1-y[lost]).sum())))
        rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results.csv',index=False)
    pd.DataFrame(changes).to_csv(ROOT/'edge_changes_vs_raw.csv',index=False)
    algorithms=df[df.kind=='algorithm'].sort_values('aupr',ascending=False)
    algorithms.to_csv(ROOT/'individual_algorithms.csv',index=False)
    by=df.set_index('prediction');raw_ap=float(by.loc['raw_acat','aupr']);grid_rows=[]
    for g in protocol['graphs']:
        key=g['key'];cutoff_index=round(g['score_cutoff']*10)
        r=dict(**g,status=fit_records[key]['status'],raw_acat_aupr=raw_ap,
            binary_aupr=float(by.loc[f'binary_{key}','aupr']),
            binary_selected_labelled=int(by.loc[f'binary_{key}','selected_labelled_pairs']),
            binary_tp=int(by.loc[f'binary_{key}','selected_tp']),
            binary_fp=int(by.loc[f'binary_{key}','selected_fp']),
            binary_recall=float(by.loc[f'binary_{key}','selected_recall']),
            vote_count_aupr=float(by.loc[f'vote_count_c{cutoff_index:02d}','aupr']),
            vote_raw_tiebreak_aupr=float(by.loc[f'vote_raw_tiebreak_c{cutoff_index:02d}','aupr']),
            raw_plus_binary_aupr=float(by.loc[f'raw_plus_binary_{key}','aupr']))
        if r['status']=='trained':
            r.update(gcn_aupr=float(by.loc[f'gcn_{key}','aupr']),
                raw_plus_gcn_aupr=float(by.loc[f'raw_plus_gcn_{key}','aupr']),
                gcn_auroc=float(by.loc[f'gcn_{key}','auroc']),
                raw_plus_gcn_auroc=float(by.loc[f'raw_plus_gcn_{key}','auroc']),
                gcn_tp_1000=int(by.loc[f'gcn_{key}','tp_1000']),
                raw_plus_gcn_tp_1000=int(by.loc[f'raw_plus_gcn_{key}','tp_1000']),
                seed_aupr_min=min(float(by.loc[f'gcn_{key}_seed{s}','aupr']) for s in protocol['seeds']),
                seed_aupr_max=max(float(by.loc[f'gcn_{key}_seed{s}','aupr']) for s in protocol['seeds']))
            r.update(gcn_minus_raw=r['gcn_aupr']-raw_ap,
                gcn_minus_vote_rank=r['gcn_aupr']-r['vote_raw_tiebreak_aupr'],
                combined_minus_raw=r['raw_plus_gcn_aupr']-raw_ap,
                combined_minus_raw_plus_binary=r['raw_plus_gcn_aupr']-r['raw_plus_binary_aupr'])
        grid_rows.append(r)
    grid=pd.DataFrame(grid_rows);grid.to_csv(ROOT/'grid_comparison.csv',index=False)
    for column in ['gcn_aupr','raw_plus_gcn_aupr','binary_aupr','raw_plus_binary_aupr']:
        grid.pivot(index='score_cutoff',columns='agreement_percent',values=column).to_csv(ROOT/f'{column}_matrix.csv')
    trained=grid[grid.status=='trained']
    summary=dict(dataset=DATASET,settings=len(grid),trained_settings=len(trained),empty_settings=len(grid)-len(trained),
        raw_acat_aupr=raw_ap,primary_graph=PRIMARY,
        gcn_beats_raw=int((trained.gcn_minus_raw>0).sum()),
        gcn_beats_vote_rank=int((trained.gcn_minus_vote_rank>0).sum()),
        combined_beats_raw=int((trained.combined_minus_raw>0).sum()),
        combined_beats_raw_plus_binary=int((trained.combined_minus_raw_plus_binary>0).sum()),
        best_observed_gcn_graph=trained.loc[trained.gcn_aupr.idxmax(),'key'],
        best_observed_combination_graph=trained.loc[trained.raw_plus_gcn_aupr.idxmax(),'key'],
        best_raw_algorithm=algorithms.iloc[0]['algorithm'],best_raw_algorithm_aupr=float(algorithms.iloc[0]['aupr']),
        interpretation='Grid maxima are post-hoc descriptive, not a gold-free selected configuration or confirmatory result.')
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    print('Primary setting:',grid[grid.key==PRIMARY].to_string(index=False),flush=True)
    print('Top individual algorithms:',algorithms[['algorithm','aupr','auroc']].head(8).to_string(index=False),flush=True)


if __name__=='__main__':
    import hashlib
    import shutil
    archive=ROOT/'evaluation_correction'/'original'
    if archive.exists():raise ValueError('Correction already started; inspect before retry')
    archive.mkdir()
    files=list(ROOT.glob('*.csv'))+[ROOT/'summary.json']
    original_hashes={}
    for path in files:
        original_hashes[path.name]=sha(path)
        shutil.copy2(path,archive/path.name)
    before=pd.read_csv(ROOT/'results.csv').set_index('prediction')
    main()
    after=pd.read_csv(ROOT/'results.csv').set_index('prediction')
    assert before.index.equals(after.index)
    unchanged=['aupr','auroc','scored_pairs','positives']+[c for c in before if c.startswith('selected_')]
    for column in unchanged:
        np.testing.assert_array_equal(before[column].to_numpy(),after[column].to_numpy())
    budgets=[c for c in before if c.startswith(('tp_','fp_','fn_'))]
    changed=(before[budgets]!=after[budgets]).any(axis=1)
    changed_kinds=sorted(after.loc[changed,'kind'].unique().tolist())
    assert changed_kinds==['binary_graph','vote_count']
    audit=dict(reason='Cast unsigned scores to float64 before descending top-K sort; unsigned negation wraps around',
        changed_predictions=int(changed.sum()),changed_kinds=changed_kinds,
        unchanged_metrics=unchanged,original_files_sha256=original_hashes,
        corrected_files_sha256={p.name:sha(p) for p in files},
        original_protocol_sha256=sha(ROOT/'protocol.json'),
        original_prediction_seal_sha256=sha(ROOT/'FROZEN_ALL.json'),
        correction_script_sha256=sha(Path(__file__)),
        training_or_tuning_changes=False)
    (ROOT/'evaluation_correction'/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Verified: all AUPR/AUROC and selected-edge counts unchanged; only binary/vote top-K counts corrected.',flush=True)
