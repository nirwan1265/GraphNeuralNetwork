"""External labelled-pair evaluation only after both ensembles are frozen."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from experiment import ROOT, PACKAGE, DATASETS, PRIOR, previous, diag, verify, sha, dump


def counts(y, mask):
    c = diag.counts(y, mask)
    return dict(**c, fn=int(y.sum())-c['tp'], recall=c['tp']/int(y.sum()))


def topmask(v, ids, k):
    mask = np.zeros(len(v), dtype=bool)
    mask[diag.order(v, ids)[:k]] = True
    return mask


def main():
    protocol, records = verify()
    inputs = {d: diag.load_inputs(d) for d in DATASETS}
    for d, data in inputs.items():
        assert data[-1] == protocol['inputs'][d] == records[d]['input']
    results, strict_rows, matched, path_rows, changes, tiers = [], [], [], [], [], []
    feature_root = previous.DIAG_ROOT
    feature_seal = json.loads((feature_root / 'FEATURES_FROZEN.json').read_text())
    for d in DATASETS:
        assert sha(feature_root / 'artifacts' / f'{d}.npz') == feature_seal['datasets'][d]['features_sha256']
    for dataset in DATASETS:
        genes, src, dst, input_ids, _, _ = inputs[dataset]
        record = records[dataset]
        values = {name: np.load(PACKAGE / item['path']) for name,item in record['predictions'].items()}
        votes = np.load(PACKAGE / record['votes']['path'])
        strict = votes >= 2
        # First gold access: all models, ensembles, inputs, features are already frozen/verified.
        gold = next(p for p in (PACKAGE / 'benchmarks' / dataset).iterdir() if p.stem == 'gold')
        labels = pd.read_csv(gold, sep='\t', header=None, names=['source','target','label'])
        take, y = diag.labelled_view(genes, src, dst, labels)
        with np.load(feature_root / 'artifacts' / f'{dataset}.npz') as z:
            inside, distance = z['inside'][take], z['distance'][take]
        paths = np.where(distance<0,'no_path',np.where(distance==2,'2_hops',np.where(distance==3,'3_hops','4plus')))
        strict_labeled = strict[take]
        n_all, n_label = int(strict.sum()), int(strict_labeled.sum())
        strict_rows.append(dict(dataset=dataset, selected_all=n_all, selected_labelled=n_label,
            unlabelled=n_all-n_label, **counts(y, strict_labeled)))
        for tier in range(4):
            tiers.append(dict(dataset=dataset, votes=tier, all_pairs=int((votes==tier).sum()), **counts(y, votes[take]==tier)))
        selections = {}
        for name, full in values.items():
            v = full[take]
            row = dict(dataset=dataset, prediction=name, scored_pairs=len(y), positives=int(y.sum()),
                aupr=average_precision_score(y,v), auroc=roc_auc_score(y,v))
            for k in diag.BUDGETS:
                chosen = topmask(v,take,k); selections[(name,k)] = chosen
                row.update({f'{key}_{k}':value for key,value in counts(y,chosen).items()})
                for flag in [False,True]:
                    for path in ['2_hops','3_hops','4plus','no_path']:
                        path_rows.append(dict(dataset=dataset,prediction=name,budget=k,input_edge=flag,path=path,
                            **counts(y,chosen & (inside==flag) & (paths==path))))
            results.append(row)
            # Actual all-candidate deployment budget: identical number selected, possibly differing label coverage.
            selected_all = topmask(full,np.arange(len(full)),n_all)
            if name == 'vote_rank012':
                assert np.array_equal(selected_all, strict)
            matched.append(dict(dataset=dataset,prediction=name,comparison='same_all_candidate_budget',
                budget=n_all, selected_all=int(selected_all.sum()),selected_labelled=int(selected_all[take].sum()),
                **counts(y,selected_all[take])))
            # Retrospective labelled-only comparison: identical measured TP+FP denominator.
            selected_lab = topmask(v,take,n_label)
            if name == 'vote_rank012':
                assert np.array_equal(selected_lab, strict_labeled)
            matched.append(dict(dataset=dataset,prediction=name,comparison='same_labelled_budget',
                budget=n_label,selected_all=np.nan,selected_labelled=int(selected_lab.sum()),**counts(y,selected_lab)))
        for ensemble in ['mean_rank012','vote_rank012']:
            for reference in ['raw_acat','gcn0','gcn1','gcn2','gcn3']:
                for k in diag.BUDGETS:
                    a,b=selections[(ensemble,k)],selections[(reference,k)]
                    for state, chosen in [('gained',a&~b),('lost',b&~a)]:
                        changes.append(dict(dataset=dataset,ensemble=ensemble,reference=reference,budget=k,state=state,
                            **counts(y,chosen)))
    tables = dict(results=results,strict_majority=strict_rows,matched_budgets=matched,
        path_counts=path_rows,changes_vs_references=changes,vote_tiers=tiers)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(ROOT / f'{name}.csv',index=False)
    # Ensure frozen reference results exactly reproduce the preceding experiment.
    prior = pd.read_csv(PRIOR / 'results.csv').set_index(['dataset','prediction'])
    for row in results:
        key=(row['dataset'],row['prediction'])
        if key in prior.index:
            for metric in ['aupr','auroc','tp_1000','fp_1000']:
                assert np.isclose(row[metric],prior.loc[key,metric],rtol=0,atol=1e-14), (key,metric)
    dump(ROOT / 'RESULTS_FROZEN.json',dict(predictions_seal_sha256=sha(ROOT/'FROZEN_ALL.json'),
        files_sha256={p.name:sha(p) for p in sorted(ROOT.glob('*.csv'))}))
    print(pd.DataFrame(results)[['dataset','prediction','aupr','tp_1000','fp_1000']].to_string(index=False),flush=True)
    print('STRICT MAJORITY:',pd.DataFrame(strict_rows).to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
