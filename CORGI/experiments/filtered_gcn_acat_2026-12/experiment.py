"""Matched per-algorithm GCN + ACAT: freeze first, score separately, then report.

Reuses independent, already-fitted per-algorithm GCN predictions. No inference,
GCN training, settings/seed changes or biological-label-based selection.
"""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
BASE = ROOT.parent / 'filtered_acat_2026-12'
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(PACKAGE))
import common as baseline
from corgi.fusion.combine import acat

DATASETS = baseline.DATASETS
WP2 = baseline.WP2
sha = baseline.sha
write_json = baseline.write_json
RAW = 'Filtered raw ACAT'
GCN = 'Filtered per-algorithm GCN + ACAT'
OLD_RAW = 'Original raw ACAT'
OLD_GCN = 'GCN + ACAT (historical)'


def code_hashes():
    paths = [Path(__file__), BASE/'score.py', PACKAGE/'corgi/fusion/combine.py',
             PACKAGE/'hpc/score_benchmarks.py']
    return {str(p.relative_to(PACKAGE)): sha(p) for p in paths}


def verify_inputs(protocol):
    baseline.verify_all()
    assert protocol['source_hashes'] == code_hashes(), 'Code changed after protocol freeze'
    assert protocol['baseline_protocol_sha256'] == sha(BASE/'protocol.json')
    assert protocol['baseline_seal_sha256'] == sha(BASE/'FROZEN_ALL.json')
    assert protocol['datasets'] == DATASETS
    for d, entry in protocol['inputs'].items():
        assert sha(WP2/'records'/d/'frozen.json') == entry['original_manifest_sha256']
        for name, digest in entry['files'].items():
            assert sha(WP2/'artifacts'/d/'predictions'/name) == digest, (d, name)


def predict():
    if (ROOT/'protocol.json').exists():
        raise RuntimeError('Protocol already exists; refusing a silent prediction rerun')
    base = baseline.verify_all()  # Labels/performance tables are not read here.
    inputs = {}
    for d in DATASETS:
        old = json.loads((WP2/'records'/d/'frozen.json').read_text())
        names = base['inputs'][d]['original_members']
        kept = base['inputs'][d]['kept']
        assert names == old['members'] and set(kept) <= set(names)
        needed = [f'{mode}__{name}.npy' for mode in ('raw','current') for name in names]
        needed += ['pairs.npz','acat__raw_plus_current.npy']
        inputs[d] = dict(members=kept, original_members=names,
                         excluded=base['inputs'][d]['excluded'], directed=old['directed'],
                         original_manifest_sha256=sha(WP2/'records'/d/'frozen.json'),
                         files={n:old['files'][n] for n in needed})
    protocol = dict(datasets=DATASETS, inputs=inputs, source_hashes=code_hashes(),
        baseline_protocol_sha256=sha(BASE/'protocol.json'), baseline_seal_sha256=sha(BASE/'FROZEN_ALL.json'),
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PACKAGE,text=True).strip(),
        model='Existing independent per-algorithm current__ predictions, not the two-dataset voting-graph GCN',
        settings='Reuse original fitted outputs: encoder, decoder, graph, features, loss, training targets, seeds and seed aggregation all unchanged',
        fusion='Equal-weight ACAT over K retained raw vectors plus their K retained GCN reconstruction vectors, exactly the historical per-algorithm fusion rule',
        selection='Use the exact filtered raw-ACAT members on all 13 datasets; no new filters or weighting/tuning',
        evaluation='Freeze every prediction before any gold read; preserve original pairs, DREAM4 undirected evaluation and DREAM5 labelled TF-to-target evaluation',
        ranks='Primary: 25 eligible common individuals + filtered raw ACAT + filtered GCN/ACAT + original raw ACAT + historical GCN/ACAT (29 simultaneous entries). Fixed-reference: insert either filtered candidate into the same 27 references (25 eligible individuals + two historical ensembles), giving 28 entries.',
        status='Previously examined development datasets; no claim of blind validation')
    write_json(ROOT/'protocol.json',protocol)
    verify_inputs(protocol)
    seal = {}
    for d, entry in inputs.items():
        src = WP2/'artifacts'/d/'predictions'
        out = ROOT/'artifacts'/d; out.mkdir(parents=True,exist_ok=True)
        rec = ROOT/'records'/d; rec.mkdir(parents=True,exist_ok=True)
        names, kept = entry['original_members'], entry['members']
        raw = {n:np.load(src/f'raw__{n}.npy',mmap_mode='r') for n in names}
        gcn = {n:np.load(src/f'current__{n}.npy',mmap_mode='r') for n in names}
        reference = np.load(src/'acat__raw_plus_current.npy',mmap_mode='r')
        assert np.array_equal(acat(list(raw.values())+list(gcn.values())),reference), (d,'historical GCN fusion does not reproduce')
        baseline_raw = np.load(BASE/'artifacts'/d/'filtered_raw_acat.npy',mmap_mode='r')
        assert np.array_equal(acat([raw[n] for n in kept]),baseline_raw), (d,'filtered raw baseline mismatch')
        prediction = acat([raw[n] for n in kept]+[gcn[n] for n in kept])
        assert prediction.shape == baseline_raw.shape and np.isfinite(prediction).all()
        np.save(out/'filtered_gcn_acat.npy',prediction)
        shutil.copyfile(BASE/'artifacts'/d/'filtered_raw_acat.npy',out/'filtered_raw_acat.npy')
        shutil.copyfile(src/'pairs.npz',out/'pairs.npz')
        (rec/'members.txt').write_text('\n'.join(kept)+'\n')
        write_json(rec/'frozen.json',dict(dataset=d,members=kept,directed=entry['directed'],
            original_gcn_fusion_bit_identical=True,filtered_raw_bit_identical=True,
            protocol_sha256=sha(ROOT/'protocol.json'),
            files={n:sha(out/n) for n in ('pairs.npz','filtered_raw_acat.npy','filtered_gcn_acat.npy')}))
        seal[d]=sha(rec/'frozen.json')
        print(f'{d}: {len(kept)} raw + {len(kept)} matched GCN members; frozen',flush=True)
        del raw,gcn,reference,baseline_raw,prediction
    write_json(ROOT/'FROZEN_ALL.json',seal)
    print('ALL 13 PREDICTIONS FROZEN. No gold standards or performance tables read.',flush=True)


def verify_frozen():
    p=json.loads((ROOT/'protocol.json').read_text()); verify_inputs(p)
    seal=json.loads((ROOT/'FROZEN_ALL.json').read_text())
    assert set(seal)==set(DATASETS)
    for d in DATASETS:
        path=ROOT/'records'/d/'frozen.json'; assert sha(path)==seal[d]
        f=json.loads(path.read_text())
        assert f['members']==p['inputs'][d]['members']
        assert f['protocol_sha256']==sha(ROOT/'protocol.json')
        for name,digest in f['files'].items(): assert sha(ROOT/'artifacts'/d/name)==digest
    return p


def ranks(values):
    return {m:1+sum(v>s for v in values.values())+(sum(v==s for v in values.values())-1)/2 for m,s in values.items()}


def score():
    import pandas as pd
    from sklearn.metrics import average_precision_score,roc_auc_score
    if (ROOT/'results.csv').exists(): raise RuntimeError('Scores already exist; refusing repeat evaluation')
    protocol=verify_frozen()  # Global seal check BEFORE the first biological label read.
    evaluation=json.loads((BASE/'evaluation.json').read_text())
    for name,digest in evaluation['result_hashes'].items(): assert sha(BASE/name)==digest
    old=pd.read_csv(BASE/'results.csv')
    # Reuse precisely the previous scorer's candidate/label mapping.
    spec=importlib.util.spec_from_file_location('matched_raw_scorer',BASE/'score.py')
    scorer=importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)
    rows=[]; changes=[]; comparison=[]; matrices={}
    for d in DATASETS:
        out=ROOT/'artifacts'/d; entry=protocol['inputs'][d]
        with np.load(out/'pairs.npz') as z:
            genes=z['genes'].astype(str).tolist();source=z['source'];target=z['target']
        y,take=scorer.labels(d,entry['directed'],genes,source,target)
        orders={}; metrics={}
        for method,file in ((RAW,'filtered_raw_acat.npy'),(GCN,'filtered_gcn_acat.npy')):
            values=np.load(out/file,mmap_mode='r')[take];order=np.lexsort((take,-values));orders[method]=order
            row=dict(dataset=d,method=method,members=len(entry['members']),aupr=average_precision_score(y,values),
                     auroc=roc_auc_score(y,values),positives=int(y.sum()),scored_pairs=len(y))
            for budget in (100,500,1000,2000):
                k=min(budget,len(y));tp=int(y[order[:k]].sum())
                row.update({f'budget_{budget}':k,f'tp_{budget}':tp,f'fp_{budget}':k-tp,f'fn_{budget}':int(y.sum())-tp})
            rows.append(row);metrics[method]=row
        prior=old[(old.dataset==d)&(old.method==RAW)].iloc[0]
        for field in ('aupr','auroc','positives','scored_pairs','tp_100','tp_500','tp_1000','tp_2000'):
            assert abs(float(prior[field])-metrics[RAW][field])<1e-12,(d,field,'raw reference differs')
        individuals={r.method:float(r.aupr) for r in old[(old.dataset==d)&(old.kind=='individual')].itertuples() if r.method in entry['members']}
        reference={r.method:float(r.aupr) for r in old[old.dataset==d].itertuples() if r.method in (OLD_RAW,OLD_GCN)}
        matrices[d]={**individuals,**reference,RAW:metrics[RAW]['aupr'],GCN:metrics[GCN]['aupr']}
        best=max(individuals,key=individuals.get)
        comparison.append(dict(dataset=d,members=len(entry['members']),raw_aupr=metrics[RAW]['aupr'],gcn_aupr=metrics[GCN]['aupr'],
            delta=metrics[GCN]['aupr']-metrics[RAW]['aupr'],gcn_rank=ranks({**individuals,GCN:metrics[GCN]['aupr']})[GCN],
            rank_denominator=len(individuals)+1,best_individual=best,best_aupr=individuals[best],
            raw_tp_1000=metrics[RAW]['tp_1000'],gcn_tp_1000=metrics[GCN]['tp_1000'],
            raw_fp_1000=metrics[RAW]['fp_1000'],gcn_fp_1000=metrics[GCN]['fp_1000']))
        for budget in (100,500,1000,2000):
            added=np.setdiff1d(orders[GCN][:budget],orders[RAW][:budget]);lost=np.setdiff1d(orders[RAW][:budget],orders[GCN][:budget])
            changes.append(dict(dataset=d,budget=min(budget,len(y)),true_gained=int(y[added].sum()),true_lost=int(y[lost].sum()),
                                false_added=int((1-y[added]).sum()),false_removed=int((1-y[lost]).sum())))
    common=set.intersection(*(set(s) for s in matrices.values())); assert len(common)==29
    detail=[dict(dataset=d,method=m,aupr=s[m],rank=ranks({k:s[k] for k in common})[m]) for d,s in matrices.items() for m in sorted(common)]
    sums=[dict(method=m,datasets=13,rank_sum=sum(r['rank'] for r in detail if r['method']==m)) for m in common]
    sums.sort(key=lambda r:(r['rank_sum'],r['method']))
    sums=[dict(position=1+sum(s['rank_sum']<r['rank_sum'] for s in sums),**r) for r in sums]
    fixed=[];fixed_details=[]
    refs=common-{RAW,GCN}; assert len(refs)==27
    for candidate in (RAW,GCN):
        total=0
        for d,s in matrices.items():
            rank=ranks({m:s[m] for m in refs|{candidate}})[candidate];total+=rank
            fixed_details.append(dict(dataset=d,method=candidate,rank=rank,competitors=28))
        fixed.append(dict(method=candidate,datasets=13,competitors=28,rank_sum=total))
    base_sums=pd.read_csv(BASE/'primary_rank_sums.csv')
    assert fixed[0]['rank_sum']==float(base_sums.loc[base_sums.method==RAW,'rank_sum'].iloc[0])
    outputs={'results.csv':rows,'comparison.csv':comparison,'edge_changes.csv':changes,'rank_sums.csv':sums,
             'ranks.csv':detail,'fixed_reference_rank_sums.csv':fixed,'fixed_reference_ranks.csv':fixed_details}
    for name,data in outputs.items():pd.DataFrame(data).to_csv(ROOT/name,index=False)
    write_json(ROOT/'evaluation.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),freeze_sha256=sha(ROOT/'FROZEN_ALL.json'),
        baseline_evaluation_sha256=sha(BASE/'evaluation.json'),raw_metrics_reproduced=True,
        improved=sum(r['delta']>0 for r in comparison),decreased=sum(r['delta']<0 for r in comparison),
        unchanged=sum(r['delta']==0 for r in comparison),result_hashes={name:sha(ROOT/name) for name in outputs}))
    print(pd.DataFrame(comparison).to_string(index=False),flush=True)
    print(pd.DataFrame(sums).to_string(index=False),flush=True)


def report():
    import csv
    read=lambda name:list(csv.DictReader((ROOT/name).open()))
    ev=json.loads((ROOT/'evaluation.json').read_text())
    for name,digest in ev['result_hashes'].items(): assert sha(ROOT/name)==digest
    lines=['## Filtered per-algorithm GCN + ACAT — 13 datasets','',
        'Matched comparison using the exact retained members from filtered raw ACAT. Each retained algorithm uses its original frozen, independently fitted GCN reconstruction: all model settings and seeds are unchanged. Equal-weight ACAT combines K raw and K reconstructed vectors. This is not the separate voting-graph GCN.', '',
        f"GCN + ACAT increased AUPR on **{ev['improved']}/13** datasets, decreased it on **{ev['decreased']}/13**, and tied on **{ev['unchanged']}/13**. All predictions were frozen before gold scoring; no training or tuning used gold standards. These are previously examined development datasets.",'',
        '| Dataset | Algorithms | Filtered raw AUPR | Filtered GCN + ACAT AUPR | Change | GCN + ACAT rank |',
        '|---|---:|---:|---:|---:|---:|']
    for r in read('comparison.csv'):
        lines.append(f"| {r['dataset']} | {r['members']} | {float(r['raw_aupr']):.4f} | {float(r['gcn_aupr']):.4f} | {float(r['delta']):+.6f} | {float(r['gcn_rank']):g}/{r['rank_denominator']} |")
    lines+=['','Per-dataset GCN + ACAT ranks compare against retained individual algorithms only. DREAM5 preserves directed TF→target pairs and scores labelled pairs only; DREAM4 retains its original undirected evaluation.','',
            '### Fixed-reference rank sums','',
            'Insert one filtered candidate at a time into the same 27 references: 25 eligible common individual algorithms and the two historical ensembles. This holds the denominator at 28 and reproduces the previous filtered raw-ACAT sum of 56. Lower is better.','',
            '| Method | Datasets | Competitors | Rank sum |','|---|---:|---:|---:|']
    for r in read('fixed_reference_rank_sums.csv'):lines.append(f"| {r['method']} | 13 | 28 | {float(r['rank_sum']):g} |")
    lines+=['','### All-method rank sums','',
            'All 29 entries compete simultaneously on each of the 13 datasets. This denominator differs from the fixed-reference comparison above; do not compare sums across those tables. There is no mean-rank column.','',
            '| Position | Method | Datasets | Rank sum |','|---:|---|---:|---:|']
    for r in read('rank_sums.csv'):lines.append(f"| {r['position']} | {r['method']} | 13 | {float(r['rank_sum']):g} |")
    lines+=['','[Protocol, hashes, member lists, TP/FP/FN and edge changes](EXPERIMENT/README.md). Historical results remain preserved below.','']
    body='\n'.join(lines);start='<!-- filtered-gcn-acat-results:start -->';end='<!-- filtered-gcn-acat-results:end -->'
    for path,prefix in [(PACKAGE.parent/'README.md','CORGI/experiments/filtered_gcn_acat_2026-12'),
                        (PACKAGE/'README.md','experiments/filtered_gcn_acat_2026-12'),
                        (PACKAGE/'docs/BENCHMARK_RESULTS_2026-12.md','../experiments/filtered_gcn_acat_2026-12')]:
        text=path.read_text();block=start+'\n'+body.replace('EXPERIMENT',prefix)+'\n'+end
        if start in text:
            a=text.index(start);b=text.index(end,a)+len(end);text=text[:a]+block+text[b:]
        else:
            anchor='<!-- filtered-acat-results:start -->';a=text.index(anchor);text=text[:a]+block+'\n\n'+text[a:]
        path.write_text(text)
    (ROOT/'TABLES.md').write_text(body.replace('EXPERIMENT','.'))
    readme=ROOT/'README.md'
    text=readme.read_text().replace('— prepared, not yet run', '— scored')
    text=text.replace('Review the run log and tests\nbefore committing or publishing results; no result or success is claimed yet.',
                      'Review the run log and tests\nbefore committing or publishing results. The user-run evaluation is now in TABLES.md.')
    readme.write_text(text)
    print('Updated full inline tables in both READMEs and benchmark documentation. No commit/push performed.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['predict','score','report'])
    args=parser.parse_args()
    {'predict':predict,'score':score,'report':report}[args.stage]()
