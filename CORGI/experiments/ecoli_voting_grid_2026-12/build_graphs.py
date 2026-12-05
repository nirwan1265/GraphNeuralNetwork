"""Build 49 directed voting graphs from frozen E. coli predictions; no labels."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
WP2=ROOT.parent/'gcn_features_2026-12'
PRIOR=ROOT.parent/'ecoli_cutoff05_audit_2026-12'
DATASET='dream5_net3_ecoli'
CUTOFF_TENTHS=list(range(2,9))
AGREEMENT_PCTS=list(range(20,81,10))


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n')


def write_csv(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def vote_requirement(percent,count):
    # Exact ceiling, without floating-point percent rounding.
    return (percent*count+99)//100


def coverage(mask,src,dst,n,tfs):
    out=np.bincount(src[mask],minlength=n)
    inc=np.bincount(dst[mask],minlength=n)
    return dict(edges=int(mask.sum()),tf_with_outgoing=int((out[tfs]>0).sum()),
        targets_with_incoming=int((inc>0).sum()),genes_with_incident_edge=int(((out+inc)>0).sum()),
        isolated_genes=int(((out+inc)==0).sum()),max_tf_outdegree=int(out.max()))


def main():
    started=time.monotonic()
    if (ROOT/'protocol.json').exists():raise ValueError('Existing protocol; refusing silent overwrite')
    assert vote_requirement(50,28)==14 and vote_requirement(20,28)==6
    assert vote_requirement(80,28)==23
    np.testing.assert_array_equal(np.array([13,14,15])>=vote_requirement(50,28),[False,True,True])
    record=WP2/'records'/DATASET;source=WP2/'artifacts'/DATASET/'predictions'
    seal=json.loads((WP2/'FROZEN_ALL.json').read_text())
    if sha(record/'frozen.json')!=seal[DATASET]:raise ValueError('Changed input manifest')
    frozen=json.loads((record/'frozen.json').read_text())
    if not frozen['directed']:raise ValueError('Expected directed TF candidate pairs')
    names=sorted(frozen['members']);m=len(names)
    if m!=28:raise ValueError('This fixed grid expects the same 28 algorithms as the previous audit')
    required=['pairs.npz']+[f'raw__{a}.npy' for a in names]
    for filename in required:
        if sha(source/filename)!=frozen['files'][filename]:raise ValueError('Changed raw input')
    prior_frozen=json.loads((PRIOR/'frozen.json').read_text())
    for filename,key in [('results.csv','results_sha256'),('summary.json','summary_sha256')]:
        if sha(PRIOR/filename)!=prior_frozen[key]:raise ValueError('Changed 0.5 audit reference')
    with (PRIOR/'results.csv').open() as f:
        prior_counts={r['algorithm']:int(r['edges']) for r in csv.DictReader(f)}
    prior_summary=json.loads((PRIOR/'summary.json').read_text())
    if set(prior_counts)!=set(names):raise ValueError('Prior algorithm set differs')
    with np.load(source/'pairs.npz') as z:
        genes=z['genes'].astype(str);src=z['source'];dst=z['target']
    n=len(genes);N=len(src);tfs=np.unique(src)
    assert (src!=dst).all() and len(dst)==N
    write_json(ROOT/'protocol.json',dict(dataset=DATASET,members=names,denominator=m,
        genes=n,candidate_TFs=len(tfs),eligible_directed_pairs=N,
        score_cutoffs=[t/10 for t in CUTOFF_TENTHS],agreement_percentages=AGREEMENT_PCTS,
        required_votes={str(p):vote_requirement(p,m) for p in AGREEMENT_PCTS},
        scaling='Per-method float64 min-max over eligible off-diagonal TF-to-target raw scores; constant vector maps to zero',
        algorithm_edge='1 if normalized score >= cutoff else 0',
        consensus_edge='1 iff sum of algorithm votes >= ceil(agreement_percent * 28 / 100)',
        denominator_policy='All 28 fixed methods at every setting; zero-edge outputs still count in denominator; no member filtering or weighting',
        scope='49 input graphs and structural coverage only; no GCN training, biological labels, accuracy evaluation or default changes',
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PACKAGE,text=True).strip(),
        script_sha256=sha(Path(__file__)),source_frozen_sha256=sha(record/'frozen.json'),
        input_sha256={f:frozen['files'][f] for f in required},
        prior05_summary_sha256=sha(PRIOR/'summary.json'),prior05_results_sha256=sha(PRIOR/'results.csv')))
    (ROOT/'members.txt').write_text('\n'.join(names)+'\n')
    votes=np.zeros((len(CUTOFF_TENTHS),N),dtype=np.uint8)
    method_rows=[]
    for name in names:
        raw=np.asarray(np.load(source/f'raw__{name}.npy',mmap_mode='r'),dtype=np.float64)
        if raw.shape!=(N,) or not np.isfinite(raw).all():raise ValueError('Invalid raw scores')
        lo,hi=float(raw.min()),float(raw.max())
        scaled=np.zeros_like(raw) if hi==lo else (raw-lo)/(hi-lo)
        for ci,t in enumerate(CUTOFF_TENTHS):
            selected=scaled>=t/10
            count=int(selected.sum());votes[ci]+=selected
            method_rows.append(dict(algorithm=name,score_cutoff=t/10,edges=count,fraction=count/N,
                selected_raw_zero=int((selected&(raw==0)).sum()),
                selected_raw_negative=int((selected&(raw<0)).sum())))
            if t==5 and count!=prior_counts[name]:raise ValueError('0.5 cutoff does not reproduce prior audit')
    assert (votes<=m).all()
    assert (votes[1:]<=votes[:-1]).all(), 'Increasing score cutoff cannot increase votes'
    ci=CUTOFF_TENTHS.index(5)
    histogram=np.bincount(votes[ci],minlength=m+1)
    assert histogram.tolist()==[prior_summary['vote_histogram'][str(i)] for i in range(m+1)]
    out=ROOT/'artifacts';out.mkdir(exist_ok=True)
    files={};rows=[];hist_rows=[];matrices={key:[] for key in ['edges','genes_with_incident_edge','tf_with_outgoing']}
    np.savez_compressed(out/'candidate_pairs.npz',genes=genes,source=src,target=dst)
    files['candidate_pairs.npz']=sha(out/'candidate_pairs.npz')
    for ci,t in enumerate(CUTOFF_TENTHS):
        np.save(out/f'votes_score_{t/10:.1f}.npy',votes[ci])
        files[f'votes_score_{t/10:.1f}.npy']=sha(out/f'votes_score_{t/10:.1f}.npy')
        hist=np.bincount(votes[ci],minlength=m+1)
        hist_rows.extend(dict(score_cutoff=t/10,votes=i,edges=int(c)) for i,c in enumerate(hist))
        cells={key:{'score_cutoff':t/10} for key in matrices}
        last=None
        for pct in AGREEMENT_PCTS:
            required_votes=vote_requirement(pct,m)
            mask=votes[ci]>=required_votes
            if last is not None:assert not (mask&~last).any()
            last=mask
            c=coverage(mask,src,dst,n,tfs)
            row=dict(score_cutoff=t/10,agreement_percent=pct,required_votes=required_votes,
                actual_minimum_share=required_votes/m,retained_fraction=c['edges']/N,**c)
            rows.append(row)
            ids=np.flatnonzero(mask)
            filename=f'graph_score_{t/10:.1f}_agreement_{pct}.npz'
            np.savez_compressed(out/filename,genes=genes,selected_pair_ids=ids,
                source=src[ids],target=dst[ids],votes=votes[ci,ids],
                score_cutoff=np.array(t/10),agreement_percent=np.array(pct),
                required_votes=np.array(required_votes),algorithm_count=np.array(m))
            files[filename]=sha(out/filename)
            for key in matrices:cells[key][f'{pct}%']=c[key]
        for key in matrices:matrices[key].append(cells[key])
        print(f'Score cutoff {t/10:.1f}: '+', '.join('{}%={:,}'.format(pct,cells['edges'][str(pct)+'%']) for pct in AGREEMENT_PCTS),flush=True)
    for key,table in matrices.items():
        counts=np.array([[r[f'{pct}%'] for pct in AGREEMENT_PCTS] for r in table])
        assert (counts[1:]<=counts[:-1]).all(), 'Increasing cutoff cannot increase graph coverage'
        assert (counts[:,1:]<=counts[:,:-1]).all(), 'Increasing agreement cannot increase graph coverage'
        write_csv(ROOT/f'{key}_matrix.csv',table)
    write_csv(ROOT/'results.csv',rows)
    write_csv(ROOT/'per_algorithm.csv',method_rows)
    write_csv(ROOT/'vote_histograms.csv',hist_rows)
    center=next(r for r in rows if r['score_cutoff']==.5 and r['agreement_percent']==50)
    summary=dict(dataset=DATASET,algorithms=m,genes=n,candidate_TFs=len(tfs),eligible_pairs=N,
        graphs=len(rows),empty_graphs=sum(r['edges']==0 for r in rows),center_05_50=center,
        maximum_edges=max(r['edges'] for r in rows),minimum_edges=min(r['edges'] for r in rows),
        previous05_audit_exactly_reproduced=True,monotonicity_checks_passed=True,
        methods_admitting_raw_zero=sorted({r['algorithm'] for r in method_rows if r['selected_raw_zero']}),
        methods_admitting_raw_negative=sorted({r['algorithm'] for r in method_rows if r['selected_raw_negative']}),
        seconds=time.monotonic()-started,labels_read=False,models_trained=False)
    write_json(ROOT/'summary.json',summary)
    write_json(ROOT/'frozen.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),
        report_sha256={f.name:sha(f) for f in sorted(ROOT.glob('*.csv'))}|{'summary.json':sha(ROOT/'summary.json')},
        artifacts_sha256=files))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
