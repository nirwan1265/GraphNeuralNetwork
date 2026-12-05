"""Label-free E. coli input-graph audit: min-max normalization, binary cutoff 0.5."""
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
DATASET='dream5_net3_ecoli'
CUTOFF=.5


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n')


def cutoff_mask(values):
    v=np.asarray(values,dtype=np.float64)
    if v.ndim!=1 or not len(v) or not np.isfinite(v).all():
        raise ValueError('Finite nonempty candidate-pair score vector required')
    lo,hi=float(v.min()),float(v.max())
    # A constant vector supplies no ranking; map it to all-zero normalized scores.
    scaled=np.zeros_like(v) if hi==lo else (v-lo)/(hi-lo)
    return scaled>=CUTOFF,lo,hi


def coverage(mask,src,dst,n,tfs):
    out=np.bincount(src[mask],minlength=n)
    inc=np.bincount(dst[mask],minlength=n)
    return dict(edges=int(mask.sum()),tf_with_outgoing=int((out[tfs]>0).sum()),
        targets_with_incoming=int((inc>0).sum()),genes_with_incident_edge=int(((out+inc)>0).sum()),
        isolated_genes=int(((out+inc)==0).sum()),max_tf_outdegree=int(out.max()),
        median_tf_outdegree=float(np.median(out[tfs])))


def main():
    started=time.monotonic()
    if (ROOT/'protocol.json').exists():raise ValueError('Existing audit; refusing silent overwrite')
    # Boundary and affine-invariance checks on constructed values, not benchmark labels.
    np.testing.assert_array_equal(cutoff_mask([2,4,6])[0],[False,True,True])
    np.testing.assert_array_equal(cutoff_mask([12,24,36])[0],cutoff_mask([2,4,6])[0])
    assert not cutoff_mask([5,5,5])[0].any()
    source=WP2/'artifacts'/DATASET/'predictions'
    record=WP2/'records'/DATASET
    old_seal=json.loads((WP2/'FROZEN_ALL.json').read_text())
    assert sha(record/'frozen.json')==old_seal[DATASET]
    frozen=json.loads((record/'frozen.json').read_text())
    assert frozen['directed']
    names=sorted(frozen['members'])
    required=['pairs.npz']+[f'raw__{name}.npy' for name in names]
    for filename in required:
        if sha(source/filename)!=frozen['files'][filename]:raise ValueError('Changed frozen input')
    with np.load(source/'pairs.npz') as z:
        genes=z['genes'].astype(str);src=z['source'];dst=z['target']
    n=len(genes);tfs=np.unique(src);N=len(src)
    assert len(dst)==N and (src!=dst).all()
    write_json(ROOT/'protocol.json',dict(dataset=DATASET,members=names,genes=n,
        candidate_TFs=len(tfs),eligible_directed_pairs=N,cutoff=CUTOFF,
        scaling='Float64 min-max over all eligible off-diagonal TF-to-target pairs per method; constant vector maps to zeros',
        selection='Binary 1 if normalized score >= 0.5; no post-cutoff ranking or edge budget',
        zero_policy='No silent exclusion: separately report raw-zero/negative pairs admitted by the literal rule',
        comparison='Existing degree=2 budget round(n*2/2), positive raw scores only, candidate-index tie-break',
        scope='Input counts and coverage only; no gold-standard reads, GCN training, accuracy scoring or default change',
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PACKAGE,text=True).strip(),
        audit_source_sha256=sha(Path(__file__)),source_frozen_sha256=sha(record/'frozen.json'),
        input_sha256={name:frozen['files'][name] for name in required}))
    (ROOT/'members.txt').write_text('\n'.join(names)+'\n')
    out=ROOT/'artifacts';out.mkdir(exist_ok=True)
    rows=[];votes=np.zeros(N,dtype=np.uint16);files={}
    for name in names:
        v=np.load(source/f'raw__{name}.npy',mmap_mode='r')
        mask,lo,hi=cutoff_mask(v)
        valid=np.flatnonzero(v>0)
        k=min(len(valid),int(round(2*n/2)))
        ids=valid[np.lexsort((valid,-v[valid]))[:k]]
        control=np.zeros(N,dtype=bool);control[ids]=True
        current=coverage(mask,src,dst,n,tfs);baseline=coverage(control,src,dst,n,tfs)
        row=dict(algorithm=name,raw_min=lo,raw_max=hi,constant_scores=hi==lo,
                 raw_cutoff_midpoint=None if hi==lo else lo+.5*(hi-lo),
                 positive_raw_pairs=int((v>0).sum()),zero_raw_pairs=int((v==0).sum()),
                 negative_raw_pairs=int((v<0).sum()),eligible_pairs=N,
                 retained_fraction=current['edges']/N,
                 selected_raw_zero=int((mask&(v==0)).sum()),
                 selected_raw_negative=int((mask&(v<0)).sum()),**current)
        row.update({f'degree2_{key}':val for key,val in baseline.items()})
        row['edge_count_ratio_vs_degree2']=current['edges']/k if k else None
        row['overlap_with_degree2']=int((mask&control).sum())
        row.update({f'raw_quantile_{q:g}':float(np.quantile(v,q)) for q in [.25,.5,.75,.9,.99]})
        rows.append(row);votes+=mask
        path=out/f'{name}.npz'
        np.savez_compressed(path,selected_pair_ids=np.flatnonzero(mask))
        files[path.name]=sha(path)
        print(f"{name}: {current['edges']:,} edges ({100*row['retained_fraction']:.4f}%), {current['isolated_genes']} isolated genes",flush=True)
    with (ROOT/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    counts=np.array([r['edges'] for r in rows]);fractions=counts/N
    summary=dict(dataset=DATASET,algorithms=len(names),genes=n,candidate_TFs=len(tfs),eligible_pairs=N,
        cutoff=CUTOFF,min_edges=int(counts.min()),median_edges=float(np.median(counts)),max_edges=int(counts.max()),
        min_fraction=float(fractions.min()),median_fraction=float(np.median(fractions)),max_fraction=float(fractions.max()),
        zero_edge_algorithms=[r['algorithm'] for r in rows if r['edges']==0],
        more_than_degree2=sum(r['edges']>r['degree2_edges'] for r in rows),
        fewer_than_degree2=sum(r['edges']<r['degree2_edges'] for r in rows),
        methods_admitting_zero_scores=[r['algorithm'] for r in rows if r['selected_raw_zero']],
        methods_admitting_negative_scores=[r['algorithm'] for r in rows if r['selected_raw_negative']],
        union=coverage(votes>0,src,dst,n,tfs),
        vote_histogram={str(i):int(c) for i,c in enumerate(np.bincount(votes,minlength=len(names)+1))},
        seconds=time.monotonic()-started,labels_read=False,models_trained=False)
    write_json(ROOT/'summary.json',summary)
    write_json(ROOT/'frozen.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),
        results_sha256=sha(ROOT/'results.csv'),summary_sha256=sha(ROOT/'summary.json'),binary_selections_sha256=files))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
