"""Descriptive analysis of frozen predictions; no inference, tuning or gold labels."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('plant_pipeline', HERE/'pipeline.py')
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)
base = pipeline.base


def label_rank(row):
    a, b = int(row['descending_min_rank']), int(row['descending_max_rank'])
    return str(a) if a == b else f'{a}–{b}'


def analyze(tissue):
    out = HERE/'artifacts'/tissue
    protocol = base.verify(out)
    manifest = json.loads((out/'combined/manifest.json').read_text())
    assert manifest['protocol_sha256'] == base.sha(out/'protocol.json')
    assert protocol['members'] == manifest['members'] and len(protocol['members']) == 21
    full = out/'combined/filtered_raw_acat.csv.gz'
    assert base.sha(full) == manifest['output_sha256']
    top = pd.read_csv(full, nrows=1000)
    pd.testing.assert_frame_equal(top,pd.read_csv(out/'combined/top1000.csv'))
    assert len(top)==1000 and not top[['source','target']].duplicated().any()
    genes = pd.read_csv(out/'inputs/genes.csv')
    names = genes.gene_id.tolist(); n=len(names); pairs=n*(n-1)
    assert pairs==manifest['ordered_pairs']
    symbols = dict(zip(names,genes.source_symbol))
    def symbol(g):
        value=symbols[g]
        return str(value) if pd.notna(value) and str(value) not in ('N/A','NA','') else g
    positions = {name:i for i,name in enumerate(names)}
    a=top.source.map(positions).to_numpy(); b=top.target.map(positions).to_numpy()
    indices=a*(n-1)+b-(b>a)
    details=[]; runtime=[]; sizes={}; hashes={}
    # Recompute ACAT scores for the frozen top 1000 using all member ranks.
    # Rank every pair before selecting the 1000, never re-rank just this subset.
    from scipy.stats import rankdata
    from corgi.fusion.combine import _rank_pvalues, _cauchy
    combined_t=np.zeros(1000)
    for method in protocol['members']:
        path=out/'tasks'/method/'lists'/f'GRN_{method}.csv'
        record=json.loads((path.parent.parent/'record.json').read_text())
        assert record['status']=='ok' and record['protocol_sha256']==manifest['protocol_sha256']
        digest=base.sha(path)
        assert digest==manifest['member_hashes'][method]==record['output']['sha256']
        symmetric=protocol['methods'][method]['symmetric']
        vector,_=base.read_edges(path,names,symmetric)
        threshold=np.partition(vector,-10)[-10]
        sizes[method]=int(np.count_nonzero((vector>0)&(vector>=threshold)))
        # Independent rankdata check of explicit greater-than/tie-count ranks.
        ranks=pairs+1-rankdata(vector,method='average')
        combined_t += _cauchy(_rank_pvalues(vector)[indices])
        for k,idx in enumerate(indices[:10]):
            score=vector[idx]
            first=1+int(np.count_nonzero(vector>score))
            last=first-1+int(np.count_nonzero(vector==score))
            assert (first+last)/2==ranks[idx]
            details.append(dict(acat_rank=k+1,source=top.iloc[k].source,target=top.iloc[k].target,
                algorithm=method,undirected_method=symmetric,score=float(score),
                descending_min_rank=first,descending_max_rank=last,
                descending_average_rank=(first+last)/2,supports_top10=bool(score>0 and first<=10)))
        hashes[method]=digest
        runtime.append(dict(algorithm=method,wall_seconds=record['wall_seconds'],job_id=record['job_id']))
        print(tissue,method,'verified',flush=True)
    combined_t/=len(protocol['members'])
    positive=combined_t>0
    p=np.empty_like(combined_t)
    p[positive]=np.arctan(1/combined_t[positive])/np.pi
    p[~positive]=.5-np.arctan(combined_t[~positive])/np.pi
    np.testing.assert_allclose(-np.log10(np.maximum(p,1e-300)),top.acat_rank_score,rtol=1e-13,atol=1e-13)
    rows=[]
    for k,r in enumerate(top.head(10).itertuples(),1):
        support=[d for d in details if d['acat_rank']==k and d['supports_top10']]
        rows.append(dict(acat_rank=k,source=r.source,target=r.target,source_symbol=symbol(r.source),
            target_symbol=symbol(r.target),acat_rank_score=r.acat_rank_score,support_count=len(support),
            supporting_algorithms=';'.join(d['algorithm'] for d in support),
            supporting_algorithms_with_ranks='; '.join(f"{d['algorithm']} ({label_rank(d)})" for d in support)))
    summaries={}
    for k in (10,50,1000):
        edges=set(zip(top.source.head(k),top.target.head(k)))
        summaries[str(k)]={'genes':len({g for e in edges for g in e}),
            'reciprocal_directed_edges':sum((b,a) in edges for a,b in edges),
            'unique_unordered_pairs':len({tuple(sorted(e)) for e in edges})}
    dest=HERE/'published'/tissue;dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'top10_algorithm_support.csv',index=False)
    pd.DataFrame(details).to_csv(dest/'top10_algorithm_ranks.csv',index=False)
    pd.DataFrame(runtime).to_csv(dest/'runtime.csv',index=False)
    annotated=top.copy();annotated.insert(0,'rank',range(1,1001));annotated['source_symbol']=top.source.map(symbol);annotated['target_symbol']=top.target.map(symbol)
    annotated.to_csv(dest/'top1000_annotated.csv',index=False)
    summary=dict(tissue=tissue,genes=n,samples=protocol['summary']['observations'],members=protocol['members'],
        top_sets=summaries,top10_support_counts=[r['support_count'] for r in rows],
        top10_sizes_including_boundary_ties=sizes,member_hashes=hashes,
        protocol_sha256=base.sha(out/'protocol.json'),combined_sha256=manifest['output_sha256'],
        generator_sha256=base.sha(Path(__file__)),regulatory_labels_read=False,inference_executed=False,
        support_rule='Positive score and descending minimum rank <= 10, including all boundary ties',
        top1000_acat_scores_reproduced=True,
        files={p.name:base.sha(p) for p in dest.glob('*.csv')})
    base.write_json(dest/'summary.json',summary)
    return rows,details,summary,top


def main():
    results={t:analyze(t) for t in pipeline.TISSUES}
    lines=['# Arabidopsis roots and shoots: frozen prediction analysis','',
      'Support means a positive-scoring edge in each algorithm’s **top 10 ordered pairs**, including all ties at tenth position. A rank range gives the exact positions tied at that score. Undirected algorithms contribute mirrored scores; their support does not establish regulation or direction. No regulatory gold standard was read. Names are from the supplied DEG workbook; missing names retain the AT locus identifier.','']
    for tissue,(rows,details,summary,top) in results.items():
        lines += [f'## {tissue.title()}','',f"All 21 methods completed; {summary['genes']:,} genes, {summary['samples']} samples. Frozen top-1,000 ACAT scores were reproduced from the saved member outputs.",'',
          '| ACAT rank | Edge | ACAT score | Algorithms also ranking it in their top 10 (exact rank) | Count |',
          '|---:|---|---:|---|---:|']
        for r in rows:
            lines.append(f"| {r['acat_rank']} | {r['source_symbol']} → {r['target_symbol']} | {r['acat_rank_score']:.4f} | {r['supporting_algorithms_with_ranks'] or 'None'} | {r['support_count']}/21 |")
        lines += ['', '### Exact ranks across all algorithms','',
                  'Columns refer to the ACAT edge ranks above. Bold indicates top-10 membership.','',
                  '| Algorithm | '+' | '.join(str(i) for i in range(1,11))+' |','|---|'+'---:|'*10]
        lookup={(d['algorithm'],d['acat_rank']):d for d in details}
        for method in summary['members']:
            cells=[]
            for k in range(1,11):
                r=lookup[method,k]; label=label_rank(r);cells.append(f'**{label}**' if r['supports_top10'] else label)
            lines.append('| '+method+' | '+' | '.join(cells)+' |')
        lines += ['',f"[Support CSV]({tissue}/top10_algorithm_support.csv) · [All exact ranks]({tissue}/top10_algorithm_ranks.csv) · [Top 1,000 annotated edges]({tissue}/top1000_annotated.csv) · [Runtime]({tissue}/runtime.csv)",'']
    root=set(zip(results['roots'][3].source,results['roots'][3].target))
    shoot=set(zip(results['shoots'][3].source,results['shoots'][3].target))
    cross={'top1000_shared_ordered_edges':len(root&shoot),'top1000_shared_unordered_pairs':len({tuple(sorted(e)) for e in root}&{tuple(sorted(e)) for e in shoot})}
    base.write_json(HERE/'published/cross_tissue_summary.json',cross)
    lines += ['## Interpretation limits','',
              f"The two top-1,000 lists share {len(root&shoot)} ordered edges. They have different DEG candidate universes; this is descriptive overlap, not a matched accuracy comparison.", '',
              'ACAT scores are uncalibrated rank aggregates. These results measure agreement and expression-derived associations, not recovery of validated regulatory edges. AUPR/AUROC and claims of biological accuracy require separate independent evaluation.','']
    (HERE/'published/RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps({t:r[2]['top10_support_counts'] for t,r in results.items()},indent=2))


if __name__=='__main__':
    main()
