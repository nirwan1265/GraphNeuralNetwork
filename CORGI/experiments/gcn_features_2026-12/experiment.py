"""WP2 label-free experiment stages. Biological scoring lives in score.py."""
import argparse
import hashlib
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from corgi.fusion.combine import acat
from corgi.steps import load_reconstructions, save_reconstructions
from corgi.tuning.heldout import (prepare, expand_grid, score_config, collect_results,
                                fit_graph, top_ids, _digest)

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
DATASETS = [f'dream4_{family}_{i}' for family in ('mf100', 'ts10') for i in range(1, 6)] + [
    'dream5_net1_insilico', 'dream5_net3_ecoli', 'dream5_net4_yeast']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def implementation_hash():
    h = hashlib.sha256()
    for path in sorted((PACKAGE / "corgi").rglob("*.py")) + [Path(__file__).resolve()]:
        h.update(str(path.relative_to(PACKAGE)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n')


def locations(dataset):
    if dataset not in DATASETS:
        raise ValueError('Dataset is not in the fixed experiment protocol')
    return ROOT / 'artifacts' / dataset, ROOT / 'records' / dataset


def snapshot(dataset):
    work, record = locations(dataset)
    if (record / 'inputs.json').exists():
        raise RuntimeError('Snapshot already exists; do not silently overwrite frozen inputs')
    raw = PACKAGE / 'results' / dataset / 'lists'
    current = PACKAGE / 'results' / dataset / 'gcn'
    names_raw = {p.stem[4:] for p in raw.glob('GRN_*.csv')}
    names_gcn = {p.stem for p in current.glob('*.npz')}
    names = sorted(names_raw & names_gcn)
    if len(names) < 2:
        raise ValueError('Fewer than two matched algorithms')
    files = {}
    def copy(src, rel):
        dst = work / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        before = src.stat()
        shutil.copyfile(src, dst)
        after = src.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f'Input changed while snapshotting: {src}')
        if dst.suffix == '.npz':
            with np.load(dst, allow_pickle=False) as z:
                _ = z['values']  # fail on an unfinished or corrupt cached reconstruction
        files[rel] = sha(dst)
    for name in names:
        copy(raw / f'GRN_{name}.csv', f'lists/GRN_{name}.csv')
        copy(current / f'{name}.npz', f'current/{name}.npz')
    bench = PACKAGE / 'benchmarks' / dataset
    copy(bench / 'expression.csv', 'expression.csv')
    if (bench / 'regulators.txt').exists():
        copy(bench / 'regulators.txt', 'regulators.txt')
    write_json(record / 'inputs.json', dict(dataset=dataset, members=names, files=files,
                dropped_raw=sorted(names_raw-names_gcn), dropped_current=sorted(names_gcn-names_raw)))
    (record / 'members.txt').write_text('\n'.join(names)+'\n')


def prepare_dataset(dataset, reuse_snapshot=False):
    work, record = locations(dataset)
    if reuse_snapshot:
        if list((record/'tasks').glob('task_*.json')) or (record/'selection.json').exists():
            raise ValueError('Cannot refresh preparation after model scoring has begun')
        manifest = json.loads((record/'inputs.json').read_text())
        for rel, digest in manifest['files'].items():
            if sha(work/rel) != digest:
                raise ValueError(f'Frozen input changed: {rel}')
    else:
        snapshot(dataset)
    expression = pd.read_csv(work/'expression.csv', index_col=0)
    genes = expression.index.astype(str).tolist()
    regulators = ((work/'regulators.txt').read_text().splitlines()
                  if (work/'regulators.txt').exists() else None)
    grid = dict(feature_mode=['identity','expression','expression+identity'],
                keep_weights=[False,True], normalization=['symmetric','random-walk'],
                top_x=[.02,.05,.10,.20], epochs=[300])
    if len(genes) > 1000:
        del grid['top_x']; grid['degree'] = [.4,1,2,4]
    configs = expand_grid(grid)
    target = dict(target_degree=2) if len(genes)>1000 else dict(target_top_x=.1)
    start = time.monotonic()
    p = prepare(work/'lists', genes, configs, regulators, masks=3, seed=0, **target)
    X = expression.to_numpy()
    report = dict(protocol='WP2 fixed 48-way grid; no biological labels',
                  implementation_sha256=implementation_hash(),
                  input_sha256=p['input_sha256'], genes_sha256=_digest(np.asarray(genes,dtype='U')),
                  expression_sha256=_digest(X), expression_columns=X.shape[1],
                  configs=configs, masks=3, seed=0, target=p['target'], n_genes=len(genes),
                  heldout_reference=p['heldout_reference'])
    write_json(record/'protocol.json', report)
    write_json(record/'grid.json', grid)
    with open(work/'prepared.pkl','wb') as f:
        pickle.dump(dict(prepared=p, expression=X, regulators=regulators, report=report),f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    with open(work/'final_inputs.pkl','wb') as f:
        pickle.dump(dict(prepared={**p, 'panels': []}, expression=X, regulators=regulators, report=report),
                    f, protocol=pickle.HIGHEST_PROTOCOL)
    write_json(record/'preparation.json', dict(seconds=time.monotonic()-start,
                   final_sha256=sha(work/'final_inputs.pkl'),
                   prepared_sha256=sha(work/'prepared.pkl'), members=len(p['vectors']),
                   eligible_panels=sum('skipped' not in x for x in p['panels'])))


def load_prepared(dataset, final=False):
    work, record = locations(dataset)
    # This pickle is created locally by prepare_dataset from frozen inputs.
    filename = 'final_inputs.pkl' if final else 'prepared.pkl'
    expected = json.loads((record/'preparation.json').read_text())['final_sha256' if final else 'prepared_sha256']
    if sha(work/filename) != expected:
        raise ValueError('Prepared input cache changed')
    with open(work/filename,'rb') as f:
        state = pickle.load(f)
    if state["report"]["implementation_sha256"] != implementation_hash():
        raise ValueError("Implementation changed after preparation; restart experiment inputs explicitly")
    return state


def grid_task(dataset, index):
    work, record = locations(dataset)
    state = load_prepared(dataset); p = state['prepared']
    result = score_config(p, p['configs'][index], state['expression'])
    result['config_index'] = index
    write_json(record/'tasks'/f'task_{index:02d}.json', {**state['report'], 'results':[result]})
    print(json.dumps({k:result[k] for k in ('config_index','cross_score','heldout_score','seconds')}),flush=True)


def select(dataset):
    _, record = locations(dataset)
    report = collect_results(sorted((record/'tasks').glob('task_*.json')))
    write_json(record/'selection.json',report)
    pd.DataFrame([{**r['config'], **{k:r[k] for k in
        ('config_index','cross_score','heldout_score','seconds')}} for r in report['results']]
        ).to_csv(record/'tuning.csv',index=False)
    print(report['selected'],flush=True)


def fit_task(dataset, index):
    work, record = locations(dataset)
    state = load_prepared(dataset, final=True); p = state['prepared']
    p['panels'] = []  # final fits use the full algorithm graph, not validation panels
    selected = json.loads((record/'selection.json').read_text())['selected']
    names = sorted(p['vectors'])
    mode, name = ('control','selected')[index//len(names)], names[index%len(names)]
    config = ({'degree':2} if p['n']>1000 else {'top_x':.1}) if mode=='control' else selected['config']
    values = p['vectors'][name]
    ids = top_ids(values,p['n'],config)
    start = time.monotonic(); total = None
    for seed in (0,1,2):
        M = fit_graph(p,values,ids,config,seed,expression=state['expression'])
        if total is None: total=M
        else: total+=M
    total /= 3
    save_reconstructions({name:pd.DataFrame(total,index=p['genes'],columns=p['genes'])},
        work/mode/f'{name}.npz',regulators=state['regulators'],
        meta={'tuning':selected,'config':config,'seeds':[0,1,2], 'mode':mode})
    write_json(record/'fits'/f'{mode}_{name}.json',dict(algorithm=name,mode=mode,config=config,
        seeds=[0,1,2],seconds=time.monotonic()-start,sha256=sha(work/mode/f'{name}.npz')))


def freeze(dataset):
    work, record = locations(dataset)
    state=load_prepared(dataset, final=True); p=state['prepared']; names=sorted(p['vectors'])
    vectors={'raw':p['vectors']}
    for mode in ('current','control','selected'):
        vectors[mode]={}
        for name in names:
            recs=load_reconstructions(work/mode/f'{name}.npz')
            matched=[v for k,v in recs.items() if k.split(' [')[0]==name]
            if len(matched)!=1:
                raise ValueError(f'{mode}/{name}: expected exactly one matching matrix')
            M=matched[0].reindex(index=p['genes'],columns=p['genes']).to_numpy()
            v=M[p['src'],p['dst']]
            if not p['directed']: v=np.maximum(v,M[p['dst'],p['src']])
            vectors[mode][name]=v
    out=work/'predictions'; out.mkdir(exist_ok=True)
    files={}
    def save(key,v):
        if not np.isfinite(v).all(): raise ValueError(f'Non-finite predictions: {key}')
        path=out/f'{key}.npy'; np.save(path,v); files[path.name]=sha(path)
    for mode,members in vectors.items():
        for name,v in members.items(): save(f'{mode}__{name}',v)
        save(f'acat__{mode}',acat(list(members.values())))
        if mode!='raw':
            save(f'acat__raw_plus_{mode}',acat(list(vectors['raw'].values())+list(members.values())))
    np.savez(out/'pairs.npz',genes=np.asarray(p['genes']),source=p['src'],target=p['dst'])
    files['pairs.npz']=sha(out/'pairs.npz')
    write_json(record/'frozen.json',dict(dataset=dataset,members=names,directed=p['directed'],
               files=files,selection_sha256=sha(record/'selection.json')))
    print(f'Frozen {dataset}: {len(files)-1} prediction vectors',flush=True)


def seal():
    files={}
    for d in DATASETS:
        _,record=locations(d)
        files[d]=sha(record/'frozen.json')  # fail if any planned dataset is unfinished
    write_json(ROOT/'FROZEN_ALL.json',files)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','refresh','grid','select','fit','freeze','seal'])
    parser.add_argument('dataset',nargs='?'); parser.add_argument('--index',type=int)
    a=parser.parse_args(); torch.set_num_threads(1)
    if a.stage=='seal': seal()
    elif a.stage in ('grid','fit'): globals()[a.stage+'_task'](a.dataset,a.index)
    elif a.stage in ('prepare','refresh'): prepare_dataset(a.dataset, reuse_snapshot=a.stage=='refresh')
    else: globals()[a.stage](a.dataset)
