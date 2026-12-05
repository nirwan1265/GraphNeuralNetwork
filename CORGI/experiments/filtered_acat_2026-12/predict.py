"""Fix the input-only filter, recompute ACAT, then seal all thirteen datasets."""
import gc
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
from common import ROOT, PACKAGE, WP2, DATASETS, sha, write_json, source_files, verify_protocol, verify_inputs
sys.path.insert(0, str(PACKAGE))
from corgi.fusion.combine import acat
from corgi.selection import select_for_data


def plan():
    if (ROOT / 'protocol.json').exists(): raise RuntimeError('Protocol already exists')
    old_seal = json.loads((WP2 / 'FROZEN_ALL.json').read_text())
    assert set(old_seal) == set(DATASETS)
    inputs = {}
    for d in DATASETS:
        manifest = WP2 / 'records' / d / 'frozen.json'
        assert sha(manifest) == old_seal[d], d
        old = json.loads(manifest.read_text())
        meta = PACKAGE / 'benchmarks' / d / 'meta.json'
        temporal = bool(json.loads(meta.read_text()).get('time_series'))
        assert temporal == d.startswith('dream4_ts10_'), d
        members = old['members']
        assert members == sorted(members) and len(members) == len(set(members))
        kept, excluded = select_for_data(members, time_series=temporal)
        # These vectors are the original WP2 snapshot, predating the corrected
        # ordered-trajectory wrapper. A marker on a newer live cache cannot
        # retroactively validate this frozen LEAP vector.
        if 'LEAP' in kept:
            kept.remove('LEAP')
            excluded['LEAP'] = 'frozen legacy LEAP output predates ordered-trajectory input contract'
        assert len(kept) >= 2
        filenames = [f'raw__{a}.npy' for a in members] + ['pairs.npz', 'acat__raw.npy', 'acat__raw_plus_current.npy']
        inputs[d] = dict(original_members=members, kept=kept, excluded=excluded,
                         time_series=temporal, directed=bool(old['directed']),
                         freeze_sha256=sha(manifest), metadata_sha256=sha(meta),
                         files={name: old['files'][name] for name in filenames})
    write_json(ROOT / 'protocol.json', dict(
        datasets=DATASETS, created_utc=datetime.now(timezone.utc).isoformat(),
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PACKAGE,text=True).strip(),
        source_hashes={str(p.relative_to(PACKAGE)): sha(p) for p in source_files()},
        original_seal_sha256=sha(WP2 / 'FROZEN_ALL.json'), inputs=inputs,
        rule='Existing input-compatibility policy only; exclude unvalidated frozen LEAP caches; no inference, retraining, thresholds, weighting changes or tuning',
        predictions='Equal-weight package ACAT over the retained original raw vectors. Recomputed unfiltered baseline must be bit-identical before scoring.',
        evaluation='All 13 predictions sealed before the first gold read. Original candidate pairs and DREAM4 undirected / DREAM5 labelled directed scoring unchanged.',
        rank_rule='Descending unrounded average precision; average ranks for exact AUPR ties, shared integer position for tied sums; no mean-rank reporting',
        leaderboards={
            'primary':'Intersection of eligible individuals across all 13 plus filtered raw ACAT, original raw ACAT, and historical GCN+ACAT; all competitors ranked together on each dataset',
            'fixed_reference':'Original 26-individual intersection plus historical GCN+ACAT; insert either original or filtered raw ACAT one at a time, preserving original 28-entry denominator. Legacy LEAP retained as reference only.',
            'per_dataset':'Each ACAT version ranked separately against the same original individual methods, including legacy references, so the denominator is fixed between versions'},
        status='Previously examined development benchmarks; fixed input-based correction, not a blind validation set'))


def run():
    if not (ROOT / 'protocol.json').exists(): plan()
    p = verify_protocol()
    if (ROOT / 'FROZEN_ALL.json').exists(): raise RuntimeError('Already frozen; refusing to overwrite')
    seal = {}
    for d in DATASETS:
        start = time.monotonic()
        source = verify_inputs(d, p); entry = p['inputs'][d]
        out = ROOT / 'artifacts' / d; out.mkdir(parents=True, exist_ok=True)
        rec = ROOT / 'records' / d; rec.mkdir(parents=True, exist_ok=True)
        if (rec / 'frozen.json').exists(): raise RuntimeError(f'{d} already frozen')
        raw = {a: np.load(source / f'raw__{a}.npy', mmap_mode='r') for a in entry['original_members']}
        with np.load(source / 'pairs.npz') as z:
            n = len(z['genes']); i = z['source']; j = z['target']
            assert np.all(i != j) and np.all(np.diff(i * n + j) > 0)
            if not entry['directed']: assert np.all(i < j)
            count = len(i)
        for a, v in raw.items(): assert v.shape == (count,) and np.isfinite(v).all(), (d, a)
        old = np.load(source / 'acat__raw.npy', mmap_mode='r')
        reproduced = acat(list(raw.values()))
        assert np.array_equal(reproduced, old), f'Original raw ACAT does not reproduce bit-for-bit: {d}'
        filtered = acat([raw[a] for a in entry['kept']])
        assert filtered.shape == (count,) and np.isfinite(filtered).all()
        np.save(out / 'filtered_raw_acat.npy', filtered)
        for src, target in [('acat__raw.npy','original_raw_acat.npy'),
                            ('acat__raw_plus_current.npy','historical_gcn_acat.npy'),('pairs.npz','pairs.npz')]:
            shutil.copyfile(source / src, out / target)
        for title, names in [('original',entry['original_members']),('filtered',entry['kept'])]:
            (rec / f'{title}.members.txt').write_text('\n'.join(names)+'\n')
        write_json(rec / 'frozen.json', dict(dataset=d, members=entry['kept'],
            original_members=entry['original_members'], excluded=entry['excluded'],
            directed=entry['directed'], candidates=count, original_baseline_bit_identical=True,
            protocol_sha256=sha(ROOT/'protocol.json'),
            files={name:sha(out/name) for name in ['filtered_raw_acat.npy','original_raw_acat.npy','historical_gcn_acat.npy','pairs.npz']},
            seconds=time.monotonic()-start))
        seal[d] = sha(rec / 'frozen.json')
        print(f"{d}: {len(raw)} -> {len(entry['kept'])} members; original baseline exact; frozen in {time.monotonic()-start:.1f}s", flush=True)
        del raw, reproduced, old, filtered; gc.collect()
    write_json(ROOT / 'FROZEN_ALL.json', seal)
    print('ALL 13 DATASETS FROZEN. No biological labels or performance tables read.', flush=True)


if __name__ == '__main__': run()
