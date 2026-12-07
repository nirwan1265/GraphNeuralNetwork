"""Family-balanced ACAT on frozen DREAM scores. This module never loads gold."""
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
sys.path.insert(0, str(PACKAGE))
from corgi.fusion.combine import acat


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


baseline = module('filtered_inputs', ROOT.parent / 'filtered_acat_2026-12/common.py')
methods = module('weighted_methods', ROOT.parent / 'consensus_acat_pilot_2026-12/methods.py')
sha, write_json = baseline.sha, baseline.write_json
OLD, NEW = 'Filtered raw ACAT', 'Family-weighted ACAT'


def member_weights(members, families):
    if not members or len(set(members)) != len(members):
        raise ValueError('Nonempty unique members required')
    mapping = {}
    for family, names in families.items():
        for name in names:
            if name in mapping:
                raise ValueError(f'Duplicate family assignment: {name}')
            mapping[name] = family
    unknown = set(members) - set(mapping)
    if unknown:
        raise ValueError(f'Unclassified algorithms: {sorted(unknown)}')
    counts = Counter(mapping[a] for a in members)
    return [dict(algorithm=a, family=mapping[a], family_members=counts[mapping[a]],
                 input_weight=1 / counts[mapping[a]],
                 normalized_weight=1 / (len(counts) * counts[mapping[a]])) for a in members]


def sources():
    return [ROOT / p for p in ('predict.py', 'score.py', 'families.json')] + [
        Path(baseline.__file__), Path(methods.__file__),
        baseline.ROOT / 'score.py', PACKAGE / 'corgi/fusion/combine.py',
        PACKAGE / 'hpc/score_benchmarks.py']


def plan():
    original = baseline.verify_protocol()
    families = json.loads((ROOT / 'families.json').read_text())
    protocol = dict(datasets=original['datasets'], created_unix=time.time(),
        baseline_protocol_sha256=sha(baseline.ROOT / 'protocol.json'),
        baseline_seal_sha256=sha(baseline.ROOT / 'FROZEN_ALL.json'),
        source_hashes={str(p.relative_to(PACKAGE)): sha(p) for p in sources()},
        rule='Each represented family has input weight 1; each active member has weight 1/n_family.',
        families=families, gold_used_for_weights=False, tuning=False,
        inputs={d: dict(members=original['inputs'][d]['kept'],
                        directed=original['inputs'][d]['directed'],
                        weights=member_weights(original['inputs'][d]['kept'], families))
                for d in original['datasets']})
    if (ROOT / 'protocol.json').exists():
        existing = json.loads((ROOT / 'protocol.json').read_text())
        protocol['created_unix'] = existing['created_unix']
        if existing != protocol:
            raise RuntimeError('Existing protocol differs; refusing to change the frozen design')
    else:
        write_json(ROOT / 'protocol.json', protocol)
    return protocol, original


def verify_design():
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    original = baseline.verify_protocol()
    assert protocol['datasets'] == original['datasets']
    assert sha(baseline.ROOT / 'protocol.json') == protocol['baseline_protocol_sha256']
    assert sha(baseline.ROOT / 'FROZEN_ALL.json') == protocol['baseline_seal_sha256']
    for name, digest in protocol['source_hashes'].items():
        assert sha(PACKAGE / name) == digest, f'Changed source: {name}'
    for d, entry in protocol['inputs'].items():
        assert entry['members'] == original['inputs'][d]['kept']
        assert entry['weights'] == member_weights(entry['members'], protocol['families'])
    return protocol, original


def verify_record(d):
    record = ROOT / 'records' / d / 'frozen.json'
    frozen = json.loads(record.read_text())
    assert frozen['protocol_sha256'] == sha(ROOT / 'protocol.json'), d
    for name, digest in frozen['files'].items():
        assert sha(ROOT / 'artifacts' / d / name) == digest, f'Changed output: {d}/{name}'
    assert sha(ROOT / 'records' / d / 'members.csv') == frozen['members_sha256']
    return record


def verify_all():
    protocol, original = verify_design()
    seal = json.loads((ROOT / 'FROZEN_ALL.json').read_text())
    assert set(seal['records']) == set(protocol['datasets'])
    assert seal['protocol_sha256'] == sha(ROOT / 'protocol.json')
    for d in protocol['datasets']:
        baseline.verify_inputs(d, original)
        assert sha(verify_record(d)) == seal['records'][d], d
    return protocol


def main():
    if (ROOT / 'FROZEN_ALL.json').exists():
        verify_all()
        print('Existing sealed predictions verified; no recomputation.', flush=True)
        return
    protocol, original = plan()  # Written before predictions, never reads evaluation tables.
    baseline_seal = json.loads((baseline.ROOT / 'FROZEN_ALL.json').read_text())
    for d in protocol['datasets']:
        if (ROOT / 'records' / d / 'frozen.json').exists():
            verify_record(d)
            continue
        start = time.monotonic()
        work = baseline.verify_inputs(d, original)
        entry = protocol['inputs'][d]
        record = baseline.ROOT / 'records' / d / 'frozen.json'
        assert sha(record) == baseline_seal[d]
        frozen = json.loads(record.read_text())
        assert frozen['protocol_sha256'] == protocol['baseline_protocol_sha256']
        assert frozen['members'] == entry['members']
        oldpath = baseline.ROOT / 'artifacts' / d / 'filtered_raw_acat.npy'
        assert sha(oldpath) == frozen['files']['filtered_raw_acat.npy']
        arrays = [np.load(work / f'raw__{a}.npy', mmap_mode='r') for a in entry['members']]
        equal = acat(arrays)
        assert np.array_equal(equal, np.load(oldpath, mmap_mode='r')), f'Baseline mismatch: {d}'
        weighted = methods.weighted_acat(arrays, [w['input_weight'] for w in entry['weights']])
        assert weighted.shape == equal.shape and np.isfinite(weighted).all()
        out = ROOT / 'artifacts' / d
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / 'equal_acat.npy', equal)
        np.save(out / 'family_acat.npy', weighted)
        members = ROOT / 'records' / d / 'members.csv'
        members.parent.mkdir(parents=True, exist_ok=True)
        with members.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(entry['weights'][0]))
            writer.writeheader()
            writer.writerows(entry['weights'])
        write_json(members.parent / 'frozen.json', dict(
            protocol_sha256=sha(ROOT / 'protocol.json'), members_sha256=sha(members),
            files={p.name: sha(p) for p in out.glob('*.npy')},
            baseline_bit_identical=True, pairs_sha256=sha(work / 'pairs.npz'),
            wall_seconds=time.monotonic() - start, frozen_unix=time.time()))
        print(f'{d}: {len(arrays)} members, {len(set(w["family"] for w in entry["weights"]))} families; baseline identical; {time.monotonic()-start:.1f}s', flush=True)
        del arrays, equal, weighted
    write_json(ROOT / 'FROZEN_ALL.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'),
        frozen_unix=time.time(), records={d: sha(verify_record(d)) for d in protocol['datasets']}))
    print('All 13 predictions frozen. No gold read.', flush=True)


if __name__ == '__main__':
    main()
