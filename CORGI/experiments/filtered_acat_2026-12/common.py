"""Frozen input/protocol verification; never reads biological labels or scores."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
WP2 = ROOT.parent / 'gcn_features_2026-12'
DATASETS = [f'dream4_{family}_{i}' for family in ('mf100', 'ts10') for i in range(1, 6)] + [
    'dream5_net1_insilico', 'dream5_net3_ecoli', 'dream5_net4_yeast']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def source_files():
    return [ROOT / n for n in ('common.py', 'predict.py', 'score.py')] + [
        PACKAGE / 'corgi/selection.py', PACKAGE / 'corgi/registry.py',
        PACKAGE / 'corgi/inference/native/specs.py', PACKAGE / 'corgi/fusion/combine.py',
        PACKAGE / 'hpc/score_benchmarks.py']


def verify_protocol():
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    assert protocol['datasets'] == DATASETS
    for name, digest in protocol['source_hashes'].items():
        assert sha(PACKAGE / name) == digest, f'Changed source: {name}'
    assert sha(WP2 / 'FROZEN_ALL.json') == protocol['original_seal_sha256']
    return protocol


def verify_inputs(d, protocol):
    entry = protocol['inputs'][d]
    record = WP2 / 'records' / d / 'frozen.json'
    assert sha(record) == entry['freeze_sha256'], d
    assert sha(PACKAGE / 'benchmarks' / d / 'meta.json') == entry['metadata_sha256'], d
    work = WP2 / 'artifacts' / d / 'predictions'
    for name, digest in entry['files'].items():
        assert sha(work / name) == digest, f'Changed frozen input: {d}/{name}'
    return work


def verify_all():
    protocol = verify_protocol()
    seal = json.loads((ROOT / 'FROZEN_ALL.json').read_text())
    assert set(seal) == set(DATASETS), 'Incomplete thirteen-dataset freeze'
    for d in DATASETS:
        verify_inputs(d, protocol)
        record = ROOT / 'records' / d / 'frozen.json'
        assert sha(record) == seal[d], d
        frozen = json.loads(record.read_text())
        assert frozen['protocol_sha256'] == sha(ROOT / 'protocol.json'), d
        assert frozen['members'] == protocol['inputs'][d]['kept'], d
        for name, digest in frozen['files'].items():
            assert sha(ROOT / 'artifacts' / d / name) == digest, f'Changed prediction: {d}/{name}'
    return protocol
