"""Audit cached method compatibility without reading scores, gold or edge contents."""
import csv
import hashlib
import json
from pathlib import Path

from corgi.registry import ALGORITHMS
from corgi.selection import select_for_data

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
records, manifests = [], []
for b in sorted((ROOT / 'benchmarks').iterdir()):
    if not b.name.startswith(('dream4_', 'dream5_')) or not (b / 'meta.json').is_file():
        continue
    metadata = json.loads((b / 'meta.json').read_text())
    lists = ROOT / 'results' / b.name / 'lists'
    names = sorted(p.stem[4:] for p in lists.glob('GRN_*.csv'))
    if not names: continue
    temporal = bool(metadata.get('time_series'))
    known = [n for n in names if n in ALGORITHMS]
    compatible, excluded = select_for_data(known, time_series=temporal)
    usable, cache_excluded = select_for_data(known, time_series=temporal, cache_dir=lists)
    records.append(dict(dataset=b.name, data_type='time_series' if temporal else 'steady_state',
                        cached_methods=len(names), compatible_methods=len(compatible),
                        usable_cached_methods=len(usable),
                        incompatible=';'.join(excluded),
                        legacy_cache=';'.join(n for n in cache_excluded if n not in excluded)))
    manifests.append(dict(dataset=b.name, metadata=metadata,
                          metadata_sha256=hashlib.sha256((b / 'meta.json').read_bytes()).hexdigest(),
                          cached_methods=names, unclassified=sorted(set(names)-set(known)),
                          compatible_methods=compatible, usable_cached_methods=usable,
                          excluded=cache_excluded))
assert len(records) == 18, f'Expected 18 benchmark inventories, found {len(records)}'
with (OUT / 'selection_audit.csv').open('w', newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
    writer.writeheader(); writer.writerows(records)
(OUT / 'selection_manifests.json').write_text(json.dumps(manifests,indent=2)+'\n')
print(json.dumps(records,indent=2))
