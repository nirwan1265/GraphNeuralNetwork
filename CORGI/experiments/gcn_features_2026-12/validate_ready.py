"""Validate completed scientific outputs despite scheduler cleanup failures."""
import argparse
import json
from pathlib import Path
from experiment import ROOT, locations, sha
from corgi.tuning.heldout import collect_results


def validate(dataset, stage):
    work, record = locations(dataset)
    if stage in ('select', 'fit', 'fitall', 'fitbatch'):
        reports = sorted((record/'tasks').glob('task_*.json'))
        result = collect_results(reports)  # exact grid, input hashes, finite scores
        for item in result['results']:
            index = item['config_index']
            status = ROOT/'logs'/dataset/f'grid_{index}.exit'
            if not status.exists() or status.read_text().strip() != '0':
                raise ValueError(f'Grid script did not exit successfully: {index}')
            if item['config'] != result['configs'][index]:
                raise ValueError(f'Configuration mismatch: {index}')
        if stage != 'select':
            chosen = json.loads((record/'selection.json').read_text())['selected']
            if chosen != result['selected']:
                raise ValueError('Selection differs from complete label-free reports')
    elif stage == 'freeze':
        names = json.loads((record/'inputs.json').read_text())['members']
        for mode in ('control', 'selected'):
            for name in names:
                report = json.loads((record/'fits'/f'{mode}_{name}.json').read_text())
                if sha(work/mode/f'{name}.npz') != report['sha256']:
                    raise ValueError(f'Incomplete or changed final fit: {mode}/{name}')
                if report['seeds'] != [0,1,2]:
                    raise ValueError('Unexpected final-fit seed ensemble')
    else:
        raise ValueError(f'Unsupported guarded stage: {stage}')
    print(f'Validated {dataset}: ready for {stage}', flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('dataset'); p.add_argument('stage')
    a=p.parse_args(); validate(a.dataset,a.stage)
