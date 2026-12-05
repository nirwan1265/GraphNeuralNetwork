"""Submit explicit WP2 stages; biological scoring is never submitted here."""
import argparse
import json
import subprocess
import time
from pathlib import Path

from experiment import ROOT, PACKAGE, DATASETS, locations


def dependency_if_pending(record):
    status = ROOT/'logs'/record['dataset']/f"{record['stage']}_single.exit"
    if status.exists() and status.stat().st_mtime >= record.get('submitted_at', 0):
        if status.read_text().strip() != '0':
            raise RuntimeError(f"Failed prerequisite: {record}")
        return None  # completed jobs may already be absent from Slurm's live cache
    return record['job_id']


def latest_preparation(dataset):
    prior = [json.loads(line) for line in (ROOT/'submissions.jsonl').read_text().splitlines()]
    record = next(r for r in reversed(prior)
                  if r['dataset'] == dataset and r['stage'] in ('prepare', 'refresh'))
    return dependency_if_pending(record)


def submit(stage, dataset, array=None, dependency=None):
    large=dataset.startswith('dream5_')
    memory='32G' if large and stage not in ('select',) else '4G'
    minutes=30 if large else 10
    if stage=='select': minutes=5
    if stage=='fitall': minutes=30
    logs=ROOT/'logs'/dataset; logs.mkdir(parents=True,exist_ok=True)
    cmd=['sbatch','--parsable','-p','compute','-A','maize_cpu', '--cpus-per-task=1',
         f'--mem={memory}',f'--time=00:{minutes:02d}:00',
         f'--output={logs}/{stage}_%A_%a.log']
    if array is not None: cmd.append(f'--array={array}%8')
    dependency_kind = 'afterany' if stage in ('select','fit','fitall','fitbatch','freeze') else 'afterok'
    if dependency is not None: cmd.append(f'--dependency={dependency_kind}:{dependency}')
    cmd += [str(ROOT/'run.sbatch'),stage,dataset]
    answer=subprocess.check_output(cmd,cwd=PACKAGE,text=True).strip()
    job=answer.split(';')[0]
    if not job.isdigit(): raise RuntimeError(f'Unexpected sbatch response: {answer}')
    item=dict(dataset=dataset,stage=stage,job_id=job,array=array,dependency=dependency,
              memory=memory,cpus_per_task=1,time_limit_minutes=minutes,submitted_at=time.time(),dependency_kind=dependency_kind)
    with open(ROOT/'submissions.jsonl','a') as f: f.write(json.dumps(item)+'\n')
    print(json.dumps(item),flush=True)
    return job


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['prepare','refresh','pilot','pipeline'])
    p.add_argument('datasets',nargs='*'); a=p.parse_args()
    for d in a.datasets or DATASETS:
        work,record=locations(d)
        if a.stage in ('prepare','refresh'):
            dependency = None
            if a.stage == 'refresh':
                prior = [json.loads(line) for line in (ROOT/'submissions.jsonl').read_text().splitlines()]
                dependency = dependency_if_pending(next(r for r in reversed(prior)
                                  if r['dataset'] == d and r['stage'] == 'prepare'))
            submit(a.stage,d,dependency=dependency)
        elif a.stage=='pilot':
            if not (record/'preparation.json').exists(): raise ValueError(f'{d}: preparation incomplete')
            submit('grid',d,array='47',dependency=latest_preparation(d))
        else:
            if not (record/'preparation.json').exists(): raise ValueError(f'{d}: preparation incomplete')
            members=json.loads((record/'inputs.json').read_text())['members']
            array='0-46' if (record/'tasks'/'task_47.json').exists() else '0-47'
            grid=submit('grid',d,array=array,dependency=latest_preparation(d))
            selection=submit('select',d,dependency=grid)
            fit=(submit('fitbatch',d,array='0-7',dependency=selection) if d.startswith('dream5_')
                 else submit('fitall',d,dependency=selection))
            submit('freeze',d,dependency=fit)
