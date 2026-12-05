"""Audit completed DREAM4 tuning; no biological labels are read."""
import collections
import csv
import json
import subprocess
from experiment import ROOT, DATASETS, sha
from validate_ready import validate

records=[json.loads(x) for x in (ROOT/'submissions.jsonl').read_text().splitlines()]
jobs={r['dataset']:r['job_id'] for r in records if r['stage']=='grid' and r['dataset'].startswith('dream4')}
output=subprocess.check_output(['sacct','-X','-n','-j',','.join(jobs.values()),
                               '--format=JobID%40,State%40,ExitCode','--parsable2'],text=True)
states={row[0]:row[1:] for line in output.splitlines() if (row:=line.split('|')) and row[0]}
audit=[]; selected=[]
for d in DATASETS:
    if not d.startswith('dream4'): continue
    validate(d,'fitall')
    record=ROOT/'records'/d
    for f in sorted((record/'tasks').glob('task_*.json')):
        r=json.loads(f.read_text())['results'][0]; i=r['config_index']; job=f'{jobs[d]}_{i}'
        status=(ROOT/'logs'/d/f'grid_{i}.exit').read_text().strip()
        assert status=='0'
        audit.append(dict(dataset=d,config_index=i,job_id=job,scheduler_state=states[job][0],
            scheduler_exit=states[job][1],script_exit=int(status),report_sha256=sha(f),
            model_scoring_seconds=r['seconds']))
    s=json.loads((record/'selection.json').read_text())['selected']
    selected.append(dict(dataset=d,**s['config'],cross_score=s['cross_score'],
                         heldout_score=s['heldout_score'],config_index=s['config_index']))
for filename,rows in [('grid_completion_audit.csv',audit),('selected_proxy_scores.csv',selected)]:
    with open(ROOT/filename,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('Scheduler states:',dict(collections.Counter(x['scheduler_state'] for x in audit)))
print('Selected feature modes:',dict(collections.Counter(x['feature_mode'] for x in selected)))
print('Selected weighted edges:',dict(collections.Counter(x['keep_weights'] for x in selected)))
