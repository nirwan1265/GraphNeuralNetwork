"""Submit gated fixed training/evaluation; no labels are read by this script."""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]


def submit(stage,array=None,dependency=None):
    logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    command=['sbatch','--parsable','--partition=compute','--account=maize_cpu',
        '--cpus-per-task=1','--mem='+('8G' if stage=='evaluate' else '4G'),
        '--time=00:20:00',f'--output={logs}/{stage}_%A_%a.log']
    if array is not None:command.append(f'--array={array}')
    # Explicit script exit and hash validation gate every stage. This tolerates
    # Slurm epilog-only failures, while actual missing/failed predictions stop scoring.
    if dependency is not None:command.append(f'--dependency=afterany:{dependency}')
    command += [str(ROOT/'run.sbatch'),stage]
    result=subprocess.check_output(command,cwd=PACKAGE,text=True).strip().split(';')[0]
    if not result.isdigit():raise ValueError(f'Unexpected job identifier {result}')
    record=dict(stage=stage,array=array,job_id=result,dependency=dependency,
                dependency_kind='afterany',cpus=1,memory='8G' if stage=='evaluate' else '4G',
                time_limit_minutes=20,submitted_at=time.time())
    with (ROOT/'submissions.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    print(json.dumps(record),flush=True)
    return result


if __name__=='__main__':
    if (ROOT/'submissions.jsonl').exists():raise ValueError('Already submitted; inspect existing run before resubmission')
    prep=submit('prepare')
    pilot=submit('fit',array='0',dependency=prep)
    remaining=submit('fit',array='1-48%8',dependency=pilot)
    submit('evaluate',dependency=remaining)
