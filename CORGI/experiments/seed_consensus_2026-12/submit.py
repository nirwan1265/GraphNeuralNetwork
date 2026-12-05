"""Submit the fixed prepare -> 8 shards (4 concurrent) -> freeze/score chain."""
import json
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
if (ROOT/'execution.json').exists():raise ValueError('Already submitted')
(ROOT/'logs').mkdir(exist_ok=True)
script=str((ROOT/'stage.sbatch').relative_to(PACKAGE))
def submit(stage,*options):
    output=str((ROOT/'logs'/f'{stage}_%A_%a.log').relative_to(PACKAGE))
    return subprocess.check_output(['sbatch','--parsable','--job-name=corgi-seed-'+stage,'--output='+output,*options,script,stage],cwd=PACKAGE,text=True).strip().split(';')[0]
jobs={}
jobs['prepare']=submit('prepare')
jobs['fit_array']=submit('fit','--array=0-7%4','--dependency=afterok:'+jobs['prepare'])
jobs['score']=submit('score','--dependency=afterok:'+jobs['fit_array'])
(ROOT/'execution.json').write_text(json.dumps(dict(jobs=jobs,shards=8,max_concurrent_fits=4,seeds_per_shard=25,cpus_per_task=1,memory_per_task='8G',time_limit_minutes=20),indent=2)+'\n')
print(json.dumps(jobs),flush=True)
