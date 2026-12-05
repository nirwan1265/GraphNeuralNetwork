"""Read-only integrity audit of existing experiments; no fitting or gold reads."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
REPO=PACKAGE.parent

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def module(folder):
 spec=importlib.util.spec_from_file_location('verify_'+folder,PACKAGE/'experiments'/folder/'experiment.py')
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

roots=['depth_acat_fusion_2026-12','seed_acat_fusion_2026-12','confidence_loss_2026-12']
verified={}
for folder in roots:
 p,records=module(folder).verify()
 verified[folder]=dict(datasets=list(records),prediction_seal_sha256=sha(PACKAGE/'experiments'/folder/'FROZEN_ALL.json'))
 print(folder,'frozen source/input/prediction chain verified',flush=True)
folders=['gcn_depth_control_2026-12','gcn_shallow_controls_2026-12','depth_ensemble_2026-12','depth_acat_fusion_2026-12','seed_consensus_2026-12','seed_acat_fusion_2026-12','confidence_loss_2026-12']
files={};tables={}
def visit(x):
 if isinstance(x,dict):
  if isinstance(x.get('path'),str) and isinstance(x.get('sha256'),str):
   path=PACKAGE/x['path'];assert path.is_file(),str(path)
   if str(path) not in files:
    assert sha(path)==x['sha256'],str(path)
    files[str(path)]=dict(sha256=x['sha256'],bytes=path.stat().st_size)
   else:assert files[str(path)]['sha256']==x['sha256']
  for v in x.values():visit(v)
 elif isinstance(x,list):
  for v in x:visit(v)
for folder in folders:
 base=PACKAGE/'experiments'/folder
 seal=json.loads((base/'RESULTS_FROZEN.json').read_text())
 assert seal['predictions_seal_sha256']==sha(base/'FROZEN_ALL.json')
 for name,digest in seal['files_sha256'].items():
  assert sha(base/name)==digest
  tables[str((base/name).relative_to(PACKAGE))]=digest
 for p in (base/'records').glob('*.json'):visit(json.loads(p.read_text()))
 for p in [base/'README.md',base/'experiment.py',base/'score.py',base/'FROZEN_ALL.json',base/'RESULTS_FROZEN.json']:
  subprocess.run(['git','ls-files','--error-unmatch',str(p.relative_to(REPO))],cwd=REPO,check=True,stdout=subprocess.DEVNULL)
print(len(files),'referenced arrays verified;',len(tables),'result tables/seals verified',flush=True)
log=(ROOT/'logs'/'tests.log').read_text()
assert re.search(r'137 passed, 1 skipped',log)
report=dict(date='2026-12-05',status='verified',source_head_before_documentation_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
 package_tests=dict(passed=137,skipped=1,log='experiments/saved_state_2026-12/logs/tests.log'),
 frozen_chains=verified,result_files_sha256=tables,referenced_prediction_files=files,
 referenced_file_count=len(files),referenced_bytes=sum(v['bytes'] for v in files.values()),
 storage='Small code/tables/reports/manifests committed; large arrays verified on HPC and intentionally outside Git. No push performed.',
 no_model_training=True,no_gold_read=True)
(PACKAGE/'docs'/'SAVED_STATE_2026-12.json').write_text(json.dumps(report,indent=2)+'\n')
print('Saved-state audit complete.',flush=True)
