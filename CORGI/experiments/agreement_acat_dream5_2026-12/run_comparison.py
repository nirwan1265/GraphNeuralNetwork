"""Apply the unchanged multifactorial agreement-ACAT rule to frozen DREAM5 inputs."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
WP2=ROOT.parent/'gcn_features_2026-12'
PILOT=ROOT.parent/'consensus_acat_pilot_2026-12'
sys.path.insert(0,str(PACKAGE));sys.path.insert(0,str(WP2));sys.path.insert(0,str(PILOT))
from experiment import load_prepared, implementation_hash, sha, write_json
from methods import weighted_acat
from corgi.fusion.combine import acat, agreement_weights, _from_pairs

DATASETS=['dream5_net1_insilico','dream5_net3_ecoli','dream5_net4_yeast']
VARIANTS=['raw_acat','agreement_acat']


def source_hash():
    h=hashlib.sha256(implementation_hash().encode())
    for f in sorted(ROOT.glob('*.py'))+[PILOT/'methods.py']:
        h.update(str(f.relative_to(PACKAGE)).encode());h.update(f.read_bytes())
    return h.hexdigest()


def prepare_protocol():
    if (ROOT/'protocol.json').exists():
        raise ValueError('Protocol already exists; refusing to overwrite')
    inputs={}
    # Read manifests only here; raw input arrays are verified on loading below.
    for d in DATASETS:
        old=json.loads((WP2/'records'/d/'inputs.json').read_text())
        inputs[d]=dict(members=old['members'],
            preparation_sha256=sha(WP2/'records'/d/'preparation.json'),
            inputs_sha256=sha(WP2/'records'/d/'inputs.json'),
            frozen_sha256=sha(WP2/'records'/d/'frozen.json'))
    write_json(ROOT/'protocol.json',dict(datasets=DATASETS,variants=VARIANTS,power=2,
        source_sha256=source_hash(),inputs=inputs,
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PACKAGE,text=True).strip(),
        pilot_methods_sha256=sha(PILOT/'methods.py'),
        rule='Unchanged agreement_weights(power=2), weighted_acat imported from the multifactorial pilot; symmetric=False for directed DREAM5',
        members='Same frozen WP2 member intersection within each dataset; no removals or label-based member selection',
        evaluation='All three prediction sets frozen before scoring; TF-to-target orientation; explicitly labelled off-diagonal candidate pairs only',
        claim='Report both rankings on all three networks, paired AUPR/AUROC changes and TP/FP/FN; no parameter changes, filtering, retraining or GCN runs',
        status='Previously examined development benchmarks; rule chosen for follow-up after multifactorial pilot, not an untouched confirmatory test'))
    print('Fixed unchanged rule for all three DREAM5 networks',flush=True)


def verify_protocol():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    if protocol['source_sha256']!=source_hash() or protocol['power']!=2 or protocol['datasets']!=DATASETS:
        raise ValueError('Source or fixed protocol changed')
    for d in DATASETS:
        for filename,key in [('preparation.json','preparation_sha256'),('inputs.json','inputs_sha256'),('frozen.json','frozen_sha256')]:
            if sha(WP2/'records'/d/filename)!=protocol['inputs'][d][key]:
                raise ValueError('Frozen input provenance changed')
    return protocol


def run_all():
    protocol=verify_protocol()
    if (ROOT/'FROZEN_ALL.json').exists():raise ValueError('Already frozen; refusing rerun')
    sealed={}
    for d in DATASETS:
        start=time.monotonic()
        record=ROOT/'records'/d;record.mkdir(parents=True,exist_ok=True)
        out=ROOT/'artifacts'/d;out.mkdir(parents=True,exist_ok=True)
        if (record/'frozen.json').exists():raise ValueError('Dataset already frozen')
        state=load_prepared(d,final=True);p=state['prepared']
        names=sorted(p['vectors']);members=[p['vectors'][a] for a in names]
        if not p['directed'] or names!=protocol['inputs'][d]['members']:
            raise ValueError('Direction or member mismatch')
        raw=acat(members)
        old=WP2/'artifacts'/d/'predictions'/'acat__raw.npy'
        old_frozen=json.loads((WP2/'records'/d/'frozen.json').read_text())
        if sha(old)!=old_frozen['files'][old.name] or not np.array_equal(raw,np.load(old)):
            raise ValueError('Raw baseline differs from WP2')
        print(f'{d}: computing unchanged native agreement weights for {len(names)} members, {len(raw)} directed pairs',flush=True)
        # Use the actual package function, not a newly approximated weighting rule.
        matrices={a:_from_pairs(p['vectors'][a],p['n'],False,(p['src'],p['dst'])) for a in names}
        weights=agreement_weights(matrices,power=2,symmetric=False)
        del matrices;gc.collect()
        weighted=weighted_acat(members,[weights[a] for a in names])
        files={}
        for name,v in [('raw_acat',raw),('agreement_acat',weighted)]:
            if v.shape!=raw.shape or not np.isfinite(v).all():raise ValueError('Invalid prediction')
            np.save(out/f'{name}.npy',v);files[f'{name}.npy']=sha(out/f'{name}.npy')
            (record/f'{name}.members.txt').write_text('\n'.join(names)+'\n')
        np.savez(out/'pairs.npz',genes=np.asarray(p['genes']),source=p['src'],target=p['dst'])
        files['pairs.npz']=sha(out/'pairs.npz')
        write_json(record/'weights.json',dict(power=2,symmetric=False,weights=weights))
        write_json(record/'frozen.json',dict(dataset=d,members=names,directed=True,files=files,
            protocol_sha256=sha(ROOT/'protocol.json'),weights_sha256=sha(record/'weights.json'),
            candidate_pairs=len(raw),seconds=time.monotonic()-start))
        sealed[d]=sha(record/'frozen.json')
        print(f'{d}: frozen both rankings in {time.monotonic()-start:.1f}s',flush=True)
        del state,p,members,raw,weighted;gc.collect()
    write_json(ROOT/'FROZEN_ALL.json',sealed)
    print('ALL THREE DREAM5 DATASETS FROZEN; no biological labels read.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);a=parser.parse_args()
    prepare_protocol() if a.stage=='prepare' else run_all()
