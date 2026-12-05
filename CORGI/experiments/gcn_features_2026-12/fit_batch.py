"""Run unchanged final fits in fewer scheduler jobs; no biological scoring."""
import argparse
import json
import torch
from experiment import locations, fit_task

p=argparse.ArgumentParser()
p.add_argument('dataset'); p.add_argument('--batches',type=int,default=1)
p.add_argument('--index',type=int,default=0)
a=p.parse_args(); torch.set_num_threads(1)
_,record=locations(a.dataset)
n=len(json.loads((record/'inputs.json').read_text())['members'])
if not 0 <= a.index < a.batches: raise ValueError('Invalid batch index')
for index in range(a.index,2*n,a.batches):
    fit_task(a.dataset,index)
    print(f'Completed final fit {index+1}/{2*n}',flush=True)
