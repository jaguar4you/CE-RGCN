from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch

from kgdata import load_kg
from models import build_model
from engine import device_from_arg, train_model, save_json, save_checkpoint, set_seed

DEFAULT_MODELS=['TransE','DistMult','ComplEx','RotatE','R-GCN','CompGCN','ConvE','TuckER']
NEGATIVE={'TransE','RotatE'}


def load_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def sample_cfg(name, space, rng):
    c=space['common']; obj='negative' if name in NEGATIVE else 'onevsall'
    s=space[obj]
    cfg={
        'dim':rng.choice(c['dim']), 'lr':rng.choice(c['lr']), 'weight_decay':rng.choice(c['weight_decay']),
        'dropout':rng.choice(c['dropout']), 'objective':obj, 'batch_size':rng.choice(s['batch_size']),
        'max_epochs':500, 'eval_every':5, 'patience':10, 'eval_batch_size':32
    }
    if obj=='negative': cfg['num_negatives']=rng.choice(s['num_negatives'])
    else: cfg['label_smoothing']=rng.choice(s['label_smoothing'])
    if name in {'TransE','RotatE'}: cfg['gamma']=rng.choice(space['gamma'])
    if name=='TransE': cfg['p_norm']=rng.choice([1,2])
    if name=='R-GCN': cfg['bases']=rng.choice(space['bases']); cfg['layers']=rng.choice(space['layers'])
    if name=='CompGCN': cfg['layers']=rng.choice(space['layers'])
    if name=='ConvE': cfg['channels']=rng.choice([16,32]); cfg['kernel']=3
    return cfg


def cfg_key(c): return json.dumps(c,sort_keys=True)


def run_one_model(name,data,space,trials,out_root,device,hpo_seed,training_seed):
    out=Path(out_root)/name; out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(hpo_seed + sum(map(ord,name)))
    configs=[]; seen=set()
    while len(configs)<trials:
        c=sample_cfg(name,space,rng); k=cfg_key(c)
        if k not in seen: seen.add(k); configs.append(c)
    rows=[]; best=-1.; best_cfg=None
    for i,cfg in enumerate(configs,1):
        seed=training_seed
        print(f'\n[{name}] trial {i}/{trials} training_seed={seed} cfg={cfg}',flush=True)
        set_seed(seed); model=build_model(name,data.num_entities,data.num_relations,cfg).to(device)
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        t0=time.time(); train=train_model(model,data,cfg,seed); sec=time.time()-t0
        peak=float(torch.cuda.max_memory_allocated(device)/1024**3) if device.type=='cuda' else 0.0
        score=float(train['best_val_mrr'])
        row={'trial':i,'training_seed':seed,'val_mrr':score,'best_epoch':train['best_epoch'],'seconds':sec,'peak_gpu_gb':peak,**cfg}
        rows.append(row)
        save_json(out/f'trial_{i:02d}.json',{'config':cfg,'result':row,'history':train['history']})
        if score>best:
            best=score; best_cfg=cfg
            save_checkpoint(out/'best_checkpoint.pt',model,cfg,{'val_mrr':score,'trial':i})
            save_json(out/'best_config.json',cfg)
            save_json(out/'best_summary.json',{'model':name,'val_mrr':score,'trial':i,'parameters':model.parameter_count()})
        print(f'[{name}] trial {i} val_MRR={score:.6f} best={best:.6f}',flush=True)
    fields=sorted({k for r in rows for k in r})
    with (out/'trials.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    return best,best_cfg


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='data/seed_701')
    ap.add_argument('--space',default='config/hpo_space.json')
    ap.add_argument('--out',default='results/hpo')
    ap.add_argument('--models',nargs='*',default=DEFAULT_MODELS)
    ap.add_argument('--trials',type=int,default=20)
    ap.add_argument('--device',default='auto')
    ap.add_argument('--hpo-seed',type=int,default=20261005)
    ap.add_argument('--training-seed',type=int,default=31027)
    args=ap.parse_args()
    device=device_from_arg(args.device); print('device:',device)
    data=load_kg(args.data); space=load_json(args.space)
    print(f'dataset: {args.data} | entities={data.num_entities} relations={data.num_relations} train={len(data.train)}')
    for name in args.models:
        run_one_model(name,data,space,args.trials,args.out,device,args.hpo_seed,args.training_seed)

if __name__=='__main__': main()
