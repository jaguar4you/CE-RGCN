from __future__ import annotations

import copy
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from kgdata import KGData, build_one_vs_all_queries
from models import build_model, ComplEx, CERGCN


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def device_from_arg(device: str = 'auto') -> torch.device:
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def _move_graph_data(data: KGData, device: torch.device):
    # Edges stay on CPU in the KGData object; model.encode moves them as needed.
    return data


def _filtered_ranks_tail(model, data: KGData, triples: torch.Tensor, type_constrained=False, batch_size=32):
    dev = next(model.parameters()).device
    cache = model.encode(data)
    ranks=[]
    for start in range(0,len(triples),batch_size):
        x=triples[start:start+batch_size].to(dev); h,r,t=x[:,0],x[:,1],x[:,2]
        scores=model.score_all_tails(h,r,cache)
        if type_constrained:
            mask=data.tail_type_masks[r.cpu()].to(dev)
            scores=scores.masked_fill(~mask,float('-inf'))
        target=scores[torch.arange(len(x),device=dev),t].clone()
        for i,(hh,rr,tt) in enumerate(x.tolist()):
            for e in data.all_true_tails[(hh,rr)]:
                if e!=tt: scores[i,e]=float('-inf')
        rank=1+(scores>target[:,None]).sum(dim=1)
        ranks.extend(rank.detach().cpu().tolist())
    return ranks


def _filtered_ranks_head(model, data: KGData, triples: torch.Tensor, type_constrained=False, batch_size=16):
    dev = next(model.parameters()).device
    cache = model.encode(data)
    ranks=[]
    for start in range(0,len(triples),batch_size):
        x=triples[start:start+batch_size].to(dev); h,r,t=x[:,0],x[:,1],x[:,2]
        scores=model.score_all_heads(r,t,cache)
        if type_constrained:
            mask=data.head_type_masks[r.cpu()].to(dev)
            scores=scores.masked_fill(~mask,float('-inf'))
        target=scores[torch.arange(len(x),device=dev),h].clone()
        for i,(hh,rr,tt) in enumerate(x.tolist()):
            for e in data.all_true_heads[(rr,tt)]:
                if e!=hh: scores[i,e]=float('-inf')
        rank=1+(scores>target[:,None]).sum(dim=1)
        ranks.extend(rank.detach().cpu().tolist())
    return ranks


def metrics_from_ranks(ranks: List[int]) -> Dict[str,float]:
    r=torch.tensor(ranks,dtype=torch.float64)
    return {
        'MRR': float((1.0/r).mean()),
        'Hits@1': float((r<=1).double().mean()),
        'Hits@3': float((r<=3).double().mean()),
        'Hits@10': float((r<=10).double().mean()),
        'MeanRank': float(r.mean()),
    }


def evaluate(model, data: KGData, split='validation', type_constrained=False, per_family=False, batch_size=32):
    was_training=model.training; model.eval()
    triples=data.valid if split in ('valid','validation') else data.test
    families=data.valid_family if split in ('valid','validation') else data.test_family
    with torch.no_grad():
        tail=_filtered_ranks_tail(model,data,triples,type_constrained,batch_size)
        head=_filtered_ranks_head(model,data,triples,type_constrained,max(4,batch_size//2))
    result=metrics_from_ranks(tail+head)
    if per_family:
        fam_ranks=defaultdict(list)
        for fam,rt,rh in zip(families,tail,head): fam_ranks[fam].extend([rt,rh])
        result['per_family']={f:metrics_from_ranks(rs) for f,rs in sorted(fam_ranks.items())}
    if was_training: model.train()
    return result


def _sample_negatives(data: KGData, positives: torch.Tensor, k: int, device: torch.device):
    # Filter known true triples while corrupting head/tail with equal probability.
    b=positives.shape[0]; out=[]
    pos=positives.cpu().tolist()
    for h,r,t in pos:
        for _ in range(k):
            corrupt_head = bool(random.getrandbits(1))
            for _attempt in range(20):
                e=random.randrange(data.num_entities)
                if corrupt_head:
                    if e not in data.all_true_heads[(r,t)]:
                        out.append((e,r,t)); break
                else:
                    if e not in data.all_true_tails[(h,r)]:
                        out.append((h,r,e)); break
            else:
                out.append((e,r,t) if corrupt_head else (h,r,e))
    return torch.tensor(out,dtype=torch.long,device=device).view(b,k,3)


def train_negative(model, data: KGData, cfg: Dict[str,Any], seed: int, out_dir: Optional[Path]=None, max_epochs_override=None):
    set_seed(seed); dev=next(model.parameters()).device
    lr=float(cfg.get('lr',1e-3)); wd=float(cfg.get('weight_decay',0.0)); bs=int(cfg.get('batch_size',512)); k=int(cfg.get('num_negatives',64))
    max_epochs=int(max_epochs_override or cfg.get('max_epochs',300)); eval_every=int(cfg.get('eval_every',5)); patience=int(cfg.get('patience',10))
    opt=AdamW(model.parameters(),lr=lr,weight_decay=wd)
    train=data.train.clone(); best=-1.; best_state=None; bad=0; hist=[]; start_time=time.time()
    for epoch in range(1,max_epochs+1):
        model.train(); perm=torch.randperm(len(train)); total=0.; count=0
        for s in range(0,len(train),bs):
            pos=train[perm[s:s+bs]].to(dev); neg=_sample_negatives(data,pos,k,dev)
            opt.zero_grad(set_to_none=True)
            cache=model.encode(data)
            ps=model.score_triples(pos,cache)
            ns=model.score_triples(neg.reshape(-1,3),cache).view(len(pos),k)
            loss=F.softplus(-ps).mean()+F.softplus(ns).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
            total += float(loss.item())*len(pos); count += len(pos)
        rec={'epoch':epoch,'train_loss':total/max(count,1)}
        if epoch%eval_every==0 or epoch==max_epochs:
            val=evaluate(model,data,'validation',False,False,batch_size=int(cfg.get('eval_batch_size',32)))['MRR']; rec['val_mrr']=val
            if val>best+1e-8: best=val; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bad=0
            else: bad+=1
            if bad>=patience: hist.append(rec); break
        hist.append(rec)
    if best_state is not None: model.load_state_dict(best_state)
    elapsed=time.time()-start_time
    return {'best_val_mrr':best,'best_epoch':max((r['epoch'] for r in hist if r.get('val_mrr',-1)==best),default=None),'history':hist,'seconds':elapsed}


def _dense_labels(targets: List[List[int]], n: int, device: torch.device, smoothing: float):
    y=torch.zeros((len(targets),n),device=device)
    for i,ts in enumerate(targets): y[i,torch.tensor(ts,dtype=torch.long,device=device)]=1.0
    if smoothing>0: y=(1.0-smoothing)*y + smoothing/n
    return y


def train_onevsall(model, data: KGData, cfg: Dict[str,Any], seed: int, out_dir: Optional[Path]=None, max_epochs_override=None):
    set_seed(seed); dev=next(model.parameters()).device
    lr=float(cfg.get('lr',1e-3)); wd=float(cfg.get('weight_decay',0.0)); bs=int(cfg.get('batch_size',128)); smooth=float(cfg.get('label_smoothing',0.0))
    max_epochs=int(max_epochs_override or cfg.get('max_epochs',300)); eval_every=int(cfg.get('eval_every',5)); patience=int(cfg.get('patience',10))
    opt=AdamW(model.parameters(),lr=lr,weight_decay=wd)
    queries=build_one_vs_all_queries(data.train); best=-1.; best_state=None; bad=0; hist=[]; start_time=time.time()
    for epoch in range(1,max_epochs+1):
        model.train(); random.shuffle(queries); total=0.; count=0
        for s in range(0,len(queries),bs):
            batch=queries[s:s+bs]; opt.zero_grad(set_to_none=True); cache=model.encode(data)
            # Split batch into tail and head sub-batches to use vectorized scorers.
            losses=[]; weights=[]
            tb=[q for q in batch if q[0]=='tail']; hb=[q for q in batch if q[0]=='head']
            if tb:
                h=torch.tensor([q[1] for q in tb],device=dev); r=torch.tensor([q[2] for q in tb],device=dev); targets=[q[3] for q in tb]
                sc=model.score_all_tails(h,r,cache); y=_dense_labels(targets,data.num_entities,dev,smooth); losses.append(F.binary_cross_entropy_with_logits(sc,y)); weights.append(len(tb))
            if hb:
                r=torch.tensor([q[1] for q in hb],device=dev); t=torch.tensor([q[2] for q in hb],device=dev); targets=[q[3] for q in hb]
                sc=model.score_all_heads(r,t,cache); y=_dense_labels(targets,data.num_entities,dev,smooth); losses.append(F.binary_cross_entropy_with_logits(sc,y)); weights.append(len(hb))
            loss=sum(l*w for l,w in zip(losses,weights))/sum(weights)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
            total += float(loss.item())*len(batch); count+=len(batch)
        rec={'epoch':epoch,'train_loss':total/max(count,1)}
        if epoch%eval_every==0 or epoch==max_epochs:
            val=evaluate(model,data,'validation',False,False,batch_size=int(cfg.get('eval_batch_size',32)))['MRR']; rec['val_mrr']=val
            if val>best+1e-8: best=val; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bad=0
            else: bad+=1
            if bad>=patience: hist.append(rec); break
        hist.append(rec)
    if best_state is not None: model.load_state_dict(best_state)
    elapsed=time.time()-start_time
    return {'best_val_mrr':best,'best_epoch':max((r['epoch'] for r in hist if r.get('val_mrr',-1)==best),default=None),'history':hist,'seconds':elapsed}


def train_model(model, data, cfg, seed, max_epochs_override=None):
    obj=cfg.get('objective','onevsall')
    if obj=='negative': return train_negative(model,data,cfg,seed,max_epochs_override=max_epochs_override)
    return train_onevsall(model,data,cfg,seed,max_epochs_override=max_epochs_override)


def save_json(path: str|Path, obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj,indent=2),encoding='utf-8')


def save_checkpoint(path: str|Path, model, cfg, extra=None):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':model.state_dict(),'config':cfg,'extra':extra or {}},p)


def load_complex_checkpoint(path: str|Path, data: KGData, device: torch.device):
    ck=torch.load(path,map_location=device); cfg=ck['config']; model=build_model('ComplEx',data.num_entities,data.num_relations,cfg).to(device); model.load_state_dict(ck['state_dict']); return model,cfg


def final_metrics(model, data: KGData, eval_batch_size=32):
    plain=evaluate(model,data,'test',False,True,eval_batch_size)
    typed=evaluate(model,data,'test',True,True,eval_batch_size)
    return {'unconstrained':plain,'type_constrained':typed,'parameters':model.parameter_count()}
