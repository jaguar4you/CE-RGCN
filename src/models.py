from __future__ import annotations

import math
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class KGModel(nn.Module):
    def encode(self, data=None):
        return None

    def score_triples(self, triples: torch.Tensor, cache=None) -> torch.Tensor:
        raise NotImplementedError

    def score_all_tails(self, h: torch.Tensor, r: torch.Tensor, cache=None) -> torch.Tensor:
        # Generic fallback; subclasses override when possible.
        n = self.num_entities
        b = h.shape[0]
        cand = torch.arange(n, device=h.device)
        hh = h[:, None].expand(b, n).reshape(-1)
        rr = r[:, None].expand(b, n).reshape(-1)
        tt = cand[None, :].expand(b, n).reshape(-1)
        return self.score_triples(torch.stack([hh, rr, tt], dim=1), cache).view(b, n)

    def score_all_heads(self, r: torch.Tensor, t: torch.Tensor, cache=None) -> torch.Tensor:
        n = self.num_entities
        b = t.shape[0]
        cand = torch.arange(n, device=t.device)
        hh = cand[None, :].expand(b, n).reshape(-1)
        rr = r[:, None].expand(b, n).reshape(-1)
        tt = t[:, None].expand(b, n).reshape(-1)
        return self.score_triples(torch.stack([hh, rr, tt], dim=1), cache).view(b, n)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TransE(KGModel):
    def __init__(self, n, m, d, gamma=12.0, p_norm=1, dropout=0.0):
        super().__init__(); self.num_entities=n; self.num_relations=m
        self.ent = nn.Embedding(n, d); self.rel = nn.Embedding(m, d)
        self.gamma=float(gamma); self.p_norm=p_norm; self.drop=nn.Dropout(dropout)
        bound = 6 / math.sqrt(d)
        nn.init.uniform_(self.ent.weight, -bound, bound); nn.init.uniform_(self.rel.weight, -bound, bound)
    def score_triples(self, triples, cache=None):
        h=self.drop(self.ent(triples[:,0])); r=self.drop(self.rel(triples[:,1])); t=self.drop(self.ent(triples[:,2]))
        return self.gamma - torch.linalg.vector_norm(h+r-t, ord=self.p_norm, dim=-1)
    def score_all_tails(self,h,r,cache=None):
        x=self.ent(h)+self.rel(r); e=self.ent.weight
        return self.gamma - torch.cdist(x, e, p=float(self.p_norm))
    def score_all_heads(self,r,t,cache=None):
        x=self.ent(t)-self.rel(r); e=self.ent.weight
        return self.gamma - torch.cdist(x, e, p=float(self.p_norm))


class DistMult(KGModel):
    def __init__(self,n,m,d,dropout=0.0):
        super().__init__(); self.num_entities=n; self.num_relations=m
        self.ent=nn.Embedding(n,d); self.rel=nn.Embedding(m,d); self.drop=nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.ent.weight); nn.init.xavier_uniform_(self.rel.weight)
    def score_triples(self,triples,cache=None):
        h=self.drop(self.ent(triples[:,0])); r=self.drop(self.rel(triples[:,1])); t=self.drop(self.ent(triples[:,2]))
        return (h*r*t).sum(-1)
    def score_all_tails(self,h,r,cache=None): return (self.ent(h)*self.rel(r)) @ self.ent.weight.t()
    def score_all_heads(self,r,t,cache=None): return (self.rel(r)*self.ent(t)) @ self.ent.weight.t()


class ComplEx(KGModel):
    def __init__(self,n,m,d,dropout=0.0):
        super().__init__(); self.num_entities=n; self.num_relations=m; self.d=d
        self.er=nn.Embedding(n,d); self.ei=nn.Embedding(n,d); self.rr=nn.Embedding(m,d); self.ri=nn.Embedding(m,d)
        self.drop=nn.Dropout(dropout)
        for x in (self.er,self.ei,self.rr,self.ri): nn.init.xavier_uniform_(x.weight)
    def score_parts(self,hr,hi,rr,ri,tr,ti):
        return (rr*hr*tr + rr*hi*ti + ri*hr*ti - ri*hi*tr).sum(-1)
    def score_triples(self,triples,cache=None):
        h,r,t=triples[:,0],triples[:,1],triples[:,2]
        return self.score_parts(self.drop(self.er(h)),self.drop(self.ei(h)),self.drop(self.rr(r)),self.drop(self.ri(r)),self.drop(self.er(t)),self.drop(self.ei(t)))
    def score_all_tails(self,h,r,cache=None):
        hr,hi=self.er(h),self.ei(h); rr,ri=self.rr(r),self.ri(r)
        a=rr*hr-ri*hi; b=rr*hi+ri*hr
        return a @ self.er.weight.t() + b @ self.ei.weight.t()
    def score_all_heads(self,r,t,cache=None):
        tr,ti=self.er(t),self.ei(t); rr,ri=self.rr(r),self.ri(r)
        a=rr*tr+ri*ti; b=rr*ti-ri*tr
        return a @ self.er.weight.t() + b @ self.ei.weight.t()
    def export_complex(self):
        return {
            'entity_real': self.er.weight.detach().clone(), 'entity_imag': self.ei.weight.detach().clone(),
            'relation_real': self.rr.weight.detach().clone(), 'relation_imag': self.ri.weight.detach().clone()
        }


class RotatE(KGModel):
    def __init__(self,n,m,d,gamma=12.0,dropout=0.0):
        super().__init__(); self.num_entities=n; self.num_relations=m; self.d=d; self.gamma=float(gamma)
        self.er=nn.Embedding(n,d); self.ei=nn.Embedding(n,d); self.phase=nn.Embedding(m,d); self.drop=nn.Dropout(dropout)
        nn.init.uniform_(self.er.weight,-1,1); nn.init.uniform_(self.ei.weight,-1,1); nn.init.uniform_(self.phase.weight,-math.pi,math.pi)
    def score_triples(self,triples,cache=None):
        h,r,t=triples[:,0],triples[:,1],triples[:,2]
        hr,hi=self.drop(self.er(h)),self.drop(self.ei(h)); tr,ti=self.drop(self.er(t)),self.drop(self.ei(t)); ph=self.phase(r)
        rr,ri=torch.cos(ph),torch.sin(ph)
        xr=hr*rr-hi*ri-tr; xi=hr*ri+hi*rr-ti
        return self.gamma - torch.sqrt(xr*xr+xi*xi+1e-12).sum(-1)
    def score_all_tails(self,h,r,cache=None):
        hr,hi=self.er(h),self.ei(h); ph=self.phase(r); rr,ri=torch.cos(ph),torch.sin(ph)
        xr=hr*rr-hi*ri; xi=hr*ri+hi*rr
        er,ei=self.er.weight,self.ei.weight
        dr=xr[:,None,:]-er[None,:,:]; di=xi[:,None,:]-ei[None,:,:]
        return self.gamma-torch.sqrt(dr*dr+di*di+1e-12).sum(-1)
    def score_all_heads(self,r,t,cache=None):
        tr,ti=self.er(t),self.ei(t); ph=-self.phase(r); rr,ri=torch.cos(ph),torch.sin(ph)
        xr=tr*rr-ti*ri; xi=tr*ri+ti*rr
        er,ei=self.er.weight,self.ei.weight
        dr=xr[:,None,:]-er[None,:,:]; di=xi[:,None,:]-ei[None,:,:]
        return self.gamma-torch.sqrt(dr*dr+di*di+1e-12).sum(-1)


class TuckER(KGModel):
    def __init__(self,n,m,d,dropout=0.2):
        super().__init__(); self.num_entities=n; self.num_relations=m; self.d=d
        self.ent=nn.Embedding(n,d); self.rel=nn.Embedding(m,d); self.W=nn.Parameter(torch.empty(d,d,d)); self.drop=nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.ent.weight); nn.init.xavier_uniform_(self.rel.weight); nn.init.xavier_uniform_(self.W.view(d,-1))
    def rel_matrix(self,r):
        # [B,d] x [d,d,d] -> [B,d,d]
        return torch.einsum('bd,dij->bij', self.rel(r), self.W)
    def score_triples(self,triples,cache=None):
        h,r,t=triples[:,0],triples[:,1],triples[:,2]; M=self.rel_matrix(r)
        x=torch.bmm(self.ent(h).unsqueeze(1),M).squeeze(1)
        return (x*self.ent(t)).sum(-1)
    def score_all_tails(self,h,r,cache=None):
        M=self.rel_matrix(r); x=torch.bmm(self.ent(h).unsqueeze(1),M).squeeze(1); return x @ self.ent.weight.t()
    def score_all_heads(self,r,t,cache=None):
        M=self.rel_matrix(r); x=torch.bmm(M,self.ent(t).unsqueeze(-1)).squeeze(-1); return x @ self.ent.weight.t()


class ConvE(KGModel):
    def __init__(self,n,m,d,dropout=0.2,channels=32,kernel=3):
        super().__init__(); self.num_entities=n; self.num_relations=m; self.d=d
        # ConvE uses a reciprocal relation embedding for efficient head prediction.
        # Original relations occupy [0, m); reciprocal relations occupy [m, 2m).
        w=int(math.sqrt(d))
        while d % w != 0: w-=1
        h=d//w; self.h=h; self.w=w
        self.ent=nn.Embedding(n,d); self.rel=nn.Embedding(2*m,d)
        self.in_drop=nn.Dropout(dropout); self.feat_drop=nn.Dropout2d(dropout); self.hidden_drop=nn.Dropout(dropout)
        self.conv=nn.Conv2d(1,channels,kernel_size=kernel,padding=kernel//2)
        self.fc=nn.Linear(channels*(2*h)*w,d); self.bn0=nn.BatchNorm2d(1); self.bn1=nn.BatchNorm2d(channels); self.bn2=nn.BatchNorm1d(d)
        self.bias=nn.Parameter(torch.zeros(n))
        nn.init.xavier_uniform_(self.ent.weight); nn.init.xavier_uniform_(self.rel.weight); nn.init.xavier_uniform_(self.fc.weight)
    def project(self,h,r):
        b=h.shape[0]; he=self.ent(h).view(b,1,self.h,self.w); re=self.rel(r).view(b,1,self.h,self.w)
        x=torch.cat([he,re],dim=2); x=self.bn0(x); x=self.in_drop(x); x=self.conv(x); x=self.bn1(x); x=F.relu(x); x=self.feat_drop(x)
        x=x.reshape(b,-1); x=self.fc(x); x=self.hidden_drop(x)
        # BatchNorm1d cannot estimate batch statistics from a singleton
        # directional sub-batch. Keep dropout/training active, but use the
        # accumulated running statistics only for this rare b=1 case.
        if self.training and b == 1:
            x=F.batch_norm(
                x,
                self.bn2.running_mean,
                self.bn2.running_var,
                self.bn2.weight,
                self.bn2.bias,
                training=False,
                momentum=0.0,
                eps=self.bn2.eps,
            )
        else:
            x=self.bn2(x)
        return F.relu(x)
    def score_triples(self,triples,cache=None):
        x=self.project(triples[:,0],triples[:,1]); return (x*self.ent(triples[:,2])).sum(-1)+self.bias[triples[:,2]]
    def score_all_tails(self,h,r,cache=None):
        return self.project(h,r) @ self.ent.weight.t()+self.bias
    def score_all_heads(self,r,t,cache=None):
        # (?, r, t) is evaluated as (t, r^{-1}, ?) with an internally
        # learned reciprocal relation embedding. This avoids running the
        # convolution once for every candidate head.
        rinv = r + self.num_relations
        return self.project(t,rinv) @ self.ent.weight.t()+self.bias


class RGCNLayer(nn.Module):
    def __init__(self,d,num_edge_rel,bases: Optional[int]=None,activation='relu',residual=False,zero_init=False,dropout=0.0):
        super().__init__(); self.d=d; self.num_edge_rel=num_edge_rel; self.bases=bases; self.residual=residual; self.dropout=nn.Dropout(dropout)
        self.activation=activation
        self.self_w=nn.Parameter(torch.empty(d,d))
        if bases is None:
            self.rel_w=nn.Parameter(torch.empty(num_edge_rel,d,d)); self.base=None; self.coeff=None
        else:
            self.base=nn.Parameter(torch.empty(bases,d,d)); self.coeff=nn.Parameter(torch.empty(num_edge_rel,bases)); self.rel_w=None
        if zero_init:
            nn.init.zeros_(self.self_w)
            if self.rel_w is not None:
                nn.init.zeros_(self.rel_w)
            else:
                # Keep the composed relation transform exactly zero while preserving
                # a trainable path: W_r = sum_b a_rb V_b with a_rb=0 and V_b!=0.
                # If both V_b and a_rb were zero, the relation branch would have
                # zero first-order gradient at the identity point.
                nn.init.xavier_uniform_(self.base)
                nn.init.zeros_(self.coeff)
        else:
            nn.init.xavier_uniform_(self.self_w)
            if self.rel_w is not None: nn.init.xavier_uniform_(self.rel_w)
            else: nn.init.xavier_uniform_(self.base); nn.init.xavier_uniform_(self.coeff)
    def weights(self):
        if self.rel_w is not None: return self.rel_w
        return torch.einsum('rb,bij->rij',self.coeff,self.base)
    def act(self,x):
        if self.activation=='tanh': return torch.tanh(x)
        if self.activation=='identity': return x
        return F.relu(x)
    def forward(self,x,src,rel,dst):
        W=self.weights(); msg=torch.bmm(x[src].unsqueeze(1),W[rel]).squeeze(1)
        key=dst*self.num_edge_rel+rel; deg=torch.bincount(key,minlength=x.shape[0]*self.num_edge_rel).float()[key].clamp_min(1).to(x.device)
        msg=msg/deg.unsqueeze(-1)
        agg=torch.zeros_like(x); agg.index_add_(0,dst,msg)
        y=x@self.self_w+agg; y=self.act(y); y=self.dropout(y)
        return x+y if self.residual else y


class RGCN(KGModel):
    def __init__(self,n,m,d,layers=2,bases=15,dropout=0.1):
        super().__init__(); self.num_entities=n; self.num_relations=m
        self.ent=nn.Embedding(n,d); self.rel=nn.Embedding(m,d)
        nn.init.xavier_uniform_(self.ent.weight); nn.init.xavier_uniform_(self.rel.weight)
        self.layers=nn.ModuleList([RGCNLayer(d,2*m,bases=bases,activation='relu',residual=False,dropout=dropout) for _ in range(layers)])
    def encode(self,data):
        x=self.ent.weight; src=data.enc_edge_src.to(x.device); rel=data.enc_edge_rel.to(x.device); dst=data.enc_edge_dst.to(x.device)
        for layer in self.layers: x=layer(x,src,rel,dst)
        return x
    def score_triples(self,triples,cache=None):
        z=cache if cache is not None else self.ent.weight; h,r,t=triples[:,0],triples[:,1],triples[:,2]
        return (z[h]*self.rel(r)*z[t]).sum(-1)
    def score_all_tails(self,h,r,cache=None):
        z=cache; return (z[h]*self.rel(r))@z.t()
    def score_all_heads(self,r,t,cache=None):
        z=cache; return (self.rel(r)*z[t])@z.t()


class CompGCNLayer(nn.Module):
    def __init__(self,d,num_edge_rel,dropout=0.1):
        super().__init__(); self.num_edge_rel=num_edge_rel; self.drop=nn.Dropout(dropout)
        self.msg_w=nn.Parameter(torch.empty(d,d)); self.self_w=nn.Parameter(torch.empty(d,d)); self.rel_w=nn.Parameter(torch.empty(d,d))
        for x in (self.msg_w,self.self_w,self.rel_w): nn.init.xavier_uniform_(x)
    def forward(self,x,rel_emb,src,rel,dst):
        comp=x[src]*rel_emb[rel]; msg=comp@self.msg_w
        key=dst*self.num_edge_rel+rel; deg=torch.bincount(key,minlength=x.shape[0]*self.num_edge_rel).float()[key].clamp_min(1).to(x.device)
        msg=msg/deg.unsqueeze(-1); agg=torch.zeros_like(x); agg.index_add_(0,dst,msg)
        x=F.relu(x@self.self_w+agg); x=self.drop(x); rel_emb=rel_emb@self.rel_w
        return x,rel_emb


class CompGCN(KGModel):
    def __init__(self,n,m,d,layers=2,dropout=0.1):
        super().__init__(); self.num_entities=n; self.num_relations=m
        self.ent=nn.Embedding(n,d); self.rel_all=nn.Embedding(2*m,d)
        nn.init.xavier_uniform_(self.ent.weight); nn.init.xavier_uniform_(self.rel_all.weight)
        self.layers=nn.ModuleList([CompGCNLayer(d,2*m,dropout) for _ in range(layers)])
    def encode(self,data):
        x=self.ent.weight; re=self.rel_all.weight; src=data.enc_edge_src.to(x.device); rel=data.enc_edge_rel.to(x.device); dst=data.enc_edge_dst.to(x.device)
        for layer in self.layers: x,re=layer(x,re,src,rel,dst)
        return (x,re)
    def score_triples(self,triples,cache=None):
        if cache is None: z,re=self.ent.weight,self.rel_all.weight
        else: z,re=cache
        h,r,t=triples[:,0],triples[:,1],triples[:,2]; return (z[h]*re[r]*z[t]).sum(-1)
    def score_all_tails(self,h,r,cache=None): z,re=cache; return (z[h]*re[r])@z.t()
    def score_all_heads(self,r,t,cache=None): z,re=cache; return (re[r]*z[t])@z.t()


class CERGCN(KGModel):
    def __init__(self,n,m,d,layers=2,bases=None,dropout=0.0,pretrained: Optional[Dict[str,torch.Tensor]]=None,activation='tanh'):
        super().__init__(); self.num_entities=n; self.num_relations=m; self.d=d
        self.entity=nn.Parameter(torch.empty(n,2*d)); self.rr=nn.Parameter(torch.empty(m,d)); self.ri=nn.Parameter(torch.empty(m,d))
        if pretrained is None:
            nn.init.xavier_uniform_(self.entity); nn.init.xavier_uniform_(self.rr); nn.init.xavier_uniform_(self.ri)
        else:
            self.entity.data.copy_(torch.cat([pretrained['entity_real'],pretrained['entity_imag']],dim=1))
            self.rr.data.copy_(pretrained['relation_real']); self.ri.data.copy_(pretrained['relation_imag'])
        self.layers=nn.ModuleList([RGCNLayer(2*d,2*m,bases=bases,activation=activation,residual=True,zero_init=True,dropout=dropout) for _ in range(layers)])
    def encode(self,data):
        x=self.entity; src=data.enc_edge_src.to(x.device); rel=data.enc_edge_rel.to(x.device); dst=data.enc_edge_dst.to(x.device)
        for layer in self.layers: x=layer(x,src,rel,dst)
        return x
    def _split(self,z): return z[...,:self.d],z[...,self.d:]
    def score_triples(self,triples,cache=None):
        z=cache if cache is not None else self.entity; h,r,t=triples[:,0],triples[:,1],triples[:,2]
        hr,hi=self._split(z[h]); tr,ti=self._split(z[t]); rr,ri=self.rr[r],self.ri[r]
        return (rr*hr*tr+rr*hi*ti+ri*hr*ti-ri*hi*tr).sum(-1)
    def score_all_tails(self,h,r,cache=None):
        z=cache; er,ei=self._split(z); hr,hi=er[h],ei[h]; rr,ri=self.rr[r],self.ri[r]
        a=rr*hr-ri*hi; b=rr*hi+ri*hr; return a@er.t()+b@ei.t()
    def score_all_heads(self,r,t,cache=None):
        z=cache; er,ei=self._split(z); tr,ti=er[t],ei[t]; rr,ri=self.rr[r],self.ri[r]
        a=rr*tr+ri*ti; b=rr*ti-ri*tr; return a@er.t()+b@ei.t()
    def identity_error(self,data,complex_model,sample_size=1024):
        dev=self.entity.device; triples=data.train[:min(sample_size,len(data.train))].to(dev)
        with torch.no_grad():
            z=self.encode(data); a=self.score_triples(triples,z); b=complex_model.score_triples(triples)
        return float((a-b).abs().max().item())


def build_model(name: str, n: int, m: int, cfg: Dict[str,Any], pretrained=None):
    d=int(cfg.get('dim',64)); dropout=float(cfg.get('dropout',0.0))
    if name=='TransE': return TransE(n,m,d,cfg.get('gamma',12.0),cfg.get('p_norm',1),dropout)
    if name=='DistMult': return DistMult(n,m,d,dropout)
    if name=='ComplEx': return ComplEx(n,m,d,dropout)
    if name=='RotatE': return RotatE(n,m,d,cfg.get('gamma',12.0),dropout)
    if name=='TuckER': return TuckER(n,m,d,dropout)
    if name=='ConvE': return ConvE(n,m,d,dropout,cfg.get('channels',32),cfg.get('kernel',3))
    if name=='R-GCN': return RGCN(n,m,d,cfg.get('layers',2),cfg.get('bases',15),dropout)
    if name=='CompGCN': return CompGCN(n,m,d,cfg.get('layers',2),dropout)
    if name=='CE-RGCN': return CERGCN(n,m,d,cfg.get('layers',2),None,dropout,pretrained,'tanh')
    if name=='CE-RGCN-B': return CERGCN(n,m,d,cfg.get('layers',2),cfg.get('bases',15),dropout,pretrained,'tanh')
    raise KeyError(name)
