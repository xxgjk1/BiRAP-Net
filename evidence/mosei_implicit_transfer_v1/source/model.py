import math
import torch
from torch import nn
from torch.nn import functional as F

METHODS=['text','audio','concat','temporal_plain','temporal_null','pooled_plain','pooled_null','fixed_025','fixed_050','fixed_075','length_null']

def mean(x,mask):return (x*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)

class Fusion(nn.Module):
    def __init__(self,kind,tdim=300,adim=74,width=64):
        super().__init__();self.kind=kind;self.width=width
        self.t=nn.Sequential(nn.LayerNorm(tdim),nn.Linear(tdim,width),nn.GELU())
        self.a=nn.Sequential(nn.LayerNorm(adim),nn.Linear(adim,width),nn.GELU())
        self.head=nn.Sequential(nn.LayerNorm(2*width),nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,1))
        self.th=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1));self.ah=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
        if kind not in ('text','audio','concat'):
            self.q=nn.ModuleList([nn.Linear(width,width,bias=False) for _ in range(2)])
            self.k=nn.ModuleList([nn.Linear(width,width,bias=False) for _ in range(2)])
            self.v=nn.ModuleList([nn.Linear(width,width,bias=False) for _ in range(2)])
            self.o=nn.ModuleList([nn.Linear(width,width,bias=False) for _ in range(2)])
        self.scale={'fixed_025':.25,'fixed_050':.5,'fixed_075':.75}.get(kind,1.)

    def position(self,mask,dtype):
        t=(mask.cumsum(1)-.5)/mask.sum(1,keepdim=True).clamp_min(1)
        phase=t[...,None]*(2*math.pi)*torch.arange(1,self.width//2+1,device=mask.device)
        return .1*torch.cat([phase.sin(),phase.cos()],-1).to(dtype)*mask[...,None]

    def exchange(self,x,y,xmask,ymask,side):
        pooled=self.kind.startswith('pooled')
        xp=torch.zeros_like(x) if pooled else self.position(xmask,x.dtype)
        yp=torch.zeros_like(y) if pooled else self.position(ymask,y.dtype)
        b,n,w=x.shape;ny=y.shape[1];hd=w//4
        query_content = mean(x, xmask)[:, None] if self.kind == 'clip_query' else x
        q=self.q[side](query_content+xp).reshape(b,n,4,hd).transpose(1,2)
        k=self.k[side](y+yp).reshape(b,ny,4,hd).transpose(1,2)
        v=self.v[side](y).reshape(b,ny,4,hd).transpose(1,2)*ymask[:,None,:,None]
        score=q@k.transpose(-1,-2)/math.sqrt(hd)
        score=score.masked_fill(~ymask[:,None,None,:],-torch.inf)
        if self.kind.endswith('null'):
            nullscore=torch.zeros_like(score[...,:1])
            if self.kind=='length_null':
                nullscore=nullscore+ymask.sum(1).clamp_min(1).log()[:,None,None,None]
            score=torch.cat([score,nullscore],-1)
        # Empty-source samples yield no transfer for ordinary attention as well.
        empty=~ymask.any(1)
        if empty.any() and not self.kind.endswith('null'):score=score.masked_fill(empty[:,None,None,None],0.)
        weights=score.softmax(-1)[...,:ny]
        context=(weights@v).transpose(1,2).reshape(b,n,w)
        return x+self.scale*self.o[side](context)

    def forward(self,d,details=False):
        # Sanitization before projections ensures padded garbage has zero influence.
        tm,am=d['tm'],d['am']
        t=self.t(torch.where(tm[...,None],d['t'],0.));a=self.a(torch.where(am[...,None],d['a'],0.))
        t=t*tm[...,None];a=a*am[...,None]
        tp,ap=mean(t,tm),mean(a,am)
        tl=self.th(tp).squeeze(-1);al=self.ah(ap).squeeze(-1)
        if self.kind=='text': pred=tl
        elif self.kind=='audio':pred=al
        else:
            if self.kind not in ('concat',):
                if self.kind.startswith('pooled'):
                    t=tp[:,None].expand_as(t);a=ap[:,None].expand_as(a)
                tt=self.exchange(t,a,tm,am,0);aa=self.exchange(a,t,am,tm,1)
                tp,ap=mean(tt,tm),mean(aa,am)
            pred=self.head(torch.cat([tp,ap],-1)).squeeze(-1)
        return (pred,tl,al) if details else pred

    def loss(self,d,y):
        pred,t,a=self(d,True);loss=F.l1_loss(pred,y)
        if self.kind not in ('text','audio'):loss=loss+.25*(F.l1_loss(t,y)+F.l1_loss(a,y))
        return loss
