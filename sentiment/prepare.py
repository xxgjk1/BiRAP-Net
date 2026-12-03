"""Prepare the aligned MulT MOSEI release from its original verified pickle."""
import argparse
import hashlib
import pickle
from pathlib import Path
import torch
import numpy as np

def prepare(source,cache):
    if cache.exists():
        raise FileExistsError(cache)
    with source.open("rb") as stream:
        digest=hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20),b""):
            digest.update(chunk)
    if digest.hexdigest() != "31007381c01dd346945ed8a64c7321239de5aaf1ef05bf112e952848a823186d":
        raise ValueError("Unexpected release or incomplete download")
    provenance={"sha256":digest.hexdigest()}
    with source.open('rb') as f:p=pickle.load(f)
    print('RAW', {s:{k:getattr(v,'shape',type(v).__name__) for k,v in p[s].items()} for s in p},flush=True)
    data={};ids={};groups={};audit={}
    for s in ('train','valid','test'):
        q=p[s];t=np.asarray(q['text'],dtype=np.float32);a=np.asarray(q['audio'],dtype=np.float32);y=np.asarray(q['labels'],dtype=np.float32).reshape(len(t),-1)
        assert y.shape[1]==1 and t.shape[:2]==a.shape[:2] and t.ndim==3
        # This released aligned sequence uses zero-valued text rows as word padding.
        mask=np.any(t!=0,axis=-1);assert mask.any(1).all() and np.isfinite(t).all() and np.isfinite(y).all()
        bad=int((~np.isfinite(a)).sum());a=np.nan_to_num(a,nan=0.,posinf=0.,neginf=0.)
        a[~mask]=0.;t[~mask]=0.
        rawid=np.asarray(q['id'])
        def dec(x):return x.decode() if isinstance(x,bytes) else str(x)
        # Author id tuples are [source video, segment start, segment end].
        assert rawid.ndim==2 and rawid.shape[1]>=1,rawid.shape
        g=[dec(z[0]) for z in rawid];sid=['|'.join(dec(x) for x in z) for z in rawid]
        assert len(set(sid))==len(sid)
        ids[s]=sid;groups[s]=g
        data[s]=dict(t=torch.from_numpy(t),a=torch.from_numpy(a),tm=torch.from_numpy(mask),am=torch.from_numpy(mask.copy()),y=torch.from_numpy(y[:,0]))
        audit[s]=dict(n=len(y),groups=len(set(g)),audio_nonfinite_replaced=bad,valid_token_min=int(mask.sum(1).min()),valid_token_max=int(mask.sum(1).max()))
    for a,b in [('train','valid'),('train','test'),('valid','test')]:
        assert not set(ids[a])&set(ids[b]),('segment overlap',a,b)
        assert not set(groups[a])&set(groups[b]),('source overlap',a,b)
    stats={}
    for k,m in [('t','tm'),('a','am')]:
        valid=data['train'][k][data['train'][m]];mu=valid.mean(0);std=valid.std(0).clamp_min(1e-5)
        stats[k]=dict(mean=mu,std=std)
        for d in data.values():d[k]=torch.where(d[m][...,None],(d[k]-mu)/std,0.)
    result=dict(data=data,ids=ids,groups=groups,stats=stats,audit=audit,source_sha256=provenance['sha256'])
    torch.save(result,cache)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("cache",type=Path)
    args=parser.parse_args()
    args.cache.parent.mkdir(parents=True,exist_ok=True)
    prepare(args.source,args.cache)
