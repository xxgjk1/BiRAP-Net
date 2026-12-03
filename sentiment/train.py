"""Train masked text/audio fusion heads with validation-only checkpoint selection."""
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
from .model import Fusion
from .controls import SelfFusion, four_bins

def js(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
def csvsave(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def save(p,d):
    q=p.with_suffix('.tmp');torch.save(d,q);q.replace(p)
def seed_all(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def subset(d,ix):return {k:v[ix] for k,v in d.items()}
def state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def metric(p,y):
    p=np.asarray(p).reshape(-1);y=np.asarray(y).reshape(-1);nz=y!=0
    assert p.shape==y.shape and np.isfinite(p).all() and np.isfinite(y).all()
    return dict(mae=float(np.abs(p-y).mean()),corr=float(np.corrcoef(p,y)[0,1]) if p.std()>0 else 0.,
                acc2_nonzero=float(((p[nz]>0)==(y[nz]>0)).mean()),f1_weighted_nonzero=float(f1_score(y[nz]>0,p[nz]>0,average='weighted',zero_division=0)),
                acc2_nonnegative=float(((p>=0)==(y>=0)).mean()),acc7_round=float((np.round(np.clip(p,-3,3))==np.round(np.clip(y,-3,3))).mean()))

@torch.no_grad()
def predict(m,d,batch,device):
    m.eval();out=[]
    for i in range(0,len(d['y']),batch):out.append(m({k:v[i:i+batch].to(device) for k,v in d.items() if k!='y'}).cpu())
    return torch.cat(out).numpy()

def fit(o,kind,seed,tr,va):
    folder=o.out/f'seed_{seed}'/kind;folder.mkdir(parents=True,exist_ok=True)
    seed_all(seed);m=(SelfFusion if kind=="self_read" else Fusion)(kind,tr['t'].shape[-1],tr['a'].shape[-1]).to(o.device)
    if (folder/'selection.json').exists():
        m.load_state_dict(torch.load(folder/'best.pt',map_location=o.device,weights_only=False)['model']);return m.eval()
    optimizer=torch.optim.AdamW(m.parameters(),lr=o.lr,weight_decay=1e-4);g=torch.Generator().manual_seed(seed+100)
    best=float('inf');best_epoch=-1;stale=0;first=0;history=[]
    if (folder/'latest.pt').exists():
        z=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False);m.load_state_dict(z['model']);optimizer.load_state_dict(z['optimizer']);g.set_state(z['batch_rng']);torch.set_rng_state(z['torch_rng']);random.setstate(z['python_rng']);np.random.set_state(z['numpy_rng'])
        if o.device=='cuda':torch.cuda.set_rng_state_all(z['cuda_rng'])
        first=z['epoch']+1;best=z['best'];best_epoch=z['best_epoch'];stale=z['stale'];history=z['history']
    for epoch in range(first,o.epochs+1):
        if stale>=o.patience:break
        m.train();total=0.
        if epoch:
            for ix in torch.randperm(len(tr['y']),generator=g).split(o.batch_size):
                d={k:v[ix].to(o.device) for k,v in tr.items()};optimizer.zero_grad(set_to_none=True);loss=m.loss(d,d['y']);assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);optimizer.step();total+=float(loss.detach())*len(ix)
        mm=metric(predict(m,va,o.batch_size,o.device),va['y'].numpy());better=mm['mae']<best-1e-10
        if better:best=mm['mae'];best_epoch=epoch;stale=0
        elif epoch:stale+=1
        history.append(dict(epoch=epoch,loss=total/len(tr['y']) if epoch else '',**{'val_'+k:v for k,v in mm.items()}))
        z=dict(model=state(m),optimizer=optimizer.state_dict(),epoch=epoch,best=best,best_epoch=best_epoch,stale=stale,history=history,batch_rng=g.get_state(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state_all() if o.device=='cuda' else [])
        save(folder/'latest.pt',z)
        if better:save(folder/'best.pt',dict(model=z['model'],epoch=epoch,validation=mm))
        csvsave(folder/'history.csv',history)
        if epoch%5==0:print('FIT',seed,kind,epoch,'best',best_epoch,round(best,5),flush=True)
    m.train();m.zero_grad(set_to_none=True);d={k:v[:2].to(o.device) for k,v in tr.items()};m.loss(d,d['y']).backward()
    js(folder/'selection.json',dict(epoch=best_epoch,val_mae=best,trained_epochs=history[-1]['epoch'],allocated_parameters=sum(p.numel() for p in m.parameters()),active_parameters=sum(p.numel() for p in m.parameters() if p.grad is not None)))
    m.load_state_dict(torch.load(folder/'best.pt',map_location=o.device,weights_only=False)['model']);print('DONE',seed,kind,round(best,5),flush=True);return m.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.lr, args.epochs, args.patience, args.batch_size = .001, 20, 5, 128
    payload = torch.load(args.cache, map_location="cpu", weights_only=True)
    groups = [set(payload["groups"][s]) for s in ("train","valid","test")]
    if any(groups[i] & groups[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError("Overlapping source videos")
    tr, va = [payload["data"][s] for s in ("train","valid")]
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    for protocol in ("cross","bins","self"):
        args.out = root/protocol
        a,b = (four_bins(tr),four_bins(va)) if protocol=="bins" else (tr,va)
        for seed in (25,42,3407):
            fit(args, "self_read" if protocol=="self" else "temporal_plain", seed, a, b)
