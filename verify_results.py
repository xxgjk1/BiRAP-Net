"""Verify paired manuscript contrasts and decision changes on CPU from archived data."""
from pathlib import Path
import csv
import json
import numpy as np

E = Path(__file__).resolve().parent / "evidence"
def rows(name):
    with (E / name).open() as f:
        return list(csv.DictReader(f))
def macro(cm):
    denom = cm.sum(-1) + cm.sum(-2)
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    return 100*np.divide(2*diag,denom,out=np.zeros_like(diag,dtype=float),where=denom!=0).mean(-1)
def check(label, estimate, interval, archived):
    np.testing.assert_allclose([estimate,*interval],np.asarray(archived,dtype=float),atol=1e-8,rtol=0)
    print(f"{label:27s} {estimate:+.4f} [{interval[0]:+.4f}, {interval[1]:+.4f}]")
def group_draws(strata):
    rng = np.random.default_rng(20261201)
    draws = np.zeros((5000,len(strata)),dtype=int)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        draws[:,idx] = rng.multinomial(len(idx), np.full(len(idx),1/len(idx)),size=len(draws))
    return draws
def feeding():
    controls = rows('fullres_self_control_v1/paired.csv')
    adapted = rows('feeding_acaf_baseline_20261203_v1/paired.csv')
    for side in ('test','later'):
        with np.load(E/f'feeding_{side}_groups.npz') as z:
            cms, names = z['cm'],z['groups']
        dates = np.array([n.split('__')[0] for n in names])
        for cohort in [side]+(list(np.unique(dates)) if side=='later' else []):
            keep = np.ones(len(names),bool) if cohort==side else dates==cohort
            cm = cms[keep]
            rng_counts = group_draws(dates[keep] if cohort=='later' else np.zeros(sum(keep)))
            obs = macro(cm.sum(0)).mean(1)
            boot = macro(np.einsum('ng,gmsij->nmsij',rng_counts,cm,optimize=True)).mean(-1)
            for j,ref in enumerate(('self_read','fixed4','acaf'),1):
                if ref=='acaf':
                    row, = [r for r in adapted if r['cohort']==cohort and r['metric']=='macro_f1']
                    keys=('delta','low95','high95')
                else:
                    row, = [r for r in controls if (r['cohort'],r['lhs'],r['rhs'],r['metric'])==(cohort,'dense',ref,'macro_f1')]
                    keys=('delta','lo','hi')
                check(f'{cohort} / {ref}',obs[0]-obs[j],np.percentile(boot[:,0]-boot[:,j],[2.5,97.5]),[row[k] for k in keys])
def sentiment():
    control = rows('fullres_self_control_v1/mosei/paired.csv')
    with np.load(E/'mosei_group_index.npz') as z:
        g = z['group_index']
    counts = np.bincount(g)
    draws = group_draws(np.zeros(len(counts)))
    with np.load(E/'mosei_paired_errors.npz') as z:
        for key,ref in [('Self','self_read'),('Bins','fixed4'),('MMML','mmml'),('FUSE-Net','fuse')]:
            if key in ('Self','Bins'):
                row, = [r for r in control if (r['lhs'],r['rhs'],r['metric'])==('dense',ref,'mae')]
            else:
                row = json.loads((E/f'{ref}_paired.json').read_text())
            d = z[key]
            sums = np.bincount(g, weights=d)
            ci = np.percentile((draws@sums)/(draws@counts),[2.5,97.5])
            check('MOSEI / '+key, d.mean(), ci, [row[k] for k in ('delta','lo','hi')])
def restoration():
    folder='feeding_implicit_temporal_full_v1/'
    with np.load(E/folder/'decisions.npz') as z:
        y, group=z['y'],z['group']
        ids, donor_ids = z['indices'], z['donor_indices']
        seeds=(25,42,3407)
        own,donor=[np.stack([z[f'{s}_{kind}'] for s in seeds]) for kind in ('dense','swap')]
    rescued=np.count_nonzero((own==y)&(donor!=y))
    harmed=np.count_nonzero((own!=y)&(donor==y))
    row,=[r for r in rows(folder+'paired.csv') if (r['comparison'],r['metric'])==('dense-swap','macro_f1')]
    assert (rescued,harmed)==(int(row['rescued']),int(row['harmed']))
    names=np.unique(group)
    rng=np.random.default_rng(25)
    ordered = np.concatenate([rng.permutation(np.flatnonzero(group == g)) for g in names])
    donors = np.empty_like(ordered)
    donors[ordered] = np.roll(ordered, max(np.sum(group == g) for g in names))
    np.testing.assert_array_equal(ids[donors], donor_ids)
    assert np.all(group != group[donors]) and len(np.unique(donor_ids)) == len(ids)
    draws=rng.integers(0,len(names),size=(2000,len(names)))
    cm=np.array([[[np.bincount(4*y[group==g]+p[group==g],minlength=16).reshape(4,4) for g in names]
                  for p in pred] for pred in (own,donor)])
    obs=macro(cm.sum(2)).mean(1)
    boot=macro(cm[:,:,draws].sum(3)).mean(1)
    check('Restore own weights',obs[0]-obs[1],np.percentile(boot[0]-boot[1],[2.5,97.5]),[row[k] for k in ('delta_pp','low','high')])
    print(f'{rescued} rescued, {harmed} harmed in {own.size} clip-seed decisions')
if __name__=='__main__':
    from verify_single_query import run
    feeding()
    sentiment()
    restoration()
    run()
