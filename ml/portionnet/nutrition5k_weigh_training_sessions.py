"""Reduce the influence of repeated captures of one meal or one cooking day while fitting a single RGB model."""

from itertools import product
import csv
import numpy as np
from scipy.linalg import cho_factor,cho_solve

from . import nutrition5k_real_recipe_camera as recipe
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


kernels,study=recipe.kernels,recipe.study
OUTPUT=study.OUTPUT.parent/'real-training-session-weight-v1'


def meal_numbers(train,edges):
    parent={k:k for k in train}
    def find(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    for a,b in edges:
        if a in parent and b in parent:
            parent[find(b)]=find(a)
    return [find(k) for k in train]


def weights(dates,groups):
    out={'uniform':np.ones(len(groups))}
    for name,labels in [('day',dates),('meal',groups)]:
        _,inv,counts=np.unique(labels,return_counts=True,return_inverse=True)
        for power in (.5,1.):
            w=counts[inv].astype(float)**(-power)
            out[f'{name}/{power}']=w/w.mean()
    w=np.sqrt(out['day/1.0']*out['meal/1.0'])
    out['day-and-meal']=w/w.mean()
    return out


def predict(x,fit,q,y,params,food,groups,dates):
    p=kernels.kernel_parts(x,fit,q)
    unit=weights(dates[fit],groups[fit])
    heads={}
    for t,head in enumerate(kernels.HEADS):
        _,kind,ridge=params[head]
        K,Q=kernels.kernels(p,kernels.HEADS[head])[kind]
        if food[head][1]!='reference':
            _,name,blend=food[head]
            a,b=kernels.kernels(p,(name,))[kind]
            K,Q=(1.-blend)*K+blend*a,(1.-blend)*Q+blend*b
        root=np.sqrt(y[:,t])
        for name,w in unit.items():
            # Exact weighted ridge, centering the intercept and kernel in the same metric.
            normalized=w/w.sum()
            col=normalized@K
            offset=float(col@normalized)
            k=K-col[None,:]-col[:,None]+offset
            qq=Q-col[None,:]-(Q@normalized)[:,None]+offset
            mu=float(normalized@root)
            alpha=cho_solve(cho_factor(k+np.diag(ridge/w),check_finite=False),root-mu,check_finite=False)
            heads[head,name]=(mu+qq@alpha).clip(0.)**2
            # The previous readout centered the nonlinear kernel's inputs, not its implicit feature space.
            if name=='uniform':
                alpha=cho_solve(cho_factor(K+ridge*np.eye(len(w)),check_finite=False),root-mu,check_finite=False)
                heads[head,'reference']=(mu+Q@alpha).clip(0.)**2
    return heads


def run():
    plan=read_json(study.full.OUTPUT/'training-pool.json')
    cfg=read_json(study.coverage.OUTPUT/'selection.json')
    train=sorted(plan['old_training']+plan['new_ids'])
    held=cfg['before']+cfg['new_dates']
    ids=train+held
    bank={}
    for folder in (study.plate.OUTPUT,study.coverage.unseen.OUTPUT,study.coverage.OUTPUT,study.full.OUTPUT):
        if sha256(folder/'features.npz')!=read_json(folder/'feature-source.json')['sha256']:
            raise ValueError('Archived source images changed.')
        with np.load(folder/'features.npz') as z:
            bank.update({k:{n:z[n][i].astype(float) for n in ('global','quantity','geometry')} for i,k in enumerate(z['ids'].tolist())})
    x={n:np.stack([bank[k][n] for k in ids]) for n in ('global','quantity','geometry')}
    if sha256(recipe.OUTPUT/'food-features.npz')!=read_json(recipe.OUTPUT/'features.json')['file']:
        raise ValueError('Recipe image descriptors changed.')
    with np.load(recipe.OUTPUT/'food-features.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        x['recipe']=z['recipe'].astype(float)
        x['mirror-average']=(x['recipe']+z['flipped'].astype(float))/2.
    params=read_json(kernels.OUTPUT/'training-lock.json')['choices']
    food=read_json(recipe.OUTPUT/'training-lock.json')['choices']
    edges=read_json(study.OUTPUT/'training-lock.json')['edges']
    groups=np.array(meal_numbers(train,edges))
    dates=np.array([study.real.frame_date(k) for k in train])
    ed=np.array([study.real.frame_date(k) for k in held])
    assert not set(ed)&set(dates)
    rec,_=study.real.food_records(set(train))
    actual=study.mass.targets(train,rec)
    runs={}
    for seed in (7,53):
        oof={}
        folds=[]
        for ds in np.array_split(np.random.default_rng(seed).permutation(np.unique(dates)),5):
            m=np.isin(dates,ds)
            f,q=np.flatnonzero(~m),np.flatnonzero(m)
            pred=predict(x,f,q,actual[f],params,food,groups,dates)
            for k,v in pred.items():
                oof.setdefault(k,np.full(len(train),np.nan))[q]=v
            folds.append(q)
        for k,v in oof.items():
            head,method=k
            t=list(kernels.HEADS).index(head)
            err=abs(v-actual[:,t])
            delta=err-abs(oof[head,'reference']-actual[:,t])
            high=actual[:,2]>=np.quantile(actual[:,2],.75)
            runs.setdefault(k,[]).append({'mae':float(err.mean()),'diff':float(delta.mean()),
                'largest':float(delta[high].mean()),'folds':int(sum(delta[q].mean()<0 for q in folds))})
    choices={}
    for h in kernels.HEADS:
        eligible=[k for k,trials in runs.items() if k[0]==h and all(r['diff']<0 and r['largest']<=0 and r['folds']>=4 for r in trials)]
        choices[h]=min(eligible,key=lambda k:np.mean([r['mae'] for r in runs[k]]),default=(h,'reference'))
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'parent':sha256(recipe.OUTPUT/'training-lock.json'),'choices':choices,
                'folds':[{'option':k,'results':v} for k,v in runs.items()],'training_meals_or_unlinked_frames':len(np.unique(groups)),
                'maximum_linked_frames':int(np.max(np.unique(groups,return_counts=True)[1]))})
    heads=predict(x,np.arange(len(train)),np.arange(len(train),len(ids)),actual,params,food,groups,dates)
    out={}
    for name in ('reference','uniform','selected'):
        g,d,p=[heads[choices[h] if name=='selected' else (h,name)] for h in kernels.HEADS]
        out[name]=study.mass.edit(p,g,d,d,cfg['blend'])
    with (recipe.OUTPUT/'single-photo-kcal.csv').open(encoding='utf-8',newline='') as f:
        ref={r['dish']:float(r['locked']) for r in csv.DictReader(f)}
    np.testing.assert_allclose(out['reference'],[ref[k] for k in held],atol=1.e-8)
    dest=OUTPUT/'single-photo-kcal.csv'
    save_csv(dest,[{'dish':k,**{n:v[i] for n,v in out.items()}} for i,k in enumerate(held)])
    target,invalid=study.real.food_records(set(held))
    keep=np.array([k in target for k in held])
    y=study.mass.targets([k for k in held if k in target],target)[:,2]
    old=np.isin(held,cfg['before'])[keep]
    scores={}
    for n,g in [('original',old),('unseen',~old),('all',np.ones(len(y),bool))]:
        scores[n]={}
        for key,p in out.items():
            v=p[keep][g]
            diff=abs(v-y[g])-abs(out['reference'][keep][g]-y[g])
            scores[n][key]={**study.real.score(v,y[g]),'paired_mae_ci95':study.real.by_date_ci(diff,ed[keep][g])}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'ledger':sha256(dest),'scores':scores,'invalid':invalid})
    print(choices,scores['all']['selected'],flush=True)


if __name__=='__main__':
    run()
