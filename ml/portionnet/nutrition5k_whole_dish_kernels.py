"""Check whether nearby-looking real meals need a nonlinear readout once the training gallery grows."""

from itertools import product
import csv
import numpy as np
from scipy.linalg import cho_factor,cho_solve

from . import nutrition5k_real_paired_amounts as study
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


OUTPUT = study.OUTPUT.parent/'real-nonlinear-readout-v1'
FORMS = ('linear','quadratic','smooth','local')
LAMBDAS = (.035,.10,.35)
HEADS = {'grams':('quantity','geometry'),'density':('global',),'direct':('global','quantity','geometry')}


def kernel_parts(x,f,q):
    result = {}
    for name,all_x in x.items():
        raw = all_x[f]
        center = raw.mean(0)
        a = raw-center
        b = all_x[q]-center
        norm = (a*a).sum(1).mean().clip(1.e-8)
        result[name] = (a@a.T/norm,b@a.T/norm,(b*b).sum(1)/norm)
    return result


def kernels(parts,branches):
    k,c,query_diag = (np.mean([parts[b][j] for b in branches],axis=0) for j in range(3))
    diag = k.diagonal()
    dist = np.maximum(diag[:,None]+diag[None,:]-2*k,0.)
    qdist = np.maximum(query_diag[:,None]+diag[None,:]-2*c,0.)
    # Bandwidth comes only from off-diagonal distances among training meals.
    width = np.median(dist[np.triu_indices(len(k),1)]).clip(.01)
    result={'linear':(k,c)}
    for name,sharp in [('smooth',1.),('local',3.)]:
        result[name]=(k+np.exp(-sharp*dist/width),c+np.exp(-sharp*qdist/width))
    # A normalized quadratic term retains the amount through the linear part.
    result['quadratic']=(k+.5*k**2/(1+diag[:,None])/(1+diag[None,:]),
                         c+.5*c**2/(1+query_diag[:,None])/(1+diag[None,:]))
    return result


def predict(x,f,q,y):
    parts = kernel_parts(x,f,q)
    result = {}
    for t,(head,branches) in enumerate(HEADS.items()):
        systems = kernels(parts,branches)
        root = np.sqrt(y[:,t])
        center = root.mean()
        for typ,penalty in product(FORMS,LAMBDAS):
            k,c = systems[typ]
            coefficients = cho_solve(cho_factor(k+penalty*np.eye(len(f)),check_finite=False),
                                     root-center,check_finite=False)
            result[head,typ,penalty] = (center+c@coefficients).clip(0.)**2
    return result


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    cfg=read_json(study.coverage.OUTPUT/'selection.json')
    plan=read_json(study.full.OUTPUT/'training-pool.json')
    train=sorted(plan['old_training']+plan['new_ids'])
    held=cfg['before']+cfg['new_dates']
    ids=train+held
    bank={}
    for folder in (study.plate.OUTPUT,study.coverage.unseen.OUTPUT,study.coverage.OUTPUT,study.full.OUTPUT):
        if sha256(folder/'features.npz')!=read_json(folder/'feature-source.json')['sha256']:
            raise ValueError('Input features have changed.')
        with np.load(folder/'features.npz') as z:
            bank.update({k:{f:z[f][i].astype(float) for f in ('global','quantity','geometry')} for i,k in enumerate(z['ids'].tolist())})
    x={name:np.stack([bank[k][name] for k in ids]) for name in ('global','quantity','geometry')}
    records,invalid=study.real.food_records(set(train))
    assert not invalid and len(set(ids))==len(ids)
    actual=study.mass.targets(train,records)
    dates=np.array([study.real.frame_date(k) for k in train])
    eval_days=np.array([study.real.frame_date(k) for k in held])
    days=np.unique(dates)
    assert not set(days)&set(eval_days)
    runs={}
    for seed in (7,53):
        oof={}
        folds=[]
        for group in np.array_split(np.random.default_rng(seed).permutation(days),5):
            q=np.flatnonzero(np.isin(dates,group))
            f=np.flatnonzero(~np.isin(dates,group))
            forecasts=predict(x,f,q,actual[f])
            for k,p in forecasts.items():
                oof.setdefault(k,np.full(len(train),np.nan))[q]=p
            folds.append(q)
        for k,value in oof.items():
            head,_,_=k
            t=list(HEADS).index(head)
            control=oof[head,'linear',.1]
            loss=abs(value-actual[:,t])
            delta=loss-abs(control-actual[:,t])
            high=actual[:,2]>=np.quantile(actual[:,2],.75)
            runs.setdefault(k,[]).append({'mae':float(loss.mean()),'change':float(delta.mean()),
                'high':float(delta[high].mean()),'folds_better':int(sum(delta[q].mean()<0 for q in folds))})
    choices={}
    for head in HEADS:
        options=[k for k in runs if k[0]==head and all(r['change']<0 and r['high']<=0 and r['folds_better']>=4 for r in runs[k])]
        choices[head]=min(options,key=lambda k:np.mean([r['mae'] for r in runs[k]]),default=(head,'linear',.1))
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'data':sha256(study.full.OUTPUT/'training-pool.json'),
                'training_rows':len(train),'days':len(days),'runs':[{'rule':list(k),'fold_results':r} for k,r in runs.items()],
                'choices':{k:list(v) for k,v in choices.items()}})
    out=predict(x,np.arange(len(train)),np.arange(len(train),len(ids)),actual)
    methods={}
    for rule in ('selected','linear'):
        heads=[out[choices[h] if rule=='selected' else (h,'linear',.1)] for h in HEADS]
        grams,density,direct=heads
        methods[rule]=study.mass.edit(direct,grams,density,density,cfg['blend'])
    dest=OUTPUT/'single-photo-kcal.csv'
    save_csv(dest,[{'dish':k,**{rule:float(p[i]) for rule,p in methods.items()}} for i,k in enumerate(held)])
    with (study.OUTPUT/'single-photo-kcal.csv').open(encoding='utf-8',newline='') as f:
        prior={r['dish']:float(r['full/no-pairs']) for r in csv.DictReader(f)}
    np.testing.assert_allclose(methods['linear'],[prior[k] for k in held],atol=1.e-8)
    labels,invalid=study.real.food_records(set(held))
    keep=np.array([k in labels for k in held])
    t=study.mass.targets([k for k in held if k in labels],labels)[:,2]
    old=np.isin(held,cfg['before'])[keep]
    scores={}
    for tag,g in [('original',old),('unseen',~old),('all',np.ones(len(t),bool))]:
        d=abs(methods['selected'][keep][g]-t[g])-abs(methods['linear'][keep][g]-t[g])
        scores[tag]={'count':int(g.sum()),'by_method':{m:study.real.score(p[keep][g],t[g]) for m,p in methods.items()},
                     'change_kcal':float(d.mean()),'paired_ci95':study.real.by_date_ci(d,eval_days[keep][g])}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'ledger':sha256(dest),'scores':scores,
                'invalid_reference':invalid})
    print(choices,scores,flush=True)


if __name__=='__main__':
    run()
