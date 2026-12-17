"""Teach an RGB calorie model how much comes from each macronutrient or high-energy ingredient group."""

import csv
from collections import Counter
from itertools import product
import numpy as np
from scipy.linalg import cho_factor,cho_solve

from . import nutrition5k_whole_dish_kernels as kernels
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


study=kernels.study
OUTPUT=study.OUTPUT.parent/'real-energy-parts-v1'


def composition_records(wanted):
    rows={}
    for file in sorted(study.real.PILOT.glob('dish_metadata_cafe*.csv')):
        with file.open(encoding='utf-8',newline='') as stream:
            for r in csv.reader(stream):
                if r[0] in wanted:
                    assert r[0] not in rows
                    rows[r[0]]=(float(r[1]),np.array(r[3:6],float),
                               [(int(r[j].split('_')[-1]),r[j+1].lower(),float(r[j+3])) for j in range(6,len(r),7)])
    assert rows.keys()==wanted
    return rows


def portions(rows,kind):
    frequency=Counter(ingredient for _,_,parts in rows for ingredient,_,kcal in parts if kcal>0)
    common={ing:j for j,(ing,_) in enumerate(frequency.most_common(24))}
    width={'macros':4,'fat-additions':3,'ingredients':len(common)+1}[kind]
    values=np.zeros((len(rows),width))
    for i,(energy,macros,parts) in enumerate(rows):
        if kind=='macros':
            contributions=macros*np.array([9.,4.,4.])
            if contributions.sum()>0.:
                values[i,:3]=energy*contributions/contributions.sum()
            else:
                values[i,3]=energy
        else:
            for ingredient,name,kcal in parts:
                if kind=='ingredients':
                    j=common.get(ingredient,len(common))
                else:
                    fatty=any(s in name for s in ('oil','butter','mayonnaise','dressing','vinaigrette','margarine'))
                    nuts=any(s in name for s in ('almond','pecan','nut','peanut','seed','cheese'))
                    j=0 if fatty else 1 if nuts else 2
                values[i,j]+=kcal
            values[i]*=energy/values[i].sum()
    np.testing.assert_allclose(values.sum(1),[r[0] for r in rows],rtol=1.e-8)
    return values


def proposals(x,f,q,r,physical,params):
    parts=kernels.kernel_parts(x,f,q)
    estimates={}
    for t,h in enumerate(kernels.HEADS):
        _,form,penalty=params[h]
        K,Q=kernels.kernels(parts,kernels.HEADS[h])[form]
        if h=='direct':
            direct_K,direct_Q=K,Q
        A=cho_factor(K+penalty*np.eye(len(f)),check_finite=False)
        y=np.sqrt(physical[:,t])
        estimates[h]=(y.mean()+Q@cho_solve(A,y-y.mean(),check_finite=False)).clip(0.)**2
    grams,density,direct=[estimates[h] for h in kernels.HEADS]
    baseline=study.mass.edit(direct,grams,density,density,('both','all',.125))
    ops={}
    for ridge in (.1,.5):
        ops[ridge]=cho_solve(cho_factor(direct_K+ridge*np.eye(len(f)),check_finite=False),direct_Q.T,check_finite=False).T
    output={'reference':baseline}
    for kind,penalty in product(('macros','fat-additions','ingredients'),ops):
        y=portions(r,kind)
        for exponent in (.5,.75):
            target=y**exponent
            means=target.mean(0)
            subtotal=((means+ops[penalty]@(target-means)).clip(0.)**(1./exponent)).sum(1)
            delta=np.log(subtotal.clip(.1)/baseline.clip(.1)).clip(-.7,.7)
            for step in (.25,.5,1.):
                output[f'{kind}/{penalty}/{exponent}/{step}']=baseline*np.exp(step*delta)
    return output


def run():
    params=read_json(kernels.OUTPUT/'training-lock.json')['choices']
    plan=read_json(study.full.OUTPUT/'training-pool.json')
    cfg=read_json(study.coverage.OUTPUT/'selection.json')
    train=sorted(plan['old_training']+plan['new_ids'])
    held=cfg['before']+cfg['new_dates']
    dates=np.array([study.real.frame_date(k) for k in train])
    eval_days=np.array([study.real.frame_date(k) for k in held])
    assert not set(dates)&set(eval_days)
    bank={}
    for folder in (study.plate.OUTPUT,study.coverage.unseen.OUTPUT,study.coverage.OUTPUT,study.full.OUTPUT):
        path=folder/'features.npz'
        if sha256(path)!=read_json(folder/'feature-source.json')['sha256']:
            raise ValueError('Input features changed.')
        with np.load(path) as z:
            bank.update({k:{n:z[n][i].astype(float) for n in ('global','quantity','geometry')} for i,k in enumerate(z['ids'].tolist())})
    x={n:np.stack([bank[k][n] for k in train+held]) for n in ('global','quantity','geometry')}
    nutrition=composition_records(set(train))
    labels,_=study.real.food_records(set(train))
    physical=study.mass.targets(train,labels)
    y=physical[:,2]
    runs={}
    for seed in (7,53):
        oof={}
        folds=[]
        for group in np.array_split(np.random.default_rng(seed).permutation(np.unique(dates)),5):
            held_fold=np.isin(dates,group)
            q=np.flatnonzero(held_fold)
            f=np.flatnonzero(~held_fold)
            p=proposals(x,f,q,[nutrition[train[i]] for i in f],physical[f],params)
            for key,v in p.items():
                oof.setdefault(key,np.full(len(train),np.nan))[q]=v
            folds.append(q)
        for key,v in oof.items():
            err=abs(v-y)
            delta=err-abs(oof['reference']-y)
            runs.setdefault(key,[]).append({'mae':float(err.mean()),'delta':float(delta.mean()),
                'large':float(delta[y>=np.quantile(y,.75)].mean()),'folds':sum(float(delta[f].mean())<0 for f in folds)})
    choices={}
    for name in ('all','macros','fat-additions','ingredients'):
        eligible=[k for k,v in runs.items() if (name=='all' or k.startswith(name+'/')) and
                  all(r['delta']<0 and r['large']<=0 and r['folds']>=4 for r in v)]
        choices[name]=min(eligible,key=lambda k:np.mean([r['mae'] for r in runs[k]]),default='reference')
    choices['nonzero']=min((k for k in runs if k!='reference'),key=lambda k:np.mean([r['mae'] for r in runs[k]]))
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'parent':sha256(kernels.OUTPUT/'training-lock.json'),
                'choices':choices,'runs':runs,'training_dishes':len(train),'training_days':len(set(dates))})
    out=proposals(x,np.arange(len(train)),np.arange(len(train),len(train)+len(held)),[nutrition[k] for k in train],physical,params)
    with (kernels.OUTPUT/'single-photo-kcal.csv').open(encoding='utf-8',newline='') as stream:
        ref={r['dish']:float(r['selected']) for r in csv.DictReader(stream)}
    np.testing.assert_allclose(out['reference'],[ref[k] for k in held],atol=1.e-8)
    path=OUTPUT/'single-photo-kcal.csv'
    save_csv(path,[{'dish':k,**{n:out[c][i] for n,c in choices.items()}} for i,k in enumerate(held)])
    target,invalid=study.real.food_records(set(held))
    valid=np.array([k in target for k in held])
    truth=study.mass.targets([k for k in held if k in target],target)[:,2]
    orig=np.isin(held,cfg['before'])[valid]
    scores={}
    for key,g in [('original',orig),('unseen',~orig),('all',np.ones(len(truth),bool))]:
        scores[key]={}
        for name,c in choices.items():
            v=out[c][valid][g]
            d=abs(v-truth[g])-abs(out['reference'][valid][g]-truth[g])
            scores[key][name]={**study.real.score(v,truth[g]),'vs_reference_ci95':study.real.by_date_ci(d,eval_days[valid][g])}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'scores':scores,'ledger':sha256(path),'invalid':invalid})
    print(choices,scores['all']['all'],flush=True)


if __name__=='__main__':
    run()
