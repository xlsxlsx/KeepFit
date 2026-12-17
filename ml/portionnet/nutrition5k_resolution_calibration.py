"""Learn a single-small-image calorie correction using native/compressed training pairs."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from . import nutrition5k_native_resolution as previous
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


model, study = previous.model, previous.study
OUTPUT = previous.OUTPUT.parent / 'real-small-image-calibration-v1'
ARMS = tuple(product(('score', 'render', 'appearance'), (0., .25, 1.), (.5, 1.)))


def read_features(train):
    # Read each compressed array once, checking the original extractor receipt.
    banks = {}
    for folder in (study.plate.OUTPUT, study.coverage.unseen.OUTPUT, study.coverage.OUTPUT, study.full.OUTPUT):
        assert sha256(folder / 'features.npz') == read_json(folder / 'feature-source.json')['sha256']
        with np.load(folder / 'features.npz') as cache:
            names = cache['ids'].tolist()
            blocks = {b: cache[b].astype(float) for b in model.source.BRANCHES}
        banks.update({k: {b: block[i] for b,block in blocks.items()} for i,k in enumerate(names)})
    native = {b: np.stack([banks[k][b] for k in train]) for b in model.source.BRANCHES}
    compressed = {}
    cache_dir = previous.OUTPUT / 'image-features'
    assert sha256(cache_dir / 'features.npz') == read_json(cache_dir / 'feature-source.json')['sha256']
    with np.load(cache_dir / 'features.npz') as z:
        ids = z['ids'].tolist()
        compressed.update({b:z[b].astype(float) for b in model.source.BRANCHES})
    for store, bank, names in [(model.recipe.OUTPUT, native, train), (cache_dir, compressed, ids)]:
        assert sha256(store/'food-features.npz') == read_json(store/'features.json')['file']
        with np.load(store/'food-features.npz') as z:
            positions = {k:i for i,k in enumerate(z['ids'].tolist())}
            indices = [positions[k] for k in names]
            a,b = [z[name][indices].astype(float) for name in ('recipe','flipped')]
        bank.update({'recipe':a, 'mirror-average':(a+b)/2})
    return {b:np.concatenate((v,compressed[b])) for b,v in native.items()}, {k:i+len(train) for i,k in enumerate(ids)}


def calibration(x, positions, scores, targets, query, query_scores, severity):
    # Every feature at prediction is computed from the small file. The second rendering is bicubic.
    raw, enlarged = scores
    qraw, qenlarged = query_scores
    # Use kcal as the loss unit. Limit the leverage of extreme training errors.
    def score_features(a,b):
        return np.column_stack((np.log1p(a), (b-a)/np.sqrt(25.+a)))
    u,v = score_features(raw,enlarged), score_features(qraw,qenlarged)
    center = u.mean(0)
    scale = u.std(0).clip(.10)
    u,v = ((a-center)/scale for a in (u,v))
    visual,visual_q = 0.,0.
    for b in ('quantity','mirror-average'):
        z = x[b][positions]
        mean = z.mean(0)
        z = z-mean
        norm = (z*z).sum(1).mean().clip(1.e-9)
        visual += (z @ z.T)/norm/2
        visual_q += ((x[b][query]-mean) @ z.T)/norm/2
    weights={}
    for f,width in [('score',1),('render',2),('appearance',2)]:
        train_kernel = u[:,:width]@u[:,:width].T / width
        query_kernel = v[:,:width]@u[:,:width].T / width
        if f=='appearance':
            train_kernel = (train_kernel+visual)/2
            query_kernel = (query_kernel+visual_q)/2
        cov=train_kernel+(.25*len(u))*np.eye(len(u))
        weights[f]=solve(cov,query_kernel.T,assume_a='pos',check_finite=False).T
    out = {}
    native, actual = targets
    for f, target_mix, amount in ARMS:
        residual = (1-target_mix)*(native-raw)+target_mix*(actual-raw)
        lo,hi=np.quantile(residual,[.05,.95])
        residual=residual.clip(lo,hi)
        offset=np.median(residual)
        change=offset + weights[f]@(residual-offset)
        # Log file size is available from the small input and the training-camera resolution.
        adjustment=severity*amount*change
        bound=np.maximum(12.,.30*qraw)
        out[f,target_mix,amount]=(qraw+np.clip(adjustment,-bound,bound)).clip(0.)
    return out


def label(key):
    return '/'.join(map(str,key))


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    train,held,_,dates=previous.baseline.images.cohorts()
    plan=read_json(previous.OUTPUT/'image-plan.json')
    probe=np.array([train.index(k) for k in plan['training_probe']])
    assert len(probe)==54 and len(np.unique(dates[probe]))==27
    assert not set(train)&set(held) and not set(dates)&{study.real.frame_date(k) for k in held}
    records,issues=study.real.food_records(set(train))
    assert not issues
    actual=study.mass.targets(train,records)
    x,loc=read_features(train)
    frozen=read_json(model.OUTPUT/'training-lock.json')
    def pos(keys,level='0.75',mode='native-file'):
        return np.array([loc[f'{level}/{mode}/{k}'] for k in keys])
    def score(f, indices):
        keys=[train[i] for i in indices]
        q=np.r_[indices,pos(keys),pos(keys,mode='canonical')]
        return model.compare(x,f,q,actual,dates,frozen['setup'])[tuple(frozen['locked'])].reshape(3,-1)
    cv={k:[] for k in ARMS}
    oof=np.zeros((3,len(probe)))
    day_groups=np.array_split(np.random.default_rng(47).permutation(np.unique(dates)),5)
    reference={k:[] for k in ('errors','drifts')}
    for fold,days in enumerate(day_groups):
        training_dates=np.setdiff1d(np.unique(dates),days)
        fi=np.flatnonzero(~np.isin(dates,days))
        fit_probe=np.flatnonzero(np.isin(dates[probe],training_dates))
        q=np.flatnonzero(np.isin(dates[probe],days))
        inner_scores=np.full((3,len(fit_probe)),np.nan)
        for inner in np.array_split(np.random.default_rng(652+fold).permutation(training_dates),4):
            f=fi[~np.isin(dates[fi],inner)]
            v=np.flatnonzero(np.isin(dates[probe[fit_probe]],inner))
            inner_scores[:,v]=score(f,probe[fit_probe[v]])
        assert np.isfinite(inner_scores).all()
        current=score(fi,probe[q])
        oof[:,q]=current
        fp=pos([train[i] for i in probe[fit_probe]])
        qp=pos([train[i] for i in probe[q]])
        estimates=calibration(x,fp,inner_scores[1:],(inner_scores[0],actual[probe[fit_probe],2]),qp,current[1:],1.)
        y=actual[probe[q],2]
        base_error=abs(current[1]-y)
        base_drift=abs(current[1]-current[0])
        reference['errors'].extend(base_error.tolist())
        reference['drifts'].extend(base_drift.tolist())
        for k,p in estimates.items():
            cv[k].append([len(q),float((abs(p-y)-base_error).mean()),float((abs(p-current[0])-base_drift).mean())])
        print('Completed outer date fold',fold+1,flush=True)
    def change(k):
        v=np.array(cv[k])
        return np.average(v[:,1:],weights=v[:,0],axis=0)
    def eligible(k):
        mean=change(k)
        v=np.array(cv[k])[:,1:]
        return bool((mean<0).all() and ((v<0).sum(0)>=3).all())
    qualified=[k for k in ARMS if eligible(k)]
    best=min(ARMS,key=lambda k:float(change(k).sum()))
    choice=min(qualified,key=lambda k:float(change(k).sum())) if qualified else None
    stability=min(ARMS,key=lambda k:change(k)[1])
    locked=OUTPUT/'training-lock.json'
    atomic_json(locked,{'source':sha256(__file__),'source_plan':sha256(previous.OUTPUT/'image-plan.json'),
        'train_pool':len(train),'training_probe':plan['training_probe'],'severity_fit':.75,'unseen_compared_sizes':[.5,.875],
        'base_lock':sha256(model.OUTPUT/'training-lock.json'),'fold_dates':[a.tolist() for a in day_groups],
        'strict_nested_base':'all four inner prediction fits exclude all outer scoring dates',
        'selection':'reduce both kcal MAE and prediction drift on average and in >=3 of 5 date folds each, then minimize sum',
        'mean_original_error_drift':[float(np.mean(reference[k])) for k in ('errors','drifts')],
        'selected':label(choice) if choice else 'unchanged','best_joint':label(best),'best_stability':label(stability),
        'candidates':{label(k):{'fold_count_error_drift':cv[k],'mean':change(k).tolist(),'eligible':eligible(k)} for k in ARMS}})
    print('Locked',choice,best,stability,flush=True)
    receipt=read_json(previous.OUTPUT/'results.json')
    ledger=previous.OUTPUT/'single-photo-predictions.csv'
    assert sha256(ledger)==receipt['ledger']
    with ledger.open(encoding='utf-8',newline='') as f:
        entries={r['dish']:r for r in csv.DictReader(f)}
    assert set(entries)==set(held)
    known,bad=study.real.food_records(set(held))
    valid=np.array([k in known for k in held])
    keys=[k for k in held if k in known]
    y=study.mass.targets(keys,known)[:,2]
    original=np.array([float(entries[k]['original']) for k in held])
    coverage=read_json(study.coverage.OUTPUT/'selection.json')
    dates_test=np.array([study.real.frame_date(k) for k in keys])
    cutoff=np.quantile(actual[:,2],.75)
    masks={'all':np.ones(len(y),dtype=bool),'first_dates':np.isin(keys,coverage['before']),
           'new_dates':~np.isin(keys,coverage['before']),'large_actual':y>=cutoff,'other_actual':y<cutoff}
    outcomes={}
    rows=[]
    for level in previous.LEVELS:
        tag=str(level)
        small,expanded=[np.array([float(entries[k][tag+'/'+col]) for k in held]) for col in ('small','resample')]
        severity=np.clip(np.log(level)/np.log(.75),.5,2.)
        forecasts=calibration(x,pos(plan['training_probe']),oof[1:],(oof[0],actual[probe,2]),pos(held,tag),(small,expanded),severity)
        arms={'no-correction':small,'locked':forecasts[choice] if choice else small,
              'best-joint':forecasts[best],'drift-first':forecasts[stability]}
        outcomes[tag]={}
        for arm,forecast in arms.items():
            p=forecast[valid]
            delta=abs(p-y)-abs(small[valid]-y)
            drift_delta=abs(p-original[valid])-abs(small[valid]-original[valid])
            outcomes[tag][arm]={}
            for name,mask in masks.items():
                outcomes[tag][arm][name]={'n':int(mask.sum()),**model.source.score(y[mask],p[mask]),
                      'drift_kcal':float(abs(p-original[valid])[mask].mean()),
                      'count_improved':int((delta[mask]<-1.e-8).sum()),
                      'change_mae_ci95_kcal':study.real.by_date_ci(delta[mask],dates_test[mask]),
                      'change_drift_ci95_kcal':study.real.by_date_ci(drift_delta[mask],dates_test[mask])}
        rows.extend([{'dish':k,'width_ratio':level,'actual_kcal':known[k][0] if k in known else '',
                      'original':original[i],**{a:p[i] for a,p in arms.items()}} for i,k in enumerate(held)])
    dest=OUTPUT/'single-photo-kcal.csv'
    save_csv(dest,rows)
    atomic_json(OUTPUT/'results.json',{'lock':sha256(locked),'ledger':sha256(dest),'small_baseline_ledger':sha256(ledger),
            'invalid':bad,'high_energy_threshold_from_training':cutoff,'valid':len(keys),'days':len(np.unique(dates_test)),
            'original_unmodified':model.source.score(y, original[valid]),'outcomes':outcomes})
    print({level:{k:round(v['all']['wape_pct'],3) for k,v in options.items()} for level,options in outcomes.items()},flush=True)


if __name__=='__main__':
    run()
