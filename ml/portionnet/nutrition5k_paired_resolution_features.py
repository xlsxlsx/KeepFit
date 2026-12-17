"""Transfer native plate and food features from paired training photos to a single small file."""

import csv
from itertools import product

import numpy as np
from scipy.linalg import solve

from . import nutrition5k_resolution_calibration as calibration
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


previous, model, study = calibration.previous, calibration.model, calibration.study
OUTPUT = previous.OUTPUT.parent / 'real-small-feature-recovery-v1'
GROUPS = {'plate':('geometry',),'amount':('geometry','quantity'),
          'all':('geometry','quantity','global','recipe','mirror-average')}
ARMS = list(product(GROUPS, ('offset','render','conditional'), (.5,1.)))


def transfer(x, paired_native, paired_small, paired_large, small, large, scale):
    # All three renderings of a training dish are paired. Only small and its own enlarged copy enter at inference.
    train_kernel,cross = 0.,0.
    for branch in ('geometry','quantity','mirror-average'):
        left = x[branch][paired_small]
        right = x[branch][small]
        center = left.mean(0)
        left = left-center
        norm=(left*left).sum(1).mean().clip(1.e-10)
        train_kernel += left@left.T/norm/3
        cross += (right-center)@left.T/norm/3
    coeff=solve(train_kernel+2.*np.eye(len(paired_small)),cross.T,assume_a='pos').T
    shifts={}
    for branch,bank in x.items():
        base=bank[paired_small]
        desired=bank[paired_native]-base
        rendered=bank[paired_large]-base
        query_rendered=bank[large]-bank[small]
        a=rendered-rendered.mean(0)
        b=desired-desired.mean(0)
        slope=float((a*b).sum()/max((a*a).sum(),1.e-12))
        slope=np.clip(slope,-1.,1.)
        rest=desired-slope*rendered
        mean=rest.mean(0)
        shifts[branch,'offset']=scale*desired.mean(0)
        shifts[branch,'render']=slope*query_rendered+scale*mean
        shifts[branch,'conditional']=shifts[branch,'render']+scale*(coeff@(rest-mean))
    chunks={b:[] for b in x}
    for group,method,strength in ARMS:
        for b,bank in x.items():
            raw=bank[small]
            estimate=raw+strength*shifts[b,method] if b in GROUPS[group] else raw
            chunks[b].append(estimate)
    return {b:np.concatenate(chunks[b]) for b in x}


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    train,held,_,dates=previous.baseline.images.cohorts()
    plan=read_json(previous.OUTPUT/'image-plan.json')
    probe=np.array([train.index(k) for k in plan['training_probe']])
    assert len(probe)==54 and len(np.unique(dates[probe]))==27
    assert not set(dates)&{study.real.frame_date(k) for k in held}
    cfg=read_json(model.OUTPUT/'training-lock.json')
    records,bad=study.real.food_records(set(train))
    assert not bad
    y=study.mass.targets(train,records)
    x,loc=calibration.read_features(train)
    def position(names,level,tag):
        return np.array([loc[f'{level}/{tag}/{k}'] for k in names])
    def forecasts(f,seen,names,level,q_native=None):
        small,large=[position(names,level,g) for g in ('native-file','canonical')]
        fitnames=[train[i] for i in seen]
        psmall,plarge=[position(fitnames,'0.75',g) for g in ('native-file','canonical')]
        severity=np.clip(np.log(float(level))/np.log(.75),.5,2.)
        estimate=transfer(x,seen,psmall,plarge,small,large,severity)
        appended={b:np.concatenate((v,estimate[b])) for b,v in x.items()}
        start=len(x['global'])
        q=np.r_[small,np.arange(start,len(appended['global']))]
        if q_native is not None:
            q=np.r_[q_native,q]
        p=model.compare(appended,f,q,y,dates,cfg['setup'])[tuple(cfg['locked'])]
        return p.reshape(-1,len(small))
    validation={k:[] for k in ARMS}
    folds={}
    for seed in (47,277):
        days=np.array_split(np.random.default_rng(seed).permutation(np.unique(dates)),5)
        folds[str(seed)]=[list(d) for d in days]
        outcomes={k:[] for k in ARMS}
        for group in days:
            f=np.flatnonzero(~np.isin(dates,group))
            q=probe[np.isin(dates[probe],group)]
            seen=probe[~np.isin(dates[probe],group)]
            p=forecasts(f,seen,[train[ix] for ix in q],'0.75',q_native=q)
            native,baseline=p[:2]
            actual=y[q,2]
            for k,value in zip(ARMS,p[2:],strict=True):
                outcomes[k].append([len(q),float((abs(value-actual)-abs(baseline-actual)).mean()),
                              float((abs(value-native)-abs(baseline-native)).mean())])
        for k in ARMS:
            validation[k].append(np.array(outcomes[k]))
        print('Completed training date split',seed,flush=True)
    def stats(k):
        return np.array([np.average(v[:,1:],weights=v[:,0],axis=0) for v in validation[k]])
    def qualifies(k):
        return (stats(k)<0).all() and all(((v[:,1:]<0).sum(0)>=3).all() for v in validation[k])
    qualified=[k for k in ARMS if qualifies(k)]
    best=min(ARMS,key=lambda k:stats(k).mean(0).sum())
    chosen=min(qualified,key=lambda k:stats(k).mean(0).sum()) if qualified else None
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'parent_features':sha256(previous.OUTPUT/'image-plan.json'),
        'train':len(train),'training_pairs':len(probe),'fit_scale':.75,'train_dishes':plan['training_probe'],
        'base_model_lock':sha256(model.OUTPUT/'training-lock.json'),'date_folds':folds,
        'rule':'minimize summed kcal error and native drift; both means and >=3 of 5 folds improve on each of two seeds',
        'chosen':chosen,'best_joint':best,'held_actuals_used_for_selection':0,
        'methods':{calibration.label(k):{'date_means':stats(k).tolist(),'folds':[v.tolist() for v in validation[k]],
                        'qualified':bool(qualifies(k))} for k in ARMS}})
    print('Locked',chosen,best,flush=True)
    ledger=previous.OUTPUT/'single-photo-predictions.csv'
    assert sha256(ledger)==read_json(previous.OUTPUT/'results.json')['ledger']
    with ledger.open(encoding='utf-8',newline='') as file:
        entries={r['dish']:r for r in csv.DictReader(file)}
    ref=np.array([float(entries[k]['original']) for k in held])
    rec,bad=study.real.food_records(set(held))
    valid=np.array([k in rec for k in held])
    ids=[k for k in held if k in rec]
    actual=study.mass.targets(ids,rec)[:,2]
    d=np.array([study.real.frame_date(k) for k in ids])
    coverage=read_json(study.coverage.OUTPUT/'selection.json')
    high=actual>=np.quantile(y[:,2],.75)
    groups={'all':np.ones(len(actual),bool),'high':high,'other':~high,'old_dates':np.isin(ids,coverage['before']),
            'additional_dates':~np.isin(ids,coverage['before'])}
    out={}
    rows=[]
    for level in previous.LEVELS:
        p=forecasts(np.arange(len(train)),probe,held,str(level))
        raw=p[0]
        np.testing.assert_allclose(raw,[float(entries[k][str(level)+'/small']) for k in held],atol=1.e-8)
        arms={'baseline':raw,'locked':p[1+ARMS.index(chosen)] if chosen else raw,'best':p[1+ARMS.index(best)]}
        out[str(level)]={}
        for arm,value in arms.items():
            pred=value[valid]
            delta=abs(pred-actual)-abs(raw[valid]-actual)
            drift=abs(pred-ref[valid])
            drift_delta=drift-abs(raw[valid]-ref[valid])
            out[str(level)][arm]={g:{'n':int(mask.sum()),**model.source.score(actual[mask],pred[mask]),
                          'drift_kcal':float(drift[mask].mean()),'improved':int((delta[mask]<-1.e-8).sum()),
                          'change_mae_ci95':study.real.by_date_ci(delta[mask],d[mask]),
                          'change_drift_ci95':study.real.by_date_ci(drift_delta[mask],d[mask])} for g,mask in groups.items()}
        rows.extend([{'dish':k,'size':level,'reference':ref[i],'true_kcal':rec[k][0] if k in rec else '',
                      **{arm:v[i] for arm,v in arms.items()}} for i,k in enumerate(held)])
        print('Checked scale',level,out[str(level)]['locked']['all'],flush=True)
    dest=OUTPUT/'single-photo-kcal.csv'
    save_csv(dest,rows)
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'ledger':sha256(dest),'baseline_ledger':sha256(ledger),
          'valid':len(ids),'invalid':bad,'native':model.source.score(actual,ref[valid]),'outcomes':out})


if __name__=='__main__':
    run()
