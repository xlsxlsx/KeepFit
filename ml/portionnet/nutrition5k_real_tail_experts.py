"""Use single-photo confidence to route only reliably high- or low-energy dishes to specialists."""

import csv
from itertools import product
import numpy as np

from . import nutrition5k_real_portion_tail as tail
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUTPUT = tail.OUTPUT/'specialists'


def specialized(grams, y, f, h, bounds, shuffle):
    cfg = read_json(tail.parent.OUTPUT/'training-lock.json')
    cuts = np.quantile(y[f,2],[.25,.75])
    ranks = y[f,2].copy()
    if shuffle:
        ranks = np.random.default_rng(729).permutation(ranks)
    pools = (f[ranks<=cuts[0]],f[ranks>=cuts[1]])
    def estimate(ix):
        pr = tail.base_readout(grams,y,ix,h,cfg)[:,0]
        return pr
    return {name:(estimate(ix),y[ix,2]) for name,ix in zip(('low','high'),pools,strict=True)}


def suggest(oof,y,q,est):
    probabilities = tail.tail_probes(oof,y,q)
    p0 = q[:,0]
    changes = {}
    for name in ('low','high'):
        predictions, observed = est[name]
        signs = 1. if name=='high' else -1.
        changes[name,'trained'] = signs*(signs*(predictions-p0)).clip(0.,150.)
        # A highly confident classification alone supplies only a range of typical kcal.
        endpoint = np.quantile(observed,.25 if name=='high' else .75)
        changes[name,'bound'] = signs*(signs*(endpoint-p0)).clip(0.,150.)
        changes[name,'signed'] = (predictions-p0).clip(-150.,150.)
    out = {}
    for gate,mode,confidence,step in product(('low','high','both'),('trained','bound','signed'),(.5,.75),(.125,.375,.75)):
        deltas = []
        for label in ('low','high'):
            if gate in (label,'both'):
                deltas.append(changes[label,mode]*(probabilities[label][1]>confidence))
        out[f'{gate}/{mode}/{confidence}/{step}'] = (p0+step*sum(deltas)).clip(0.)
    return out,{k:v[1] for k,v in probabilities.items()}


def run():
    parent = tail.parent
    real = parent.plate.real
    old = parent.OUTPUT/'training-lock.json'
    old_csv = parent.OUTPUT/'real-three-estimates.csv'
    cfg = read_json(old)
    receipt = read_json(parent.OUTPUT/'results.json')
    assert sha256(old)==receipt['lock_hash'] and sha256(old_csv)==receipt['ledger_sha256']
    proto = read_json(real.OUTPUT/'training-lock.json')
    train_keys,held_keys = proto['input_sets']['expanded']['train_ids'],proto['eval_ids']
    keys = train_keys+held_keys
    dates = np.array([real.frame_date(k) for k in train_keys])
    held_dates = np.array([real.frame_date(k) for k in held_keys])
    assert not set(dates)&set(held_dates) and len(set(keys))==len(keys)
    feats = parent.plate.OUTPUT/'features.npz'
    assert sha256(feats)==read_json(parent.plate.OUTPUT/'training-lock.json')['features']
    with np.load(feats) as z:
        pos = {k:i for i,k in enumerate(z['ids'])}
        ix = [pos[k] for k in keys]
        kernels = {}
        for field in ('global','food-mean','quantity','geometry'):
            source = z[field][ix].astype(float)
            kernels[field] = source@source.T
    labels,missing = real.food_records(set(train_keys))
    assert not missing
    y = parent.targets(train_keys,labels)
    bounds = np.quantile(y[:,2],[.25,.75])
    tr = np.arange(len(y))
    held = len(tr)+np.arange(len(held_keys))
    days = np.unique(dates)
    base = np.zeros((len(tr),4))
    double = {}
    for j,day in enumerate(days):
        hold = dates==day
        base[hold] = tail.base_readout(kernels,y,tr[~hold],tr[hold],cfg)
        for other in days[j+1:]:
            mask = hold|(dates==other)
            double[day,other] = (tr[mask],tail.base_readout(kernels,y,tr[~mask],tr[mask],cfg))
    trials = {}
    for day in days:
        f,h = tr[dates!=day],tr[dates==day]
        predictors = np.full_like(base,np.nan)
        for other in days:
            if day!=other:
                ids,value = double[tuple(sorted((day,other)))]
                which = dates[ids]==other
                predictors[ids[which]] = value[which]
        assert np.isfinite(predictors[f]).all()
        estimates = specialized(kernels,y,f,h,bounds,False)
        proposed,_ = suggest(predictors[f],y[f,2],base[h],estimates)
        for key,v in proposed.items():
            trials.setdefault(key,np.full(len(tr),np.nan))[h] = v
    score = tail.grouped_metrics(base[:,0],trials,y[:,2],dates,bounds)
    eligible = [k for k,v in score.items() if v['eligible']]
    best = lambda arr:min(arr,key=lambda k:score[k]['kcal_change'],default=None)
    chosen = {'locked':best(eligible),'training-best':best(score)}
    for gate in ('low','high','both'):
        chosen[gate+'-locked'] = best(k for k in eligible if k.startswith(gate+'/'))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'parent':sha256(old),'choices':chosen,'scores':score,
                      'nested_train_dates':len(days),'base_helper':sha256(tail.__file__)})
    query = tail.base_readout(kernels,y,tr,held,cfg)
    with old_csv.open(encoding='utf-8',newline='') as stream:
        previous = {r['dish_id']:float(r['locked']) for r in csv.DictReader(stream)}
    np.testing.assert_allclose(query[:,0],[previous[k] for k in held_keys],rtol=1.e-9,atol=1.e-8)
    new,confidence = suggest(base,y[:,2],query,specialized(kernels,y,tr,held,bounds,False))
    scrambled,_ = suggest(base,y[:,2],query,specialized(kernels,y,tr,held,bounds,True))
    outputs = {'parent':query[:,0]}|{label:new[k] if k else query[:,0] for label,k in chosen.items()}
    control_key = chosen['locked'] or chosen['training-best']
    outputs['same-rule-scrambled-labels'] = scrambled[control_key]
    labels,missing = real.food_records(set(held_keys))
    assert not missing
    actual = parent.targets(held_keys,labels)[:,2]
    _,pools,_,_,_ = real.cohorts()
    groups = {'all':np.ones(len(held),bool),'external':np.array([bool(pools[k].intersection(real.EXTERNAL)) for k in held_keys]),
              'true-low':actual<=bounds[0],'true-high':actual>=bounds[1]}
    outcome = {}
    for group,m in groups.items():
        counts = {}
        for key,value in outputs.items():
            change = abs(value[m]-actual[m])-abs(query[m,0]-actual[m])
            counts[key] = {**real.score(value[m],actual[m]),'change_vs_parent':float(change.mean()),
                           'changed_dishes':int((abs(value[m]-query[m,0])>1e-8).sum()),
                           'ci95_change':real.by_date_ci(change,held_dates[m])}
        outcome[group] = {'n':int(m.sum()),'methods':counts}
    ledger = OUTPUT/'specialist-kcal.csv'
    save_csv(ledger,[{'dish_id':k,'date':held_dates[i],'measured_kcal':actual[i],
                       **{name:float(v[i]) for name,v in outputs.items()},
                       **{tag+'_probability':float(probs[i]) for tag,probs in confidence.items()}}
                      for i,k in enumerate(held_keys)])
    atomic_json(OUTPUT/'results.json',{'training_lock':sha256(lock),'ledger_sha256':sha256(ledger),
                'metrics':outcome,'scrambled_compares_to':'locked' if chosen['locked'] else 'training-best'})
    print(chosen)
    print({k:{j:round(m['mae_kcal'],3) for j,m in v['methods'].items()} for k,v in outcome.items()})


if __name__=='__main__':
    run()
