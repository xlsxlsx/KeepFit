"""Fit amount and recipe density as separate targets on real dated meals and test their product."""

import csv
from itertools import product
import numpy as np

from . import nutrition5k_plate_area_energy as plate
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


OUTPUT = plate.OUTPUT.parent/'real-mass-density-v1'


def targets(keys,records):
    grams = np.array([sum(v[0] for v in records[k][1].values()) for k in keys])
    energy = np.array([records[k][0] for k in keys])
    return np.column_stack((grams,energy/grams,energy))


def edit(direct,grams,density,second,rule):
    mode,gate,step = rule
    difference = np.log((grams*density).clip(.1)/direct.clip(.1)).clip(-.7,.7)
    if mode=='only-up':
        difference = difference.clip(min=0.)
    if mode=='only-down':
        difference = difference.clip(max=0.)
    if gate=='agree':
        other = np.log((grams*second).clip(.1)/direct.clip(.1))
        difference = np.where(other*difference>0,np.sign(difference)*np.minimum(abs(difference),abs(other)),0.)
    return direct*np.exp(step*difference)


def run():
    real = plate.real
    protocol = read_json(real.OUTPUT/'training-lock.json')
    prev = read_json(plate.OUTPUT/'training-lock.json')
    cache = plate.OUTPUT/'features.npz'
    if sha256(cache)!=prev['features']:
        raise ValueError('Photo feature provenance changed.')
    with np.load(cache) as z:
        ordered = z['ids'].tolist()
        features = {k:z[k].astype(float) for k in plate.BRANCHES}
    order = {k:i for i,k in enumerate(ordered)}
    train_ids = protocol['input_sets']['expanded']['train_ids']
    test_ids = protocol['eval_ids']
    fit = np.array([order[k] for k in train_ids])
    test = np.array([order[k] for k in test_ids])
    dates = np.array([real.frame_date(k) for k in train_ids])
    test_dates = np.array([real.frame_date(k) for k in test_ids])
    if set(dates)&set(test_dates):
        raise ValueError('Split overlap.')
    train_records,excluded = real.food_records(set(train_ids))
    assert not excluded
    y = targets(train_ids,train_records)
    agents = ['grams','density','direct']
    oof = {tag:{} for tag in agents}
    for day in np.unique(dates):
        f = dates!=day
        h = ~f
        for t,tag in enumerate(agents):
            predictions = plate.suggest(features,fit[f],fit[h],y[f,t])
            for key,v in predictions.items():
                if not key.startswith('wrong-location/'):
                    oof[tag].setdefault(key,np.full(len(fit),np.nan))[h] = v
    choices,quality = {},{}
    for t,tag in enumerate(agents):
        scores = {k:float(abs(v-y[:,t]).mean()) for k,v in oof[tag].items()}
        quality[tag] = scores
        choices[tag] = min(scores,key=scores.get)
    if choices['direct']!=prev['choices']['selected']:
        raise ValueError('Whole-dish refit no longer reproduces the locked choice.')
    second = min((k for k in quality['density'] if k.split('/')[0]!=choices['density'].split('/')[0]),
                 key=quality['density'].get)
    def predicted(all_predictions):
        return tuple(all_predictions[t][choices[t]] for t in agents)
    gram,kcal_g,direct = predicted(oof)
    trials = []
    high = y[:,2]>=np.quantile(y[:,2],.75)
    for rule in product(('both','only-up','only-down'),('all','agree'),(.125,.375,.75,1.)):
        p = edit(direct,gram,kcal_g,oof['density'][second],rule)
        change = abs(p-y[:,2])-abs(direct-y[:,2])
        day_losses = [float(change[dates==d].mean()) for d in np.unique(dates)]
        best_day = np.unique(dates)[np.argmin([change[dates==d].sum() for d in np.unique(dates)])]
        eligible = (change.mean()<0 and change[dates!=best_day].mean()<0 and change[high].mean()<=0
                    and sum(e<0 for e in day_losses)>len(day_losses)/2)
        trials.append({'rule':list(rule),'eligible':bool(eligible),'mean':float(change.mean()),
            'upper_quarter_kcal':float(change[high].mean()),'days_improved':sum(e<0 for e in day_losses)})
    best = min((r for r in trials if r['eligible']),key=lambda r:r['mean'],default=None)
    nonzero = min(trials,key=lambda r:r['mean'])
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'previous':sha256(plate.OUTPUT/'training-lock.json'),'source':sha256(__file__),
                'code_choices':choices,'second_density':second,'oof_mae':quality,'correction':best,
                'best_nonzero':nonzero,'trials':trials,'days':len(set(dates))})
    estimates = {tag:plate.suggest(features,fit,test,y[:,t]) for t,tag in enumerate(agents)}
    grams,density,direct = predicted(estimates)
    with (plate.OUTPUT/'real-dish-kcal.csv').open(encoding='utf-8',newline='') as stream:
        lookup = {r['dish_id']:float(r['selected']) for r in csv.DictReader(stream)}
    np.testing.assert_allclose(direct,[lookup[k] for k in test_ids],rtol=1.e-10)
    measured,excluded = real.food_records(set(test_ids))
    assert not excluded
    truth = targets(test_ids,measured)
    kcal = truth[:,2]
    methods = {'direct':direct,'grams-times-density':grams*density,'true-grams':truth[:,0]*density,
               'true-density':grams*truth[:,1]}
    for tag,selection in [('locked',best),('nonzero',nonzero)]:
        methods[tag] = direct.copy() if selection is None else edit(direct,grams,density,estimates['density'][second],selection['rule'])
    _,pools,_,_,_ = real.cohorts()
    groups = {'all':np.ones(len(kcal),bool),'external':np.array([bool(pools[k].intersection(real.EXTERNAL)) for k in test_ids]),
              'large-kcal':kcal>=np.quantile(y[:,2],.75)}
    stats = {}
    for key,g in groups.items():
        values = {}
        for t,p in enumerate((grams,density)):
            reference = np.median(y[:,t])
            change = abs(p[g]-truth[g,t])-abs(reference-truth[g,t])
            values[agents[t]] = {'mae':float(abs(p[g]-truth[g,t]).mean()),'median_prior_mae':float(abs(reference-truth[g,t]).mean()),
                       'paired_difference_ci95':real.by_date_ci(change,test_dates[g])}
        for name,p in methods.items():
            delta = abs(p[g]-kcal[g])-abs(direct[g]-kcal[g])
            values[name] = {**real.score(p[g],kcal[g]),'paired_change_ci95':real.by_date_ci(delta,test_dates[g])}
        stats[key] = {'n':int(g.sum()),'methods':values}
    dest = OUTPUT/'real-three-estimates.csv'
    save_csv(dest,[{'dish_id':k,'date':test_dates[i],'true_grams':truth[i,0],'true_kcal_g':truth[i,1],'true_kcal':kcal[i],
                    'estimated_g':grams[i],'estimated_kcal_g':density[i],**{n:v[i] for n,v in methods.items()}}
                   for i,k in enumerate(test_ids)])
    atomic_json(OUTPUT/'results.json',{'lock_hash':sha256(lock),'outcomes':stats,'ledger_sha256':sha256(dest)})
    print(choices,best,stats['all']['methods']['locked'],flush=True)


if __name__=='__main__':
    run()
