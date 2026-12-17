"""Combine only the calibrated volume changes from two separately frozen single-RGB measurements."""

import csv
from itertools import product
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


ROOT = Path('research/portionnet')
COIN, FOOD, OUT = [ROOT/n for n in ('ecustfd-coin-edge-refinement-v1','ecustfd-food-outline-ruler-v1',
                                   'ecustfd-joint-outline-readout-v1')]


def load(path, digest):
    assert sha256(path)==digest
    with path.open(encoding='utf8',newline='') as stream:
        return list(csv.DictReader(stream))


def align(foods, coins, threshold, mix):
    lookup={(r['id'],r['photo']):r for r in coins}
    assert len(lookup)==len(coins)==len(foods)
    records=[]
    for r in foods:
        c=lookup.pop((r['id'],r['photo']))
        base=float(r['coarse_ml'])
        np.testing.assert_allclose([base,float(r['true_ml'])],[float(c['raw_ml']),float(c['true_ml'])],atol=.001,rtol=0)
        visible=float(c['edge_confidence'])>=threshold
        refined=base+mix*(float(c['edge-0.5-1.0_ml'])-base) if visible else base
        records.append({'id':r['id'],'photo':r['photo'],'ml':float(r['true_ml']), 'automatic_regions':int(r['regions']),
                        'clear_coin':visible,'base_ml':base,'area_ml':float(r['mask-area_ml']),'coin_ml':refined})
    assert not lookup
    return records


def joined(rows, rule):
    when,weight=rule
    for r in rows:
        coin=r['coin_ml']
        valid=r['automatic_regions']==1 and (when=='always' or not r['clear_coin'])
        yield coin*(r['area_ml']/r['base_ml'])**weight if valid else coin


def score(records, predicted, fold_ids=None):
    ids=np.array([r['id'] for r in records])
    unique=sorted(set(ids))
    y=np.array([r['ml'] for r in records])
    coin=np.array([r['coin_ml'] for r in records])
    base=np.array([r['base_ml'] for r in records])
    apes=100*abs(predicted/y-1)
    err=np.array([apes[ids==d].mean() for d in unique])
    def changes(ref):
        delta=100*(abs(ref-y)-abs(predicted-y))/y
        gains=np.array([delta[ids==d].mean() for d in unique])
        draws=np.random.default_rng(51281).integers(len(gains),size=(20000,len(gains)))
        return {'pp':float(gains.mean()),'ci95':np.quantile(gains[draws].mean(1),[.025,.975]).tolist(),
                'drop_largest_gain':float(np.sort(gains)[:-1].mean()),
                'better_folds':None if fold_ids is None else sum(float(gains[np.isin(unique,f)].mean())>1e-8 for f in fold_ids)}
    draws=np.random.default_rng(151281).integers(len(err),size=(20000,len(err)))
    return {'subjects':len(unique),'photos':len(records),'volume_mape':float(err.mean()),
            'volume_ci95':np.quantile(err[draws].mean(1),[.025,.975]).tolist(),'gain_vs_coin':changes(coin),
            'gain_vs_coarse':changes(base),'within20':int((apes<=20).sum())}


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    edge_lock,gate,food_lock=[read_json(p) for p in (COIN/'training-lock.json',COIN/'readout-lock.json',FOOD/'training-lock.json')]
    assert food_lock['selected']=='mask-area' and gate['selected']==[.8,1.]
    rules=list(product(('always','only-when-coin-unclear'),(0.,.25,.5,.75,1.)))
    atomic_json(OUT/'protocol.json',{'source':sha256(__file__), 'coin':sha256(COIN/'readout-lock.json'),
                'outline':sha256(FOOD/'training-lock.json'),'rules':rules,
                'adjustment':'multiply the existing clear-coin volume by a fraction of the outline/coarse volume ratio; require one automatic food mask',
                'selection':'on 94 training subjects use at least 3/4 positive fold differences and improve after best subject is removed, both against clear-coin. Choose lowest mean relative volume error. Default to no additional correction.'})
    readouts=load(COIN/'training-oof.csv',edge_lock['ledger'])
    training=align(load(FOOD/'training-oof.csv',food_lock['training-oof']),readouts,*gate['selected'])
    folds=edge_lock['folds']
    assert sorted(d for f in folds for d in f)==sorted({r['id'] for r in training})
    trials=[]
    for rule in rules:
        trial=score(training,np.array(list(joined(training,rule))),folds)
        trials.append({'rule':rule,'training':trial})
    eligible=[t for t in trials if t['training']['gain_vs_coin']['better_folds']>=3
              and t['training']['gain_vs_coin']['drop_largest_gain']>0 and t['training']['gain_vs_coin']['pp']>0]
    selected=min(eligible,key=lambda t:t['training']['volume_mape'])['rule'] if eligible else ('always',0.)
    atomic_json(OUT/'training-lock.json',{'protocol':sha256(OUT/'protocol.json'),'folds':folds,'selected':selected,'scores':trials})
    scores={}
    edges=read_json(COIN/'results.json')['scores']
    outlines=read_json(FOOD/'results.json')['scores']
    for k,g in [('old40','old-held'),('new11','new-held')]:
        records=align(load(FOOD/(k+'-predictions.csv'),outlines[k]['ledger']),
                      load(COIN/(g+'.csv'),edges[g]['ledger']),*gate['selected'])
        scores[k]={}
        for name,values in [('coarse',[r['base_ml'] for r in records]),('clear-coin',[r['coin_ml'] for r in records]),
                            ('mask-area',[r['area_ml'] for r in records]),('locked',list(joined(records,selected))),
                            ('full-both',list(joined(records,('always',1.))))]:
            for r,v in zip(records,values,strict=True):
                r[name+'_prediction_ml']=v
            scores[k][name]=score(records,np.asarray(values))
        path=OUT/(k+'-predictions.csv')
        save_csv(path,records)
        scores[k]['ledger']=sha256(path)
    atomic_json(OUT/'results.json',{'training-lock':sha256(OUT/'training-lock.json'),'scores':scores})
    print(selected,[(k,{m:round(s['volume_mape'],3) for m,s in v.items() if m!='ledger'}) for k,v in scores.items()])


if __name__=='__main__':
    run()
