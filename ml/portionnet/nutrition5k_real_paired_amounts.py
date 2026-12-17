"""Fit absolute meal quantities and observed differences between successive weighed additions."""

import csv
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg import cho_factor,cho_solve
import torch

from . import nutrition5k_full_training_days as full
from . import nutrition5k_unchanged_pairs as increments
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


coverage = full.coverage
mass = coverage.mass
plate,real = mass.plate,mass.plate.real
OUTPUT = full.OUTPUT.parent/'real-paired-amounts-v1'
WEIGHTS = (.5,2.)


def source_pairs(foods):
    chronological,snapshots = increments.source_snapshots(set(foods))
    edges = []
    for left,right in pairwise(chronological):
        if left not in snapshots or right not in snapshots or real.frame_date(left)!=real.frame_date(right):
            continue
        seconds = increments.timestamp(right)-increments.timestamp(left)
        if 0<seconds<=increments.MAX_SECONDS and increments.match_added(snapshots[left],snapshots[right]) is not None:
            edges.append((left,right))
    return edges


def incidence(train,edges,shuffle):
    index = {k:i for i,k in enumerate(train)}
    relevant = [(index[a],index[b]) for a,b in edges if a in index and b in index]
    a,b = np.asarray(relevant,dtype=int).reshape(-1,2).T
    if shuffle and len(a):
        dates = np.array([real.frame_date(k) for k in train])
        rng = np.random.default_rng(9201)
        perm = np.arange(len(train))
        for d in np.unique(dates):
            slots = np.flatnonzero(dates==d)
            perm[slots] = rng.permutation(slots)
        a,b = perm[a],perm[b]
    inc = np.zeros((len(train),len(a)))
    cols = np.arange(len(a))
    inc[a,cols] = -1
    inc[b,cols] = 1
    return inc


def one_head(K,Q,actual,inc):
    # Additional loss compares two real observations. Woodbury avoids refitting the original ridge for each edge.
    strength = .1
    centered = np.sqrt(actual)
    mu = centered.mean()
    A = cho_factor(K+strength*np.eye(len(K)),check_finite=False)
    alpha = cho_solve(A,centered-mu,check_finite=False)
    base = mu+Q@alpha
    pred = {'no-pairs':base.clip(0.)**2}
    for kind,B in inc.items():
        if not B.shape[1]:
            for w in WEIGHTS:
                pred[f'{kind}/{w}'] = pred['no-pairs'].copy()
            continue
        inv_B = cho_solve(A,B,check_finite=False)
        projected = B-strength*inv_B
        contrast = B.T@projected
        residual = strength*(B.T@alpha)
        q = Q@inv_B
        for w in WEIGHTS:
            update = cho_solve(cho_factor(np.eye(B.shape[1])/w+contrast,check_finite=False),residual,check_finite=False)
            pred[f'{kind}/{w}'] = (base+q@update).clip(0.)**2
    return pred


def forecast(features,lookup,train,query,records,edges,source_config):
    f = [lookup[k] for k in train]
    h = [lookup[k] for k in query]
    inc = {name:incidence(train,edges,wrong) for name,wrong in [('matched',False),('shuffled',True)]}
    targets = mass.targets(train,records)
    kernels = {}
    for name,all_x in features.items():
        x = all_x[f]
        mu = x.mean(0)
        xx = x-mu
        scale = np.square(xx).sum(1).mean().clip(1.e-9)
        kernels[name] = (xx@xx.T/scale,(all_x[h]-mu)@xx.T/scale)
    predictions = {}
    for t,tag in enumerate(('grams','density','direct')):
        name,form,ridge = source_config['locked_models'][tag].split('/')
        assert form=='root' and float(ridge)==.1
        kk,qq = (np.mean([kernels[b][i] for b in plate.PANELS[name]],axis=0) for i in (0,1))
        predictions[tag] = one_head(kk,qq,targets[:,t],inc)
    # The existing physical adjustment does not use the comparator term with the 'all' gate.
    assert source_config['blend'][1]=='all'
    return {k:mass.edit(v,predictions['grams'][k],predictions['density'][k],predictions['density'][k],source_config['blend'])
            for k,v in predictions['direct'].items()}


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    fullplan = read_json(full.OUTPUT/'training-pool.json')
    cfg = read_json(coverage.OUTPUT/'selection.json')
    receipt = read_json(full.OUTPUT/'download.json')
    if receipt['training_pool']!=sha256(full.OUTPUT/'training-pool.json'):
        raise ValueError('Training data changed.')
    new = fullplan['new_ids']
    paths = {r['dish']:Path(r['path']) for r in receipt['images']}
    digests = {r['dish']:r['sha256'] for r in receipt['images']}
    if set(digests)!=set(new) or any(sha256(paths[k])!=digests[k] for k in new):
        raise ValueError('Invalid expanded photo set.')
    old = read_json(real.OUTPUT/'training-lock.json')['image_hashes']
    novel = read_json(coverage.unseen.OUTPUT/'feature-source.json')['hashes']
    if set(digests.values()) & ({old[k] for k in cfg['before']}|set(novel.values())):
        raise ValueError('Duplicate RGB across data partitions.')
    torch.set_num_threads(2)
    with patch.object(plate,'OUTPUT',full.OUTPUT):
        plate.extract(new,paths,digests)
    dirs = [plate.OUTPUT,coverage.unseen.OUTPUT,coverage.OUTPUT,full.OUTPUT]
    features = {}
    for directory in dirs:
        file = directory/'features.npz'
        if sha256(file)!=read_json(directory/'feature-source.json')['sha256']:
            raise ValueError('Image features changed.')
        with np.load(file) as z:
            for n,k in enumerate(z['ids'].tolist()):
                features[k] = {key:z[key][n].astype(float) for key in ('global','quantity','geometry')}
    train_sets = {'358':fullplan['old_training'],'full':sorted(fullplan['old_training']+new)}
    test = cfg['before']+cfg['new_dates']
    names = train_sets['full']+test
    assert len(set(names))==len(names)
    x = {k:np.stack([features[key][k] for key in names]) for k in ('global','quantity','geometry')}
    lookup = {k:i for i,k in enumerate(names)}
    records,invalid = real.food_records(set(train_sets['full']))
    assert not invalid
    edges = source_pairs(train_sets['full'])
    protocols, results = {},{}
    for label,train in train_sets.items():
        dates = np.array([real.frame_date(k) for k in train])
        if set(dates)&{real.frame_date(k) for k in test}:
            raise ValueError('Leak across dates.')
        days = np.unique(dates)
        truth = mass.targets(train,records)[:,2]
        runs = {}
        for seed in (7,53):
            oof = {}
            for held in np.array_split(np.random.default_rng(seed).permutation(days),5):
                q = np.isin(dates,held)
                forecasts = forecast(x,lookup,[k for i,k in enumerate(train) if not q[i]],
                                     [k for i,k in enumerate(train) if q[i]],records,edges,cfg)
                for tag,values in forecasts.items():
                    oof.setdefault(tag,np.full(len(train),np.nan))[q] = values
            for tag,p in oof.items():
                delta = abs(p-truth)-abs(oof['no-pairs']-truth)
                runs.setdefault(tag,[]).append({'mae':float(abs(p-truth).mean()),'difference':float(delta.mean()),
                    'large':float(delta[truth>=np.quantile(truth,.75)].mean()),
                    'days_better':int(sum(delta[dates==day].mean()<0 for day in days))})
        eligible = [k for k in runs if k.startswith('matched') and all(
            r['difference']<0 and r['large']<=0 and r['days_better']>len(days)/2 for r in runs[k])]
        choice = min(eligible,key=lambda k:np.mean([r['mae'] for r in runs[k]]),default='no-pairs')
        nonzero = min((k for k in runs if k.startswith('matched')),key=lambda k:np.mean([r['mae'] for r in runs[k]]))
        same = [e for e in edges if set(e)<=set(train)]
        protocols[label] = {'n':len(train),'pairs':len(same),'pair_dates':len({real.frame_date(a) for a,b in same}),
                            'runs':runs,'choice':choice,'nonzero':nonzero}
        results[label] = forecast(x,lookup,train,test,records,edges,cfg)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'train_sets':protocols,'edges':edges,'pool':sha256(full.OUTPUT/'training-pool.json'),
                      'code':sha256(__file__),'fixed_previous':sha256(coverage.OUTPUT/'selection.json')})
    with (coverage.OUTPUT/'blind-energy-predictions.csv').open(encoding='utf-8',newline='') as f:
        reference = {r['dish']:float(r['union']) for r in csv.DictReader(f)}
    np.testing.assert_allclose(results['358']['no-pairs'],[reference[k] for k in test],atol=1.e-8)
    sources = {label+'/'+method:v for label,heads in results.items() for method,v in heads.items()}
    path = OUTPUT/'single-photo-kcal.csv'
    save_csv(path,[{'dish':k,**{key:v[i] for key,v in sources.items()}} for i,k in enumerate(test)])
    gold,invalid = real.food_records(set(test))
    good = np.array([k in gold for k in test])
    dates = np.array([real.frame_date(k) for k in test])[good]
    y = mass.targets([k for k in test if k in gold],gold)[:,2]
    old_mask = np.isin(test,cfg['before'])[good]
    high = y>=np.quantile(mass.targets(cfg['base'],records)[:,2],.75)
    scores = {}
    for group,g in [('original',old_mask),('unseen',~old_mask),('all',np.ones(len(y),bool)),('high',high)]:
        scores[group] = {}
        for key,p in sources.items():
            pred = p[good][g]
            original = results['358']['no-pairs'][good][g]
            same_size = results[key.split('/')[0]]['no-pairs'][good][g]
            err = abs(pred-y[g])
            scores[group][key] = {**real.score(pred,y[g]),
                'vs_358_ci':real.by_date_ci(err-abs(original-y[g]),dates[g]),
                'vs_same_size_ci':real.by_date_ci(err-abs(same_size-y[g]),dates[g])}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'scores':scores,'csv':sha256(path),'invalid':invalid})
    print('Full training and paired amounts',protocols['full']['n'],protocols['full']['pairs'],protocols['full']['choice'],
          scores['all']['full/'+protocols['full']['choice']],flush=True)


if __name__=='__main__':
    run()
