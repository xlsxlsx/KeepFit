"""Compare equal-budget random and weight-spanning additions within the same training dates."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from . import nutrition5k_unseen_days as unseen
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


plate,real,mass = unseen.plate,unseen.real,unseen.mass
OUTPUT = real.OUTPUT.parent/'real-training-range-v1'
FRAMES = real.ROOT/'nutrition5k-training-range-v1'/'imagery'


def plan():
    parent = read_json(real.OUTPUT/'training-lock.json')
    fixed = read_json(unseen.OUTPUT/'pre-download-lock.json')
    base = parent['input_sets']['expanded']['train_ids']
    dates = {real.frame_date(k) for k in base}
    eligible = set((real.PILOT/'rgb_train_ids.txt').read_text().split())&set((real.PILOT/'depth_train_ids.txt').read_text().split())
    sealed = set((real.PILOT/'rgb_test_ids.txt').read_text().split())|set((real.PILOT/'depth_test_ids.txt').read_text().split())
    eligible = {k for k in eligible-sealed-set(base) if real.frame_date(k) in dates}
    candidates,invalid = real.food_records(eligible)
    groups = defaultdict(list)
    for dish in candidates:
        groups[real.frame_date(dish)].append(dish)
    assert dates==groups.keys()
    rand,strat = [],[]
    def rank(k):
        return hashlib.sha256(('portion-range-real-1202/'+k).encode()).hexdigest()
    for day,choices in sorted(groups.items()):
        # Suppress near-duplicate photographs in both added groups by a shared, label-blind time filter.
        distinct = []
        for k in sorted(choices,key=rank):
            ts = int(k.split('_')[-1])
            if all(abs(ts-int(other.split('_')[-1]))>=100 for other in distinct):
                distinct.append(k)
        count = min(6,len(distinct))
        rand.extend(distinct[:count])
        ordered = sorted(distinct,key=lambda k:(sum(v[0] for v in candidates[k][1].values()),rank(k)))
        picks = np.rint(np.linspace(0,len(ordered)-1,count)).astype(int)
        strat.extend(ordered[i] for i in picks)
    assert len(rand)==len(strat)
    query = parent['eval_ids']+fixed['dish_ids']
    assert not dates&{real.frame_date(k) for k in query}
    config = read_json(mass.OUTPUT/'training-lock.json')
    value = {'base':base,'random':sorted(rand),'span':sorted(strat),'union':sorted(set(rand)|set(strat)),
             'before':parent['eval_ids'],'new_dates':fixed['dish_ids'],'official_test_ids':0,
             'source':sha256(__file__),'previous_lock':sha256(mass.OUTPUT/'training-lock.json'),
             'locked_models':config['code_choices'],'blend':config['correction']['rule'],'second':config['second_density'],
             'previous_days':len(dates),'invalid_training_candidates':len(invalid),
             'selection':'Up to six photos per training date. Same common 100 s thinning; random hashes or approximately equally spaced mass ranks including both ends.'}
    dest = OUTPUT/'selection.json'
    OUTPUT.mkdir(exist_ok=True,parents=True)
    if dest.is_file() and read_json(dest)!=value:
        raise ValueError('Preselected data, model or training code changed.')
    atomic_json(dest,value)
    return value


def download():
    config = plan()
    # Reuse any byte-identical official frame already cached by a previous study.
    local = {p.parent.name:p for p in real.ROOT.glob('nutrition5k*/imagery/*/rgb.png') if FRAMES not in p.parents}
    def one(dish):
        dest = local.get(dish,FRAMES/dish/'rgb.png')
        if not dest.is_file():
            unseen.fetch(unseen.BASE+f'nutrition5k_dataset/imagery/realsense_overhead/{dish}/rgb.png',dest)
        with Image.open(dest) as pic:
            assert pic.size==(640,480)
            pic.verify()
        return {'dish':dish,'path':str(dest),'sha256':sha256(dest)}
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(one,config['union']))
    atomic_json(OUTPUT/'download.json',{'images':rows,'lock':sha256(OUTPUT/'selection.json')})
    print('Extra RGBs',len(rows),'equal budgets',len(config['random']),flush=True)


def run():
    cfg = read_json(OUTPUT/'selection.json')
    fetched = read_json(OUTPUT/'download.json')
    assert fetched['lock']==sha256(OUTPUT/'selection.json')
    from pathlib import Path
    paths = {r['dish']:Path(r['path']) for r in fetched['images']}
    digests = {r['dish']:r['sha256'] for r in fetched['images']}
    assert all(sha256(paths[k])==digest for k,digest in digests.items())
    old_hash = read_json(real.OUTPUT/'training-lock.json')['image_hashes']
    new_hash = read_json(unseen.OUTPUT/'feature-source.json')['hashes']
    if set(digests.values())&({old_hash[k] for k in cfg['before']}|set(new_hash.values())):
        raise ValueError('A training RGB occurs among the scored photos.')
    torch.set_num_threads(2)
    with patch.object(plate,'OUTPUT',OUTPUT):
        plate.extract(cfg['union'],paths,digests)
    features = {}
    for path in (plate.OUTPUT/'features.npz',unseen.OUTPUT/'features.npz',OUTPUT/'features.npz'):
        with np.load(path) as z:
            for j,k in enumerate(z['ids'].tolist()):
                features[k] = {n:z[n][j].astype(float) for n in plate.BRANCHES}
    tr = sorted(set(cfg['base'])|set(cfg['union']))
    test = cfg['before']+cfg['new_dates']
    names = tr+test
    assert len(names)==len(set(names))
    x = {n:np.stack([features[k][n] for k in names]) for n in plate.BRANCHES}
    lookup = {k:i for i,k in enumerate(names)}
    records,_ = real.food_records(set(tr))
    query = np.array([lookup[k] for k in test])
    forecasts,distributions = {},{}
    for label in ('base','random','span','union'):
        train = cfg['base'] if label=='base' else cfg['base']+cfg[label]
        f = np.array([lookup[k] for k in train])
        y = mass.targets(train,records)
        guesses = {tag:plate.suggest(x,f,query,y[:,t]) for t,tag in enumerate(('grams','density','direct'))}
        g,d,p = (guesses[t][cfg['locked_models'][t]] for t in ('grams','density','direct'))
        forecasts[label] = mass.edit(p,g,d,guesses['density'][cfg['second']],cfg['blend'])
        distributions[label] = {'n':len(f),'mass_percentiles':np.quantile(y[:,0],[0,.1,.5,.9,1]).tolist(),
                                'energy_percentiles':np.quantile(y[:,2],[0,.1,.5,.9,1]).tolist()}
    dest = OUTPUT/'blind-energy-predictions.csv'
    save_csv(dest,[{'dish':k,**{label:v[i] for label,v in forecasts.items()}} for i,k in enumerate(test)])
    # Ensure the untouched control replicates both pre-existing cohorts independently of newly added images.
    with (mass.OUTPUT/'real-three-estimates.csv').open(encoding='utf-8',newline='') as stream:
        old = {r['dish_id']:float(r['locked']) for r in csv.DictReader(stream)}
    with (unseen.OUTPUT/'predictions-before-labels.csv').open(encoding='utf-8',newline='') as stream:
        old.update({r['dish']:float(r['locked']) for r in csv.DictReader(stream)})
    np.testing.assert_allclose(forecasts['base'],[old[k] for k in test],atol=1.e-8)
    reference,invalid = real.food_records(set(test))
    usable = np.array([k in reference for k in test])
    dates = np.array([real.frame_date(k) for k in test])[usable]
    actual = mass.targets([k for k in test if k in reference],reference)
    old_mask = np.isin(test,cfg['before'])[usable]
    high = actual[:,2]>=np.quantile(mass.targets(cfg['base'],records)[:,2],.75)
    results = {}
    for group,mask in [('100-original',old_mask),('3-new-days',~old_mask),('all-valid',np.ones(len(dates),bool)),
                       ('higher-energy',high)]:
        methods = {}
        for k,v in forecasts.items():
            pred = v[usable][mask]
            y = actual[mask,2]
            delta = abs(pred-y)-abs(forecasts['base'][usable][mask]-y)
            methods[k] = {**real.score(pred,y),'mae_change_ci95':real.by_date_ci(delta,dates[mask]),
                          'improved_dishes':int((delta<0).sum())}
        delta = abs(forecasts['span'][usable][mask]-actual[mask,2])-abs(forecasts['random'][usable][mask]-actual[mask,2])
        results[group] = {'scored':int(mask.sum()),'dates':len(set(dates[mask])),'methods':methods,
                          'span_minus_random_mae':float(delta.mean()),'span_minus_random_ci95':real.by_date_ci(delta,dates[mask])}
    atomic_json(OUTPUT/'results.json',{'selection':sha256(OUTPUT/'selection.json'),'rows':sha256(dest),'scope':results,
                'training':distributions,'invalid_eval':invalid,'new_3_day_ci_descriptive_only':True})
    print({k:[round(v['mae_kcal'],2) for v in s['methods'].values()] for k,s in results.items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=('download','score'))
    if parser.parse_args().action=='download':
        download()
    else:
        run()
