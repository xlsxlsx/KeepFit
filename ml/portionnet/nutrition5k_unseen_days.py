"""Prospectively evaluate the frozen calorie models on all remaining unobserved official training dates."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from . import nutrition5k_real_mass_density as mass
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .nutrition5k_access import BASE, fetch


plate,real = mass.plate,mass.plate.real
OUTPUT = real.OUTPUT.parent/'real-unseen-dates-v1'
FRAMES = real.ROOT/'nutrition5k-unseen-days-v1'/'imagery'


def select():
    # The frame selection depends on ID lists and dates only. No nutrition records are opened.
    present = {p.parent.name for p in real.ROOT.glob('nutrition5k*/imagery/*/rgb.png') if FRAMES not in p.parents}
    excluded_days = {real.frame_date(k) for k in present}
    allowed = set((real.PILOT/'rgb_train_ids.txt').read_text().split())&set((real.PILOT/'depth_train_ids.txt').read_text().split())
    sealed = set((real.PILOT/'rgb_test_ids.txt').read_text().split())|set((real.PILOT/'depth_test_ids.txt').read_text().split())
    new = sorted(k for k in allowed-sealed if real.frame_date(k) not in excluded_days)
    anchor = read_json(real.OUTPUT/'training-lock.json')
    physical = read_json(mass.OUTPUT/'training-lock.json')
    value = {'prior_local_days':sorted(excluded_days),'dish_ids':new,
             'dates':dict(sorted(Counter(real.frame_date(k) for k in new).items())),
             'training_ids':anchor['input_sets']['expanded']['train_ids'],
             'previous_three_methods':physical['code_choices'],'energy_adjustment':physical['correction']['rule'],
             'density_comparator':physical['second_density'],'original_lock':sha256(mass.OUTPUT/'training-lock.json'),
             'original_baseline_lock':sha256(real.OUTPUT/'training-lock.json'),
             'rgb_only':True,'outcome_dependent_selection':False,'official_test_rows':len(set(new)&sealed)}
    OUTPUT.mkdir(exist_ok=True,parents=True)
    path = OUTPUT/'pre-download-lock.json'
    if path.exists() and value!=read_json(path):
        raise ValueError('The locked set of new dates must not change.')
    atomic_json(path,value)
    return value


def download():
    plan = select()
    def one(k):
        file = FRAMES/k/'rgb.png'
        result = fetch(BASE+f'nutrition5k_dataset/imagery/realsense_overhead/{k}/rgb.png',file)
        with Image.open(file) as pic:
            assert pic.size==(640,480)
            pic.verify()
        return {'id':k,'bytes':result['bytes'],'sha256':sha256(file)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one,plan['dish_ids']))
    atomic_json(OUTPUT/'download.json',{'records':rows,'lock':sha256(OUTPUT/'pre-download-lock.json')})
    print('New RGBs',len(rows),plan['dates'],flush=True)


def run():
    import csv
    plan = read_json(OUTPUT/'pre-download-lock.json')
    receipt = read_json(OUTPUT/'download.json')
    assert receipt['lock']==sha256(OUTPUT/'pre-download-lock.json')
    ids = plan['dish_ids']
    paths = {k:FRAMES/k/'rgb.png' for k in ids}
    hashes = {k:sha256(p) for k,p in paths.items()}
    if hashes!={r['id']:r['sha256'] for r in receipt['records']}:
        raise ValueError('Downloaded dishes changed.')
    old = read_json(real.OUTPUT/'training-lock.json')['image_hashes']
    if set(hashes.values())&set(old.values()):
        raise ValueError('An old RGB recurs on the new dates.')
    tr = plan['training_ids']
    with np.load(plate.OUTPUT/'features.npz') as z:
        positions = {k:j for j,k in enumerate(z['ids'].tolist())}
        known = {k:z[k][[positions[i] for i in tr]].astype(float) for k in plate.BRANCHES}
    torch.set_num_threads(2)
    with patch.object(plate,'OUTPUT',OUTPUT):
        query_features = plate.extract(ids,paths,hashes)
    x = {k:np.concatenate((known[k],query_features[k])) for k in plate.BRANCHES}
    fit = np.arange(len(tr))
    test = np.arange(len(tr),len(tr)+len(ids))
    train_records,_ = real.food_records(set(tr))
    truth = mass.targets(tr,train_records)
    modes = plan['previous_three_methods']
    guesses = {k:plate.suggest(x,fit,test,truth[:,t]) for t,k in enumerate(('grams','density','direct'))}
    g,d,p = (guesses[k][modes[k]] for k in ('grams','density','direct'))
    methods = {'direct':p,'locked':mass.edit(p,g,d,guesses['density'][plan['density_comparator']],plan['energy_adjustment']),
               'product':g*d,'all-patches':guesses['direct']['whole-grid/root/0.1']}
    # Refit and apply the equally frozen original full-frame encoder and regression.
    old_paths = real.cohorts()[0]
    train_x = {}
    for start in range(0,len(tr),72):
        a,_ = real.encode_rgb({k:(old_paths[k],old[k]) for k in tr[start:start+72]})
        train_x.update(a)
    qx,_ = real.encode_rgb({k:(paths[k],hashes[k]) for k in ids})
    old_table = real.forecasts(np.stack([train_x[k][:1280].numpy() for k in tr]).astype(float),
                               np.stack([qx[k][:1280].numpy() for k in ids]).astype(float),[train_records[k] for k in tr])
    old_rule = read_json(real.OUTPUT/'training-lock.json')['choices']['expanded']['selected']
    methods['previous'] = old_table[old_rule]
    pred = OUTPUT/'predictions-before-labels.csv'
    save_csv(pred,[{'dish':k,'grams':g[i],'kcal_per_gram':d[i],**{key:v[i] for key,v in methods.items()}} for i,k in enumerate(ids)])
    records,invalid = real.food_records(set(ids))
    good = np.array([k in records for k in ids])
    actual = mass.targets([k for k in ids if k in records],records)
    dates = np.array([real.frame_date(k) for k in ids])[good]
    results = {}
    with pred.open(encoding='utf-8',newline='') as stream:
        ledger = list(csv.DictReader(stream))
    for group in ('all',*sorted(set(dates))):
        mask = np.ones(len(dates),bool) if group=='all' else dates==group
        scored = {}
        for key in methods:
            p = np.array([float(r[key]) for r in ledger])[good][mask]
            scored[key] = real.score(p,actual[mask,2])
        results[group] = {'n':int(mask.sum()),'energy':scored,'new_grams_mae':float(abs(g[good][mask]-actual[mask,0]).mean())}
    atomic_json(OUTPUT/'results.json',{'photo_selection_lock':sha256(OUTPUT/'pre-download-lock.json'),
                'predictions_sha256':sha256(pred),'downloaded_dishes':len(ids),'excluded_after_predictions':invalid,
                'scored':int(good.sum()),'different_capture_dates':len(set(dates)),'groups':results})
    print(results['all'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('select','download','score'))
    action=parser.parse_args().action
    if action=='download':
        download()
    elif action=='select':
        print(select()['dates'],flush=True)
    else:
        run()
