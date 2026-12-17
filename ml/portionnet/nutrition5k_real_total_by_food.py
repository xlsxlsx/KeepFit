"""Compare whole-dish and ingredient-wise calorie estimates across independent capture dates."""

import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .nutrition5k_item_context_external import encode_rgb
from .nutrition5k_item_weight import CLASSES
from .nutrition5k_pilot_data import parse_row


ROOT = Path('data/raw')
PILOT = ROOT/'nutrition5k-pilot'
OUTPUT = Path('research/portionnet/real-total-by-food-v1')
EXPANSION = {'nutrition5k-portion-coverage-v1','nutrition5k-real-increments-v1'}
EXTERNAL = ('nutrition5k-context-external-v1','nutrition5k-item-locator-external-v1','nutrition5k-rank-external-v1')
MODES = ('whole','eight-kcal','eight-grams','ingredient-kcal','ingredient-grams')


def frame_date(dish):
    return datetime.fromtimestamp(int(dish.split('_')[-1]), timezone.utc).date().isoformat()


def cohorts():
    rows = read_json('data/prepared/nutrition5k-pilot-v1/dataset.json')['rows']
    pilot_train = {r['dish_id'] for r in rows if r['split']=='train'}
    val = {r['dish_id'] for r in rows if r['split']=='val'}
    allowed = set((PILOT/'rgb_train_ids.txt').read_text().split())
    sealed = set((PILOT/'depth_test_ids.txt').read_text().split())|set((PILOT/'rgb_test_ids.txt').read_text().split())
    paths, pools = {},defaultdict(set)
    for dirname in sorted({PILOT.name,*EXPANSION,*EXTERNAL}):
        for p in sorted((ROOT/dirname/'imagery').glob('*/rgb.png')):
            dish = p.parent.name
            if dish in allowed and dish not in sealed:
                if dish in paths and sha256(paths[dish])!=sha256(p):
                    raise ValueError('Duplicate dish identity has conflicting RGBs.')
                paths[dish] = p
                pools[dish].add(dirname)
    ext = {k for k in paths if pools[k].intersection(EXTERNAL)}
    eval_ids = val|ext
    eval_dates = {frame_date(k) for k in eval_ids}
    extra = {k for k in paths if pools[k].intersection(EXPANSION) and frame_date(k) not in eval_dates}
    assert pilot_train<=paths.keys() and val<=paths.keys() and not {frame_date(k) for k in pilot_train}&eval_dates
    return paths,pools,pilot_train,extra-pilot_train,eval_ids


def food_records(wanted):
    records,invalid = {},{}
    for file in ('dish_metadata_cafe1.csv','dish_metadata_cafe2.csv'):
        with (PILOT/file).open(encoding='utf-8',newline='') as stream:
            for row in csv.reader(stream):
                dish = row[0]
                if dish not in wanted:
                    continue
                parsed = parse_row(row)
                if parsed['flags']:
                    invalid[dish] = parsed['flags']
                    continue
                parts = defaultdict(lambda:np.zeros(2))
                for i in range(6,len(row),7):
                    ingredient = int(row[i].split('_')[-1])
                    parts[ingredient] += [float(row[i+2]),float(row[i+3])]
                if dish in records:
                    raise ValueError('Multiple metadata rows describe the same dish.')
                records[dish] = (float(row[1]),dict(parts))
    if records.keys()|invalid.keys()!=wanted:
        raise ValueError('Some dish records are missing.')
    return records,invalid


def label_space(entries,mode):
    if mode=='whole':
        return np.array([[r[0]] for r in entries]),np.ones(1)
    if mode.startswith('eight'):
        mapping = {ing:i for i,(_,_,ids) in enumerate(CLASSES) for ing in ids}
    else:
        freq = Counter(ing for _,parts in entries for ing,v in parts.items() if v[0]>0)
        common = sorted(ing for ing,n in freq.items() if n>=3)
        mapping = {ing:i for i,ing in enumerate(common)}
    last = max(mapping.values(),default=-1)+1
    combined = np.zeros((len(entries),last+1,2))
    for ix,(_,foods) in enumerate(entries):
        for ing,nutrients in foods.items():
            combined[ix,mapping.get(ing,last)] += nutrients
    if mode.endswith('kcal'):
        return combined[:,:,1],np.ones(last+1)
    # The residual group mixes foods with different densities, so predict its kcal directly.
    grams = combined[:,:,0].copy()
    grams[:,-1] = combined[:,-1,1]
    density = np.ones(last+1)
    for j in range(last):
        weights = combined[:,j,0]
        usable = weights>.1
        density[j] = np.median(combined[usable,j,1]/weights[usable]) if usable.any() else 0.
    return grams,density


def forecasts(x, query, items):
    center = x.mean(0)
    def normalized(v):
        v = v-center
        return v/np.linalg.norm(v,axis=1,keepdims=True).clip(1.e-10)
    train = normalized(x)
    kernel = train@train.T
    cross = normalized(query)@train.T
    out = {'training-median':np.full(len(query),np.median([r[0] for r in items]))}
    for ridge in (.25,1.,4.):
        op = np.linalg.solve(kernel+ridge*np.eye(len(train)),cross.T).T
        for mode in MODES:
            target, scale = label_space(items,mode)
            for form in ('raw','root'):
                transformed = np.sqrt(target) if form=='root' else target
                fit = transformed.mean(0)
                value = (fit+op@(transformed-fit)).clip(0.)
                if form=='root':
                    value = value**2
                out[f'{mode}/{form}/{ridge}'] = value@scale
    return out


def score(pred,truth):
    error = abs(pred-truth)
    return {'mae_kcal':float(error.mean()),'mape_pct':float((error/truth).mean()*100),
            'wape_pct':float(100*error.sum()/truth.sum()),'mean_signed_kcal':float((pred-truth).mean())}


def by_date_ci(delta,dates):
    groups = np.unique(dates)
    sums = np.array([delta[dates==k].sum() for k in groups])
    counts = np.array([(dates==k).sum() for k in groups])
    samples = np.random.default_rng(1202).integers(len(groups),size=(10000,len(groups)))
    return np.quantile(sums[samples].sum(1)/counts[samples].sum(1),[.025,.975]).tolist()


def run():
    torch.set_num_threads(2)
    paths,pools,pilot,extra,evaluation = cohorts()
    features = {}
    digests = {k:sha256(paths[k]) for k in pilot|extra|evaluation}
    if len({digests[k] for k in pilot|extra}&{digests[k] for k in evaluation})>0:
        raise ValueError('Image bytes cross the training and evaluation partitions.')
    names = sorted(digests)
    for i in range(0,len(names),72):
        frame = {k:(paths[k],digests[k]) for k in names[i:i+72]}
        bank,weights = encode_rgb(frame)
        features.update({k:v[:1280].numpy().astype(float) for k,v in bank.items()})
    train_labels,excluded_train = food_records(pilot|extra)
    pilot = pilot&train_labels.keys()
    extra = extra&train_labels.keys()
    for dish in evaluation:
        if dish in train_labels:
            raise ValueError('Dish identity crosses the split.')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    choices,cv,full = {},{},{}
    held_ids = sorted(evaluation)
    qx = np.stack([features[k] for k in held_ids])
    dates = np.array([frame_date(k) for k in held_ids])
    inputs = {}
    for arm,known in [('pilot',pilot),('expanded',pilot|extra)]:
        ids = sorted(known)
        days = np.array([frame_date(k) for k in ids])
        x = np.stack([features[k] for k in ids])
        records = [train_labels[k] for k in ids]
        trues = np.array([v[0] for v in records])
        splits = {}
        for day in np.unique(days):
            fit = np.flatnonzero(days!=day)
            h = np.flatnonzero(days==day)
            pred = forecasts(x[fit],x[h],[records[j] for j in fit])
            for k,p in pred.items():
                splits.setdefault(k,np.full(len(ids),np.nan))[h] = p
        cv[arm] = {k:score(v,trues) for k,v in splits.items()}
        by_mae = lambda k:cv[arm][k]['mae_kcal']
        choices[arm] = {mode:min((k for k in splits if k.startswith(mode+'/')),key=by_mae) for mode in MODES}
        choices[arm]['selected'] = min(splits,key=by_mae)
        choices[arm]['training-median'] = 'training-median'
        full[arm] = forecasts(x,qx,records)
        inputs[arm] = {'dishes':len(ids),'dates':len(set(days)),'train_ids':ids,'average_kcal':float(trues.mean())}
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'input_sets':inputs,'choices':choices,'leave_date_out':cv,'source':sha256(__file__),
                'backbones':weights,'image_hashes':digests,'official_test_images':0,
                'train_exclusions':excluded_train,'eval_ids':held_ids})
    # Only after locking the recipes open the measured totals for the evaluation day groups.
    measured,excluded = food_records(set(held_ids))
    usable = np.array([k in measured for k in held_ids])
    held_ids = [k for k in held_ids if k in measured]
    dates = dates[usable]
    y = np.array([measured[k][0] for k in held_ids])
    outcomes,ledger = {},[]
    scopes = {'all':np.ones(len(y),bool),'external':np.array([bool(pools[k].intersection(EXTERNAL)) for k in held_ids]),
              'pilot-val':np.array([PILOT.name in pools[k] for k in held_ids])}
    for name in EXTERNAL:
        scopes[name] = np.array([name in pools[k] for k in held_ids])
    for scope,mask in scopes.items():
        outcomes[scope] = {'dishes':int(mask.sum()),'dates':len(set(dates[mask])),'methods':{}}
        for arm,by_mode in choices.items():
            for mode,k in by_mode.items():
                p = full[arm][k][usable]
                whole = full[arm][by_mode['whole']][usable]
                errors = abs(p[mask]-y[mask])-abs(whole[mask]-y[mask])
                outcomes[scope]['methods'][arm+'/'+mode] = {**score(p[mask],y[mask]),
                    'mae_minus_same_arm_whole_ci95':by_date_ci(errors,dates[mask])}
        pa = [full[arm][choices[arm]['selected']][usable][mask] for arm in ('pilot','expanded')]
        d = abs(pa[1]-y[mask])-abs(pa[0]-y[mask])
        outcomes[scope]['expanded_minus_pilot_selected'] = {'mae_change':float(d.mean()),'ci95':by_date_ci(d,dates[mask])}
    for i,k in enumerate(held_ids):
        ledger.append({'dish_id':k,'date':dates[i],'pools':','.join(sorted(pools[k])),'measured_kcal':float(y[i]),
                       **{arm+'_'+mode:float(full[arm][spec][usable][i]) for arm,by in choices.items() for mode,spec in by.items()}})
    csv_path = OUTPUT/'real-dish-kcal.csv'
    save_csv(csv_path,ledger)
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'outcomes':outcomes,'eval_excluded':excluded,
                'csv_sha256':sha256(csv_path),'energy_label':'Nutrition5k weighed ingredients and nutrient tables',
                'volume_labels_available':False})
    print(choices,{name:outcomes[name]['methods']['expanded/selected'] for name in ('all','external')},flush=True)


if __name__=='__main__':
    run()
