"""Test within-food size correction with a metric coin on real two-food camera scenes."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from . import ecustfd_mixed_inputs as data
from . import ecustfd_semantic_ruler as vision
from . import ecustfd_two_food_sum as mixture
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUTPUT = Path('research/portionnet/ecustfd-two-food-ruler-v1')
STRENGTHS = np.array([0., .25, .5, .75, 1.])
CHANNELS = ('outline', 'detected-coin', 'measured-coin')
UNITS = ('ml', 'g')


def axes(box, reference):
    raw = np.asarray(box)
    return np.log(np.maximum(np.sort(raw[2:] - raw[:2]) / reference, 1.e-6))


def diameter(coin):
    xy = np.asarray(coin)
    return max(xy[2:] - xy[:2])


def size_features(food, size, coin, mode):
    if mode == 'outline':
        return axes(food, np.sqrt(np.prod(size)))
    if coin is None:
        return None
    return axes(food, diameter(coin))


def centers(train, fit, mode):
    """Equal weight for each actual singleton, including specimens with only one camera view."""
    features, ids = [], []
    for i in fit:
        r = train[i]
        features.append(size_features(r['food'], r['image_size'], r['coin'], mode))
        ids.append(r['id'])
    x = np.stack(features)
    ids = np.array(ids)
    unique, first, counts = np.unique(ids, return_index=True, return_counts=True)
    amounts = np.array([[train[i]['volume_ml'], train[i]['mass_g']] for i in fit])
    labels = np.array([train[i]['label'] for i in fit])
    med, anchor = {}, {}
    total = np.median(amounts[first],axis=0)
    for label in np.unique(labels):
        c = labels == label
        med[label] = np.median(amounts[first[labels[first] == label]],axis=0)
        anchor[label] = np.median([x[ids == uid].mean(0) for uid in np.unique(ids[c])],axis=0)
    delta = x - np.stack([anchor[k] for k in labels])
    residual = np.log(amounts / np.stack([med[k] for k in labels]))
    weights = 1/counts[np.searchsorted(unique,ids)]
    weighted = delta.T * weights
    beta = np.linalg.solve(weighted @ delta + .04*weights.sum()*np.eye(2), weighted @ residual)
    return med, total, anchor, beta


def response(model, label, food, size, coin, mode):
    med, fallback, anchor, beta = model
    x = size_features(food,size,coin,mode)
    base = med.get(label,fallback)
    if label not in anchor or x is None:
        return base, np.zeros(2)
    return base, ((x-anchor[label]) @ beta).clip(-.65,.65)


def folds(rows, fit):
    rng = np.random.default_rng(601)
    groups = defaultdict(set)
    for i in fit:
        r = rows[i]
        groups[r['label']].add(r['id'])
    parts = [set() for _ in range(4)]
    for ids in groups.values():
        shift = int(rng.integers(4))
        for j, uid in enumerate(rng.permutation(sorted(ids))):
            parts[(shift+j) % 4].add(uid)
    for test_ids in parts:
        train = [i for i in fit if rows[i]['id'] not in test_ids]
        test = [i for i in fit if rows[i]['id'] in test_ids]
        yield np.array(train), np.array(test)


def auto_coin(bank, fit, query, dimensions):
    normalized = vision.detect(bank,fit,query)[:,1]
    return normalized * np.tile(dimensions[query], (1,2))


def choose(rows, fit, bank, sizes):
    losses = {c:defaultdict(list) for c in CHANNELS}
    for f,q in folds(rows,fit):
        auto = auto_coin(bank,f,q,sizes)
        models = {c:centers(rows,f,c) for c in CHANNELS}
        for k,i in enumerate(q):
            r = rows[i]
            y = np.array([r['volume_ml'],r['mass_g']])
            for c in CHANNELS:
                coin = auto[k] if c == 'detected-coin' else r['coin']
                base, delta = response(models[c],r['label'],r['food'],sizes[i],coin,c)
                p = base * np.exp(STRENGTHS[:,None]*delta)
                losses[c][r['id']].append(abs(p-y)/y)
    scores = {c:np.stack([np.mean(v,axis=0) for v in groups.values()]).mean(0) for c,groups in losses.items()}
    selected = {c:STRENGTHS[score.argmin(0)] for c,score in scores.items()}
    return selected,{c:v.tolist() for c,v in scores.items()}


def read_held_coins(held):
    _, files, _ = data.dataset.package()
    coins = []
    for r in held:
        xml = 'Annotations/'+Path(r['path']).stem+'.xml'
        w,h,boxes = data.release.boxes(files[xml])
        assert r['image_size'] == [w,h]
        coin = [b for b in boxes if b['name'] in data.release.COINS]
        coins.append(coin[0]['bbox_xyxy'] if len(coin) == 1 else None)
    assert sum(c is None for c in coins) == 1
    return coins


def summaries(records, arms):
    y = np.array([[r['true_ml'],r['true_g']] for r in records])
    ids = np.array([r['id'] for r in records])
    scenes = sorted(set(ids))
    draws = np.random.default_rng(288).integers(len(scenes),size=(10000,len(scenes)))
    errors = {a:abs(y - [[r[a+'_ml'],r[a+'_g']] for r in records]) for a in arms}
    out = {}
    for arm, e in errors.items():
        ref = 'blind-typical' if arm.startswith('blind') else 'known-typical'
        change = (e-errors[ref])/y*100
        by_scene = np.array([change[ids==uid].mean(0) for uid in scenes])
        out[arm] = {'mae_ml_g':e.mean(0).tolist(),'mape_pct':(100*e/y).mean(0).tolist(),
                    'wape_pct':(100*e.sum(0)/y.sum(0)).tolist(),
                    'improved_scenes':(by_scene < -1.e-8).sum(0).tolist(),
                    'worse_scenes':(by_scene > 1.e-8).sum(0).tolist(),
                    'paired_mape_change_ci95':np.quantile(by_scene[draws].mean(1),[.025,.975],axis=0).tolist()}
    return out


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    rows, held, _, _ = data.load(fold_pool=True)
    source = read_json(mixture.OUTPUT/'results.json')
    cache = mixture.OUTPUT/'features'
    feature_hash = sha256(cache/'patches.npz')
    assert feature_hash == read_json(cache/'features.json')['sha256']
    with np.load(cache/'patches.npz') as z:
        np.testing.assert_array_equal(z['paths'],[r['path'] for r in rows+held])
        sizes = z['sizes']
        raw, boxes = z['patches'].astype('f4'),z['boxes']
    n = len(rows)
    x,gram,signal = vision.landmarks(raw[:n],boxes[:n])
    # Only singleton annotations contribute to landmark training. Held boxes are never used in this fit.
    xx = np.concatenate([x,np.concatenate([raw[n:],np.broadcast_to(x[0,:,-6:],(len(held),x.shape[1],6))],axis=2)],axis=0)
    bank = (xx,gram,signal)
    held_coins = read_held_coins(held)
    out = {}
    for setup, info in source['setups'].items():
        parent_file = mixture.OUTPUT/(setup+'-predictions.csv')
        assert sha256(parent_file) == info['ledger']
        with parent_file.open(newline='',encoding='utf-8') as stream:
            original = {r['photo']:r for r in csv.DictReader(stream)}
        regions = {r['path']:r['detections'] for r in read_json(mixture.OUTPUT/(setup+'-regions.json'))}
        records, items, selections, overlap = [],[],[],[]
        for split in info['protocols']:
            fids = set(split['fit_ids'])
            fit = np.array([i for i,r in enumerate(rows) if r['id'] in fids])
            q = [j for j,r in enumerate(held) if r['id'] in split['scenes']]
            assert not any(mixture.conflicts(rows[i], it) for i in fit for j in q for it in held[j]['items'])
            weights, losses = choose(rows,fit,bank,sizes)
            selections.append({'scenes':split['scenes'],'training_objects':len(fids),
                               'choices':{c:v.tolist() for c,v in weights.items()},'training_oof_mape_fraction':losses})
            models = {c:centers(rows,fit,c) for c in CHANNELS}
            auto = auto_coin(bank,fit,n+np.array(q),sizes)
            for k,j in enumerate(q):
                r = held[j]
                gt = held_coins[j]
                if gt is not None:
                    overlap.append(float(vision.iou(auto[k],np.array(gt))))
                known = {tag:[] for tag in ['known-typical',*CHANNELS]}
                blind = {tag:[] for tag in ['blind-typical',*['blind-'+ch for ch in CHANNELS]]}
                for item in r['items']:
                    item_pred = {}
                    for c in CHANNELS:
                        coin = auto[k] if c=='detected-coin' else gt
                        base, delta = response(models[c],item['label'],item['food'],r['image_size'],coin,c)
                        item_pred[c] = base*np.exp(weights[c]*delta)
                    item_pred['known-typical'] = base
                    for c,p in item_pred.items():
                        known[c].append(p)
                    items.append({'id':r['id'],'photo':r['path'],'name':item['label'],
                        'true_ml':item['volume_ml'],'true_g':item['mass_g'],
                        **{m+'_'+u:float(p[t]) for m,p in item_pred.items() for t,u in enumerate(UNITS)}})
                for _,label,box in regions[r['path']]:
                    food = np.array(box)*np.tile(r['image_size'],2)
                    for c in CHANNELS:
                        coin = auto[k] if c == 'detected-coin' else gt
                        base,delta = response(models[c],label,food,r['image_size'],coin,c)
                        blind['blind-'+c].append(base*np.exp(weights[c]*delta))
                    blind['blind-typical'].append(base)
                sums = {c:np.sum(v,axis=0) for c,v in {**known,**blind}.items()}
                parent = original[r['path']]
                for arm,col in [('known-typical','given-names'),('blind-typical','automatic-sum')]:
                    np.testing.assert_allclose(sums[arm],[float(parent[col+'_'+u]) for u in UNITS])
                records.append({'id':r['id'],'photo':r['path'],'view':r['angle'],
                    'true_ml':float(parent['actual_ml']),'true_g':float(parent['actual_g']),
                    'detected_coin_px':diameter(auto[k]),'annotated_coin_px':diameter(gt) if gt is not None else '',
                    **{c+'_'+u:float(p[t]) for c,p in sums.items() for t,u in enumerate(UNITS)}})
        records.sort(key=lambda r:r['photo'])
        plate_file = OUTPUT/(setup+'-dishes.csv')
        item_file = OUTPUT/(setup+'-items.csv')
        save_csv(plate_file,records)
        save_csv(item_file,items)
        out[setup] = {'parent_ledger':info['ledger'],'dishes':sha256(plate_file),'items':sha256(item_file),
            'selection':selections,'coin_iou50_of_annotated':sum(v>=.5 for v in overlap),'annotated_coins':len(overlap),
            'plates':summaries(records,sums),'components':summaries(items,['known-typical',*CHANNELS])}
        print(setup,{c:v['mape_pct'] for c,v in out[setup]['plates'].items()},flush=True)
    atomic_json(OUTPUT/'results.json',{'source':sha256(__file__),'features':feature_hash,
        'main_results_sha':sha256(mixture.OUTPUT/'results.json'),'photos':len(held),'dishes':len(held)//2,
        'strength_grid':STRENGTHS.tolist(),'ridge_per_specimen':.04,'setups':out})


if __name__ == '__main__':
    run()
