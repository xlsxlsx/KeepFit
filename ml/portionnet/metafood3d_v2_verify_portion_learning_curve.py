"""Recompute acquisition splits and paired changes from the two stored single-image ledgers."""

import numpy as np

from . import metafood3d_v2_portion_learning_curve as curve
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


def compare(data, ab, ref):
    true = data.targets[data.val,None].astype(np.float64)
    scale = data.targets[data.train].astype(np.float64).mean(0)
    row = (abs(ab-true)-abs(ref-true)).mean((0,2))
    item = 100.*(row/scale).mean(1)
    draw = np.random.default_rng(630).integers(len(item),size=(10000,len(item)))
    large = true[:,0] >= np.quantile(data.targets[data.train], .75, axis=0)
    return {'change_pp':float(item.mean()),'ci95_pp':np.quantile(item[draw].mean(1),(.025,.975)).tolist(),
            'foods_improved':int((item<0.).sum()),'all_change_ml_kcal':row.mean(0).tolist(),
            'large_count':large.sum(0).tolist(),'large_change_ml_kcal':[float(row[large[:,t],t].mean()) for t in (0,1)],
            'ordinary_change_ml_kcal':[float(row[~large[:,t],t].mean()) for t in (0,1)]}


def run():
    data = Development.load(PREPARED)
    results = read_json(curve.OUTPUT/'results.json')
    fixed = read_json(curve.OUTPUT/'fixed-images-results.json')
    counts, members = {}, {}
    for r in results['selections']:
        ids = np.array(r['selected_original_indices'])
        if np.intersect1d(ids,data.val).size or len(np.unique(ids))!=len(ids) or not np.isin(ids,data.train).all():
            raise ValueError('Invalid training IDs in selection log.')
        label_hist = np.bincount(data.classes[ids],minlength=len(data.labels))
        counts.setdefault((r['seed'],r['budget']),label_hist)
        np.testing.assert_array_equal(label_hist,counts[r['seed'],r['budget']])
        prior = members.get((r['seed'],r['policy']),[])
        if not set(prior).issubset(set(ids)):
            raise ValueError('Increasing budget removed a previously acquired food.')
        members[r['seed'],r['policy']] = ids
    for row in fixed['source_selection']:
        train = np.array(row['food_indices'])
        views = (np.array(row['start_slots'])[:,None]+np.floor(np.arange(row['angles'])*20/row['angles']))%20
        if len(set(train))!=len(train) or not np.isin(train,data.train).all() or views.size!=row['n_images']:
            raise ValueError('Invalid repeated-view budget ledger.')
    zpath = curve.OUTPUT/'development-learning-curves.npz'
    fpath = curve.OUTPUT/'fixed-images-per-photo.npz'
    if sha256(zpath)!=results['curves_sha256'] or sha256(fpath)!=fixed['ledger_sha256']:
        raise ValueError('The independent replay files have changed.')
    selected = [('random-100','random-50'),('random-100','random-75'),('image-spread-50','random-50'),
                ('measured-spread-50','random-50')]
    with np.load(zpath) as z:
        np.testing.assert_array_equal(z['ids'],data.val)
        for p in curve.POLICIES:
            np.testing.assert_array_equal(z[p+'-100'],z['random-100'])
        res = {a+' minus '+b:compare(data,z[a],z[b]) for a,b in selected}
    with np.load(fpath) as z:
        np.testing.assert_array_equal(z['held'],data.val)
        for mode,det in fixed['dev'].items():
            n,v=map(int,mode.split('x'))
            ref='2x12' if n*v==24 else '2x6'
            item=compare(data,z[mode],z[ref])
            np.testing.assert_allclose(item['change_pp'],det['change_pp'],atol=1.e-5,rtol=0)
            res[mode+' minus '+ref]=item
    atomic_json(curve.OUTPUT/'verification.json',{'development_foods':len(data.val),'paired_replays':res,
                'checked_subsets':len(results['selections'])+len(fixed['source_selection']),
                'historical_test_evaluations':0})


if __name__ == '__main__':
    run()
