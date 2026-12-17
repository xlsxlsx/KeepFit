"""Recompute real-plate errors from source tables and apply the locked recipe-area rule to phone photos."""

import csv
from datetime import datetime, timezone
import numpy as np

from . import nutrition5k_recipe_portion_interaction as experiment
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUTPUT = experiment.OUTPUT
external = experiment.source
study = experiment.study


def verify_plates():
    metrics = read_json(OUTPUT/'results.json')
    table = OUTPUT/'single-photo-kcal.csv'
    assert sha256(table)==metrics['ledger']
    with table.open(encoding='utf-8',newline='') as source:
        rows = {r['dish']:r for r in csv.DictReader(source)}
    actual = {}
    for csv_file in study.real.PILOT.glob('dish_metadata_cafe*.csv'):
        with csv_file.open(encoding='utf-8',newline='') as stream:
            for r in csv.reader(stream):
                if r[0] in rows and min(float(r[1]),float(r[2]))>0:
                    total = float(r[1])
                    assert abs(sum(float(v) for v in r[9::7])-total) < max(1.,.02*total)
                    actual[r[0]] = total
    plan = read_json(study.coverage.OUTPUT/'selection.json')
    before = [k for k in plan['before'] if k in actual]
    after = [k for k in plan['new_dates'] if k in actual]
    assert len(before)==100 and len(after)==31 and not set(before)&set(after)
    groups = {}
    for label,ids in [('original',before),('unseen',after),('all',before+after)]:
        y = np.array([actual[k] for k in ids])
        p = np.array([float(rows[k]['locked']) for k in ids])
        old = np.array([float(rows[k]['parent']) for k in ids])
        summary = external.score(y,p)
        for field in ('mae_kcal','wape_pct','mape_pct'):
            np.testing.assert_allclose(summary[field],metrics['scores'][label]['locked'][field],atol=1.e-9)
        dates = np.array([datetime.fromtimestamp(int(k[5:]),timezone.utc).date().isoformat() for k in ids])
        boot = np.random.default_rng(9049)
        # Sample dates within each evaluation cohort and compute a single pooled ratio for every resample.
        sums = 0.
        for source_ids in (before,after):
            subgroup = np.isin(ids,source_ids)
            days = np.unique(dates[subgroup])
            if len(days):
                pairs = np.array([[y[dates==d].sum(),abs(y[dates==d]-p[dates==d]).sum(),
                                   abs(y[dates==d]-old[dates==d]).sum()] for d in days])
                sums += pairs[boot.integers(len(days),size=(16000,len(days)))].sum(1)
        sampled = 100*sums[:,1]/sums[:,0]
        difference = 100*(sums[:,1]-sums[:,2])/sums[:,0]
        groups[label] = {'n':len(y),**summary,'wape_day_ci95':np.quantile(sampled,[.025,.975]).tolist(),
                       'delta_wape_day_ci95':np.quantile(difference,[.025,.975]).tolist(),
                       'model_better':int((abs(p-y)<abs(old-y)).sum())}
    return groups


def phone():
    orig = external.OUTPUT
    spec = read_json(orig/'protocol.json')
    snapshot = read_json(OUTPUT/'training-lock.json')
    chosen = snapshot['locked']
    selected = chosen if isinstance(chosen,str) else tuple(chosen)
    data = orig/'external-features'
    files = [('features.npz','feature-source.json','sha256'),('food-features.npz','features.json','file')]
    for f,r,key in files:
        assert sha256(data/f)==read_json(data/r)[key]
    plan = read_json(study.full.OUTPUT/'training-pool.json')
    train = sorted(plan['old_training']+plan['new_ids'])
    x = external.training_features(train)
    keys = [spec['reference_control'],*spec['single_image_dish_ids']]
    with np.load(data/'features.npz') as a,np.load(data/'food-features.npz') as b:
        np.testing.assert_array_equal(a['ids'],keys)
        np.testing.assert_array_equal(b['ids'],keys)
        extra = {k:a[k].astype(float) for k in external.BRANCHES}
        orig_food = b['recipe'].astype(float)
        extra.update({'recipe':orig_food,'mirror-average':(orig_food+b['flipped'].astype(float))/2})
    for k,mat in extra.items():
        x[k] = np.concatenate((x[k],mat),axis=0)
    rec,_ = study.real.food_records(set(train))
    actual = study.mass.targets(train,rec)
    f = np.arange(len(train))
    q = np.arange(len(train),len(train)+len(keys))
    dates = np.array([study.real.frame_date(k) for k in train])
    out = experiment.compare(x,f,q,actual,dates,snapshot['setup'])
    forecasts = OUTPUT/'phone-forecasts.csv'
    save_csv(forecasts,[{'dish':k,'original':float(out['original'][i]),'locked':float(out[selected][i])} for i,k in enumerate(keys)])
    official = read_json(orig/'results.json')
    assert abs(official['control']['frozen_kcal']-out['original'][0])<1.e-6
    source_rows = {v['dish_id']:v for v in official['rows']}
    old = np.array([source_rows[k]['predicted_kcal'] for k in keys[1:]])
    truth = np.array([source_rows[k]['true_kcal'] for k in keys[1:]])
    np.testing.assert_allclose(old,out['original'][1:],atol=1.e-8)
    p = out[selected][1:]
    clean = np.array([k!='169' for k in keys[1:]])
    return {'source_results':sha256(orig/'results.json'),'phone_predictions':sha256(forecasts),
            'all':external.score(truth,p),'without_suspect_169':external.score(truth[clean],p[clean]),
            'original':external.score(truth,old),'number_better':int((abs(p-truth)<abs(old-truth)).sum())}


if __name__=='__main__':
    audit = {'source':sha256(__file__),'experiment_results':sha256(OUTPUT/'results.json'),
             'training_lock':sha256(OUTPUT/'training-lock.json'),'fixed_camera':verify_plates(),'phone':phone()}
    atomic_json(OUTPUT/'verification.json',audit)
    print(audit['fixed_camera']['all'],audit['phone'],flush=True)
