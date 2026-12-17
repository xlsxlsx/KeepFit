"""Recompute real-plate energy errors and day-cluster uncertainty from original weighed meal tables."""

import csv
from datetime import datetime, timezone
import numpy as np

from .common import atomic_json, sha256
from .nutrition5k_training_range_verify import ROOT, RAW, RANGE, get, ledger, summarize


OUTPUT = ROOT/'real-recipe-camera-v1'


def run():
    scores = get(OUTPUT/'results.json')
    predictions = ledger(OUTPUT/'single-photo-kcal.csv',scores['predictions'])
    selection = get(RANGE/'selection.json')
    pool = get(ROOT/'real-full-training-days-v1'/'training-pool.json')
    train = set(pool['old_training']+pool['new_ids'])
    day = lambda k: datetime.fromtimestamp(int(k.split('_')[-1]),timezone.utc).date().isoformat()
    assert len(train)==905 and not set(map(day,train))&set(map(day,predictions))
    truth = {}
    for path in sorted(RAW.glob('dish_metadata_cafe*.csv')):
        with path.open(encoding='utf-8',newline='') as stream:
            for row in csv.reader(stream):
                if row[0] in predictions and float(row[1])>0 and float(row[2])>0:
                    kcal = float(row[1])
                    assert row[0] not in truth and abs(sum(map(float,row[9::7]))-kcal)<max(1.,.02*kcal)
                    truth[row[0]] = kcal
    assert predictions.keys()-truth.keys()==scores['invalid'].keys()
    groups = {}
    for label,ids in [('original',selection['before']),('unseen',selection['new_dates']),('all',list(predictions))]:
        ids = [i for i in ids if i in truth]
        days, inverse = np.unique([day(k) for k in ids],return_inverse=True)
        y = np.array([truth[k] for k in ids])
        p = np.array([float(predictions[k]['locked']) for k in ids])
        errors = abs(p-y)
        metrics = summarize(y,p)
        for k,v in metrics.items():
            np.testing.assert_allclose(v,scores['scores'][label]['locked'][k],rtol=1.e-9)
        rng = np.random.default_rng(196)
        sample = rng.integers(len(days),size=(12000,len(days)))
        den = np.bincount(inverse,weights=y)
        num = np.bincount(inverse,weights=errors)
        ci = np.quantile(100*num[sample].sum(1)/den[sample].sum(1),[.025,.975])
        worst = int(np.argmax(errors))
        per_day = {str(k):{'dishes':int((inverse==i).sum()),'wape_pct':float(100*num[i]/den[i])} for i,k in enumerate(days)}
        by_amount = {}
        for name,mask in [('below_100_kcal',y<100),('100_to_399_kcal',(y>=100)&(y<400)),('400_or_more',y>=400)]:
            if mask.any():
                by_amount[name] = {'n':int(mask.sum()),**summarize(y[mask],p[mask]),
                                 'mean_signed_kcal':float(np.mean(p[mask]-y[mask]))}
        groups[label] = {'n':len(ids),'days':len(days),**metrics,'within_20':int((errors/y<=.2).sum()),
            'wape_ci95_by_day':ci.tolist(),'days_detail':per_day,'amount_ranges':by_amount,
            'largest_absolute_error':{'dish':ids[worst],'actual_kcal':y[worst],'predicted_kcal':p[worst]}}
    atomic_json(OUTPUT/'verification.json',{'source':sha256(__file__),'predictions':scores['predictions'],
            'weighed_data':[sha256(f) for f in sorted(RAW.glob('dish_metadata_cafe*.csv'))],
            'training':len(train),'excluded':list(predictions.keys()-truth.keys()),'summary':groups})
    print([(k,v['n'],v['within_20'],v['wape_ci95_by_day']) for k,v in groups.items()])


if __name__=='__main__':
    run()
