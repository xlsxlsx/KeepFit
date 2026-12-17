"""Recompute expanded-gallery accuracy per physical plate and check each estimate against its parents."""

from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256


ROOT = Path('research/portionnet')
OUT = ROOT/'ecustfd-blind-card-gallery-v1'


def load(folder, file='predictions.csv'):
    with (folder/file).open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = {(r['photo'],r['condition']):r for r in rows}
    assert len(rows)==len(result)
    return result


def run():
    left_dir, upper_dir = ROOT/'ecustfd-blind-card-placement-v1', ROOT/'ecustfd-orthogonal-rescue-v1'
    ours, left, upper = load(OUT), load(left_dir), load(upper_dir, 'mixed-predictions.csv')
    published = read_json(OUT/'results.json')
    assert published['ledger']==sha256(OUT/'predictions.csv')
    assert published['training_lock']==sha256(OUT/'training-lock.json')
    assert sha256(left_dir/'predictions.csv')==read_json(left_dir/'audit.json')['predictions_sha256']
    assert sha256(upper_dir/'mixed-predictions.csv')==read_json(upper_dir/'results.json')['mixed_ledger']
    assert ours.keys()==left.keys()==upper.keys() and len(ours)==540
    rows = []
    for key, row in ours.items():
        parent, base = upper[key], left[key]
        assert row['parent']==parent['rescued']
        for k in ('actual_ml','actual_g','id','photo','condition','expected','band','cohort','view'):
            assert row[k]==base[k]
        for u in ('ml','g'):
            np.testing.assert_allclose(float(row['parent_'+u]),float(parent['rescued_'+u]),atol=.001,rtol=0)
        entries = {arm:Counter(row[arm].split('|')) for arm in ('parent','more_names','shuffled')}
        assert len(set(c.total() for c in entries.values()))==1
        if key[1]=='original':
            continue
        item={'dish':row['id'],'names_changed':entries['more_names']!=entries['parent'],
              'example':key,'pairs':(row['parent'],row['more_names']),
              'measured_ml':float(row['actual_ml']),'old_ml':float(row['parent_ml']),'new_ml':float(row['more_names_ml'])}
        for m, s in (('direct',base),('parent',row),('more_names',row),('shuffled',row)):
            method='baseline' if m=='direct' else m
            item[m]=np.array([100*abs(float(s[method+'_'+u])/float(s['actual_'+u])-1) for u in ('ml','g')])
        rows.append(item)
    dishes = sorted({r['dish'] for r in rows})
    assert len(rows)==432 and len(dishes)==14
    matrix={m:np.stack([np.mean([r[m] for r in rows if r['dish']==d],axis=0) for d in dishes])
            for m in ('direct','parent','more_names','shuffled')}
    full=matrix['more_names']
    for k in ('parent','more_names','shuffled'):
        np.testing.assert_allclose(matrix[k].mean(0),published['scores']['cards'][k]['dish_mape_ml_g'])
    draws=np.random.default_rng(512207).integers(14,size=(50000,14))
    def stats(data):
        leave_one=(data.sum(0)-data)/(len(data)-1)
        return {'ml_g':data.mean(0).tolist(),'ci95_ml_g':np.quantile(data[draws].mean(1),[.025,.975],axis=0).T.tolist(),
                'leave_one_dish_out_range_ml_g':[leave_one.min(0).tolist(),leave_one.max(0).tolist()]}
    changes=[r for r in rows if r['names_changed']]
    examples=sorted(changes,key=lambda r:r['parent'][0]-r['more_names'][0])
    def compact(r):
        return {k:r[k] for k in ('dish','example','pairs','measured_ml','old_ml','new_ml')}
    output={'source':sha256(__file__),'ledger':published['ledger'],'n':len(rows),'dishes':len(dishes),
            'final':stats(full),'benefit_vs_four_edges':stats(matrix['parent']-full),
            'benefit_vs_direct':stats(matrix['direct']-full),'renamed':len(changes),
            'renamed_gain_tie_loss_ml':[sum(bool(f(r)) for r in changes) for f in
                (lambda r:r['more_names'][0]<r['parent'][0]-1e-6,lambda r:abs(r['more_names'][0]-r['parent'][0])<=1e-6,
                 lambda r:r['more_names'][0]>r['parent'][0]+1e-6)],
            'largest_improvement':compact(examples[-1]),'largest_regression':compact(examples[0])}
    atomic_json(OUT/'verification.json',output)
    print(output,flush=True)


if __name__=='__main__':
    run()
