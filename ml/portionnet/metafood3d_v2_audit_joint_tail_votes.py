"""Check physical error against the signed parent ledger and count the directions of joint adjustments."""

import csv
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256


OUT=Path('research/portionnet/portionnet-joint-tail-votes-v1')
PARENT=OUT.parent/'portionnet-large-recipe-volume-v1'/'confirmed-predictions.csv'


def load(path):
    with path.open(encoding='utf8', newline='') as f:
        rows=list(csv.DictReader(f))
    keys=[(r['object_id'],r['rgb_member']) for r in rows]
    def values(names):
        return np.array([[float(r[n]) for n in names] for r in rows])
    return keys, values(('true_volume_ml','true_energy_kcal')), values(('volume_ml','energy_kcal'))


def run():
    document=read_json(OUT/'results.json')
    assert document['parent']==sha256(PARENT)==sha256(OUT/'selected-predictions.csv')
    keys, truth, old=load(PARENT)
    foods, inverse, counts=np.unique([i for i,_ in keys],return_inverse=True,return_counts=True)
    assert len(keys)==len(set(keys))==1020 and len(foods)==51 and np.all(counts==20)
    trial=OUT/'best-training-attempt-predictions.csv'
    assert sha256(trial)==document['development']['best-training-attempt']['ledger']
    new_keys, new_y, new=load(trial)
    assert new_keys==keys
    np.testing.assert_array_equal(new_y,truth)
    np.testing.assert_allclose(abs(new-truth).mean(0),document['development']['best-training-attempt']['mean_errors'])
    delta=new-old
    changed=np.any(delta!=0,axis=1)
    np.testing.assert_array_equal(np.sign(delta[:,0]),np.sign(delta[:,1]))
    toward=((truth-old)*delta>0).sum(1)[changed]
    per_food=(abs(new-truth)-abs(old-truth))
    d=np.array([per_food[inverse==i].mean(0) for i in range(len(foods))])
    draws=np.random.default_rng(29013).integers(len(foods),size=(30000,len(foods)))
    lo,hi=np.quantile(d[draws].mean(1),[.025,.975],axis=0)
    atomic_json(OUT/'audit.json', {'predictions':sha256(trial),'parent':sha256(PARENT),'foods':len(foods),
        'photos':len(keys),'edits':int(changed.sum()),'raise':int((delta[:,0]>0).sum()),'lower':int((delta[:,0]<0).sum()),
        'toward_neither_one_both':np.bincount(toward,minlength=3).tolist(),
        'delta_mae_ml_kcal':d.mean(0).tolist(),'delta_mae_ci95_ml_kcal':np.stack((lo,hi),axis=1).tolist(),
        'per_food_delta':dict(zip(foods,d.tolist(),strict=True))})


if __name__=='__main__':
    run()
