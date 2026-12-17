"""Recompute the locked warnings and endpoint changes using per-image ledgers and source targets."""

import csv
from pathlib import Path

import numpy as np

from .common import atomic_json,read_json,sha256


OUT=Path('research/portionnet/portionnet-joint-reading-band-v1')


def read(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def audit():
    record=read_json(OUT/'results.json')
    rows=read(OUT/'warnings.csv')
    base=read(OUT.parent/'portionnet-large-recipe-volume-v1'/'confirmed-predictions.csv')
    assert [r['photo'] for r in rows]==[r['rgb_member'] for r in base]
    objects=read_json(Path('data/prepared/metafood3d-v2-reproduction-v1/dataset.json'))['objects']
    training=np.array([r['targets'] for r in objects if r['split']=='train'],dtype='f4')
    actual={r['object_id']:r['targets'] for r in objects if r['split']=='val'}
    scales=training.mean(0,dtype='f8')
    y=np.array([actual[r['id']] for r in rows],dtype='f4')
    ids=np.array([r['id'] for r in rows])
    forecasts=lambda items:np.array([[float(r['volume_ml']),float(r['energy_kcal'])] for r in items])
    pred=forecasts(rows)
    np.testing.assert_array_equal(pred,forecasts(base))
    high=y>=np.quantile(training,.75,axis=0)
    for key,s in record['outcomes'].items():
        file=OUT/(key+'-predictions.csv')
        assert sha256(file)==s['ledger']
        rr=read(file)
        assert [r['rgb_member'] for r in rr]==[r['photo'] for r in rows]
        error=abs(forecasts(rr)-y)
        change=error-abs(pred-y)
        np.testing.assert_allclose((error/scales).mean(),s['metrics']['selection_score'],rtol=1.e-6)
        np.testing.assert_allclose([change[high[:,t],t].mean() for t in range(2)],s['large_diff'],atol=1.e-7)
    elig=np.array([int(r['fit_donors'])>=3 and float(r['fit_log_range'])<=.5 and float(r['vote'])>=.7 for r in rows])
    flag=np.array([r['flag']=='True' for r in rows])
    np.testing.assert_array_equal(flag,elig & (abs(np.array([float(r['observed_log_gap']) for r in rows]))>1.e-9))
    logerr=np.abs(np.log((pred[:,1]/pred[:,0])/(y[:,1].astype('f8')/y[:,0])))
    share=abs(pred[:,1]/pred[:,0]/(y[:,1]/y[:,0])-1)>.2
    groups={k:{'count':int(m.sum()),'over_twenty':int(share[m].sum()),
               'density_median_fold_difference':float(np.exp(np.median(logerr[m]))),
               'mean_abs_log':float(logerr[m].mean())} for k,m in [('flag',flag),('eligible_quiet',elig&~flag)]}
    unique=np.unique(ids)
    parts=[]
    shared=[]
    for o in unique:
        yes=(ids==o)&flag
        no=(ids==o)&elig&~flag
        parts.append([logerr[yes].sum(),yes.sum(),logerr[no].sum(),no.sum()])
        if yes.any() and no.any():
            shared.append(logerr[yes].mean()-logerr[no].mean())
    z=np.array(parts)[np.random.default_rng(413).integers(len(unique),size=(25000,len(unique)))].sum(1)
    z=z[(z[:,1]>0)&(z[:,3]>0)]
    d=z[:,0]/z[:,1]-z[:,2]/z[:,3]
    res={'source':sha256(__file__),'input':sha256(OUT/'results.json'),'warning_readings_exactly_equal_parent':True,
         'groups':groups,'flag_minus_eligible_quiet_logerror_ci95':np.quantile(d,[.025,.975]).tolist(),
         'shared_foods':len(shared),'shared_food_greater':int(np.sum(np.array(shared)>0)),
         'shared_food_mean_logdifference':float(np.mean(shared))}
    atomic_json(OUT/'verification.json',res)
    print(res)


if __name__=='__main__':
    audit()
