"""Apply frozen single-image energy estimates across cameras and flag unfamiliar photos without energy labels."""

import csv
import numpy as np
from scipy.spatial.distance import cdist

from . import nutrition5k_recipe_portion_interaction as model
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


source,study=model.source,model.study
OUTPUT=model.OUTPUT.parent/'real-capture-shift-v1'
BRANCHES=('global','geometry','mirror-average')


def foreign_features(control):
    root=source.OUTPUT/'external-features'
    assert sha256(root/'features.npz')==read_json(root/'feature-source.json')['sha256']
    with np.load(root/'features.npz') as a:
        names=a['ids'].tolist()
        x={k:a[k].astype(float) for k in source.BRANCHES}
    assert names[0]==control and sha256(root/'food-features.npz')==read_json(root/'features.json')['file']
    with np.load(root/'food-features.npz') as a:
        np.testing.assert_array_equal(names,a['ids'])
        x['recipe']=a['recipe'].astype(float)
        x['mirror-average']=(x['recipe']+a['flipped'].astype(float))/2
    return names,x


def distances(train,query,dates):
    blocks=[]
    for name in BRANCHES:
        a=train[name]
        b=query[name]
        if name=='geometry':
            # Geometry is small and heterogeneously scaled, including plate coverage and aspect.
            scale=np.std(a,axis=0).clip(.01)
            dist=cdist(b/scale,a/scale)/np.sqrt(len(scale))
        else:
            dist=cdist(b,a,metric='cosine')
        by_day=np.stack([dist[:,dates==d].min(1) for d in np.unique(dates)],axis=1)
        blocks.append(np.partition(by_day,2,axis=1)[:,2])
    return np.column_stack(blocks)


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    pool=read_json(study.full.OUTPUT/'training-pool.json')
    cfg=read_json(study.coverage.OUTPUT/'selection.json')
    train=sorted(pool['old_training']+pool['new_ids'])
    held=cfg['before']+cfg['new_dates']
    control=cfg['before'][0]
    train_dates=np.array([study.real.frame_date(k) for k in train])
    assert not set(train_dates)&{study.real.frame_date(k) for k in held}
    native=source.training_features(train+held)
    train_x={k:v[:len(train)] for k,v in native.items()}
    oof=np.empty((len(train),len(BRANCHES)))
    for day in np.unique(train_dates):
        val=train_dates==day
        f={k:v[~val] for k,v in train_x.items()}
        q={k:v[val] for k,v in train_x.items()}
        oof[val]=distances(f,q,train_dates[~val])
    typical=np.median(oof,axis=0).clip(1.e-8)
    # The detector is fixed using only same-rig RGBs, without using calorie data or foreign images.
    signals=lambda values: np.column_stack((values,np.max(values/typical,axis=1)))
    thresholds=np.quantile(signals(oof),.95,axis=0)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'energy_model':sha256(model.OUTPUT/'training-lock.json'),
        'calibration':'leave one training date out; third closest distinct date; 95th percentile',
        'train_photos':len(train),'train_dates':len(np.unique(train_dates)),'channels':[*BRANCHES,'joint'],
        'normalizers':typical.tolist(),'thresholds':thresholds.tolist()})
    ext_names,ext=foreign_features(control)
    all_x={k:np.concatenate((v,ext[k])) for k,v in native.items()}
    all_ids=train+held+ext_names
    q=np.arange(len(train),len(all_ids))
    risks=signals(distances(train_x,{k:v[q] for k,v in all_x.items()},train_dates))
    flags=risks>thresholds
    cfg_model=read_json(model.OUTPUT/'training-lock.json')
    y_train,invalid=study.real.food_records(set(train))
    assert not invalid
    amounts=study.mass.targets(train,y_train)
    preds=model.compare(all_x,np.arange(len(train)),q,amounts,train_dates,cfg_model['setup'])
    name=tuple(cfg_model['locked']) if isinstance(cfg_model['locked'],list) else cfg_model['locked']
    kcal=preds[name]
    with (model.OUTPUT/'single-photo-kcal.csv').open(encoding='utf-8',newline='') as stream:
        ref={r['dish']:float(r['locked']) for r in csv.DictReader(stream)}
    np.testing.assert_allclose(kcal[:len(held)],[ref[k] for k in held],atol=1.e-8)
    np.testing.assert_allclose(kcal[len(held)],ref[control],atol=1.)
    phone_reference=read_json(source.OUTPUT/'results.json')
    index={r['dish_id']:r for r in phone_reference['rows']}
    np.testing.assert_allclose(preds['original'][len(held)+1:],[index[k]['predicted_kcal'] for k in ext_names[1:]],atol=1.e-7)
    def row(i,k):
        return {'dish':k,'predicted_kcal':float(kcal[i]),'capture_warning':bool(flags[i,-1]),
                'image_domain':'cafeteria' if i<len(held) else 'phone','distance_ratio':float(risks[i,-1])}
    use=np.r_[np.arange(len(held)),np.arange(len(held)+1,len(q))]
    dest=OUTPUT/'single-photo-kcal.csv'
    save_csv(dest,[row(i,all_ids[len(train)+i]) for i in use])
    real_records,_=study.real.food_records(set(held))
    truth=np.zeros(len(q))
    valid=[i for i,k in enumerate(held) if k in real_records]
    truth[valid]=study.mass.targets([held[i] for i in valid],real_records)[:,2]
    mobile=np.arange(len(held)+1,len(q))
    truth[mobile]=[index[k]['true_kcal'] for k in ext_names[1:]]
    strict={str(r['dish']) for r in phone_reference['annotation_audit']['comparison']
               if r['metadata']==r['manual_image_regions'] and str(r['dish'])!='169'}
    cohorts={'cafeteria':np.asarray(valid),'new_dates':np.array([i for i in valid if held[i] in cfg['new_dates']]),
        'phone':mobile,'phone_audited':np.array([i for i in mobile if all_ids[len(train)+i] in strict])}
    results={}
    for label,ix in cohorts.items():
        high=flags[ix,-1]
        subsets={'all':ix,'flagged':ix[high],'unflagged':ix[~high]}
        results[label]={'size':len(ix),'flagged_by_method':dict(zip([*BRANCHES,'joint'],flags[ix].sum(0).tolist())),
              'scores':{k:{'n':len(sel),**source.score(truth[sel],kcal[sel])} for k,sel in subsets.items() if len(sel)}}
    ix=cohorts['cafeteria']
    days=np.array([study.real.frame_date(held[i]) for i in ix])
    dates,inv=np.unique(days,return_inverse=True)
    draw=np.random.default_rng(402).integers(len(dates),size=(12000,len(dates)))
    sums=np.bincount(inv,weights=truth[ix])
    err=np.bincount(inv,weights=abs(kcal[ix]-truth[ix]))
    ci=np.quantile(100*err[draw].sum(1)/sums[draw].sum(1),[.025,.975])
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'ledger':sha256(dest),'results':results,'cafeteria_wape_ci95':ci.tolist(),
               'identical_energy_predictions_on_all_same_rig_photos':len(held),'duplicate_photo_control':control})
    print(results,ci,flush=True)


if __name__=='__main__':
    run()
