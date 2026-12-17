"""Recover the source render's pixels per native scan unit and test what thickness still adds."""

from itertools import product

import numpy as np
from scipy.spatial import ConvexHull

from . import metafood3d_v2_learned_foreshortening as previous
from . import metafood3d_v2_upright_area as physical
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics,save_predictions


OUTPUT=previous.OUTPUT.parent/'portionnet-render-native-ruler-v1'
MODES=('ruler-over-flat','thickness-over-ruler','full-over-direct')


def scans(data,which):
    source=data.root/'geometry.npz'
    if sha256(source)!=read_json(data.root/'dataset.json')['cache_sha256'][source.name]:
        raise ValueError('Native scans changed.')
    calibration=read_json(physical.pose.POSE)
    rotations=np.array(calibration['rotation_columns_right_up_near'])
    parallax=np.array(calibration['parallax'])
    pos=data.view_indices[which,0]//VIEWS
    with np.load(source) as z:
        points=z['points'][pos].astype(np.float64)
        extent=z['extents'][pos]
    radius=np.median(extent/np.ptp(points,axis=1),axis=1)
    np.testing.assert_allclose(np.ptp(points,axis=1)*radius[:,None],extent,rtol=1.e-5)
    hull=np.array([ConvexHull(v).volume for v in points])*radius**3
    bands=[]
    for rotation,p in zip(rotations,parallax,strict=True):
        cam=points@rotation
        screen=cam[:,:,:2]/(1-p*cam[:,:,2:])
        xy=np.ptp(screen,axis=1)*radius[:,None]
        depth=np.ptp(cam[:,:,2],axis=1)*radius
        bands.append(np.column_stack((xy,depth)))
    return np.log(np.stack(bands,axis=1)),np.log(hull)


def gallery(x,fit,held_ids,held_slots):
    return physical.object_kernel(x[fit].mean(1),x[held_ids,held_slots])


def numeric(x,anchor,held_ids,slots):
    a=x[anchor]
    center=a.mean((0,1))
    scale=a.std((0,1)).clip(.02)
    known=((a-center)/scale).clip(-5.,5.).mean(1)
    def similarity(rows):
        dots=rows@known.T/known.shape[-1]
        dist=(np.square(rows).mean(1,keepdims=True)+np.square(known).mean(1)-2*dots).clip(0.)
        return .2*dots+np.exp(-.6*dist)
    return similarity(known),similarity(((x[held_ids,slots]-center)/scale).clip(-5.,5.))


def solve(kernel,labels):
    k,r=kernel
    center=labels.mean(0)
    gram=k.astype(np.float64).copy()
    gram.flat[::len(gram)+1]+=1.8
    return center+r@np.linalg.solve(gram,labels-center)


def forecast(data,assets,fit,held,probability):
    features,outline,depth,ids,slots,train_geometry=assets
    if np.intersect1d(fit,held).size or not np.isin(fit,data.train).all():
        raise ValueError('Held food entered the camera fit.')
    h=np.flatnonzero(np.isin(ids,held))
    q,s=ids[h],slots[h]
    f=np.searchsorted(data.train,fit)
    native,hull=(v[f] for v in train_geometry)
    photo=np.log(224.)+outline[:,:,[2,1]]
    scale=photo[fit]-native[:,:,:2]
    per_view=np.median(scale,axis=0)
    common=np.median(scale,axis=(0,1))
    log_diam=photo[q,s].mean(1)
    fixed_diameter=log_diam-common.mean()
    inferred_diameter=log_diam-(probability@per_view).mean(1)
    xy=native[:,:,:2].sum(2)
    relative_depth=native[:,:,2]-.5*xy
    packing=hull[:,None]-xy-native[:,:,2]
    filling=np.log(data.targets[fit])-hull[:,None]
    rgb=gallery(features,fit,q,s)
    geometry=[numeric(x,fit,q,s) for x in (outline,depth)]
    bank=tuple(rgb[i]+.35*geometry[0][i]+.4*geometry[1][i] for i in (0,1))
    labels=np.concatenate((relative_depth,packing,np.log(data.targets[fit])),axis=1)
    predict=solve(bank,labels)
    wrong=physical.visible.shuffled_group_rows(data,fit)
    scrambled=solve(bank,labels[wrong,:2*VIEWS])
    fill=solve(rgb,filling)
    def expectation(x):
        return (x*probability).sum(1)
    depth_ratio=predict[:,:VIEWS]
    shape=depth_ratio+predict[:,VIEWS:2*VIEWS]
    direct=predict[:,-2:]
    avg_shape=shape.mean(1)
    predicted_shape=expectation(shape)
    def amount(diameter,correction):
        return np.exp((3*diameter[:,None]+correction[:,None]+fill).clip(-2,10))
    outputs={'direct':np.exp(direct.clip(-2,10)),'flat':amount(fixed_diameter,avg_shape),
             'ruler':amount(inferred_diameter,avg_shape),'full':amount(inferred_diameter,predicted_shape),
             'scrambled':amount(inferred_diameter,expectation(scrambled[:,:VIEWS]+scrambled[:,VIEWS:])),
             'known-camera-diagnostic':amount(log_diam-per_view[s].mean(1),shape[np.arange(len(h)),s])}
    diag={'native_diameter':inferred_diameter,'fixed_diameter':fixed_diameter,
          'known_diameter':log_diam-per_view[s].mean(1),'thickness':inferred_diameter+expectation(depth_ratio),
          'prior_thickness':inferred_diameter+relative_depth.mean(),'shape':predicted_shape,'fill':fill,
          'fitted_px_per_unit':np.exp(per_view).tolist(),
          'between_food_log_scale_sd':float(scale.mean((1,2)).std())}
    return h,outputs,diag


def predict_mode(ref,forecasts,mode,step):
    pairs={'ruler-over-flat':('flat','ruler'),'thickness-over-ruler':('ruler','full'),
           'full-over-direct':('direct','full')}
    a,b=pairs[mode]
    return physical.visible.visual.transfer(ref,forecasts[a],forecasts[b],step)


def run():
    data=Development.load(PREPARED)
    bg=physical.pose.load(data)
    ids,slots=bg['ids'],bg['slots']
    rgb,shape,digest=physical.visible.visual.rgb_inputs(data)
    depth,stamp=physical.visible.visual.checked_moge(physical.visible.DENSE,data,physical.visible.WEIGHT_SHA256)
    assets=rgb[0],shape,depth,ids,slots,scans(data,data.train)
    strong,provenance=physical.parent.training_reference(data)
    base=strong.reshape(-1,2)
    truth=data.targets[ids[:len(base)]]
    trials={k:[] for k in product(MODES,(.125,.25,.5,1.),(0,1))}
    for seed in physical.pose.SEEDS:
        guessed={}
        folds=[]
        for f,h in data.folds(seed):
            ix=np.flatnonzero(np.isin(ids[:len(base)],h))
            rows,values,_=forecast(data,assets,f,h,bg[str(seed)][ix])
            np.testing.assert_array_equal(ix,rows)
            for name,values_at_rows in values.items():
                guessed.setdefault(name,np.full_like(base,np.nan))[ix]=values_at_rows
            folds.append(ix)
        for (name,step,t),runs in trials.items():
            pred=predict_mode(base,guessed,name,step)
            d=(abs(pred-truth)-abs(base-truth))[:,t]
            runs.append({'mean':float(d.mean()),'folds':[float(d[i].mean()) for i in folds],
                         'large':float(d[truth[:,t]>=np.quantile(truth[:,t],.75)].mean())})
    rows=[]
    for (mode,step,t),runs in trials.items():
        passed=all(r['mean']<0 and r['large']<=0 and sum(v<0 for v in r['folds'])>=4 for r in runs)
        rows.append({'mode':mode,'step':step,'endpoint':t,'runs':runs,'mean':float(np.mean([r['mean'] for r in runs])),'qualified':passed})
    choices={}
    for label in ('locked','training-best'):
        choices[label]=[min((r for r in rows if r['endpoint']==t and (r['qualified'] or label=='training-best')),
                             key=lambda r:r['mean'],default=None) for t in (0,1)]
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'script_sha256':sha256(__file__),'dataset':data.fingerprint,'choices':choices,'trials':rows,
                'rgb':digest,'depth':stamp['features_sha256'],'strong_reference':provenance,
                'pose_calibration':sha256(physical.pose.POSE),'pose_inference':sha256(physical.pose.OUTPUT/'features.json'),
                'selection_dev_labels':0,'historical_test_evaluations':0})
    h,values,diag=forecast(data,assets,data.train,data.val,bg['dev'])
    ledger=physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(ledger)!=read_json(physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Reference ledger changed.')
    anchor=open_ledger(ledger,data)
    results={}
    for label,rules in choices.items():
        new=anchor.reshape(-1,2).copy()
        for t,r in enumerate(rules):
            if r:
                new[:,t]=predict_mode(anchor.reshape(-1,2),values,r['mode'],r['step'])[:,t]
        new=new.reshape(anchor.shape)
        path=OUTPUT/(label+'-predictions.csv')
        save_predictions(path,data,new,data.val)
        np.testing.assert_array_equal(new,open_ledger(path,data))
        results[label]={'metrics':metrics(data,new,data.val),'paired':paired(data,anchor,new),'sha256':sha256(path)}
    # Held scans enter only after all deployable outputs and selection have been written.
    geom,hull=scans(data,data.val)
    actual=geom[:,:,:2].mean(2).ravel()
    actual_depth=geom[:,:,2].ravel()
    def relative(log_pred,log_true):
        raw=100*abs(np.expm1(log_pred-log_true))
        return {'median_pct':float(np.median(raw)),'mean_pct':float(raw.mean()),'p90_pct':float(np.quantile(raw,.90))}
    checks={k:relative(diag[k],actual) for k in ('fixed_diameter','native_diameter','known_diameter')}
    checks.update({k:relative(diag[k],actual_depth) for k in ('prior_thickness','thickness')})
    true_hull=np.repeat(hull,VIEWS)
    scan_fill=np.exp((true_hull[:,None]+diag['fill']).clip(-2,10))
    true_fill=np.repeat(np.log(data.targets[data.val])-hull[:,None],VIEWS,axis=0)
    image_hull=3*diag['native_diameter']+diag['shape']
    ideal_material=np.exp((image_hull[:,None]+true_fill).clip(-2,10))
    end={'outputs':results,'reference':metrics(data,anchor,data.val),'native_length_errors':checks,
         'standalone':{k:metrics(data,v.reshape(anchor.shape),data.val) for k,v in values.items()},
         'measured_scan_hull_predicted_fill_diagnostic':metrics(data,scan_fill.reshape(anchor.shape),data.val),
         'predicted_hull_true_material_diagnostic':metrics(data,ideal_material.reshape(anchor.shape),data.val),
         'scale_between_food_log_sd_training':diag['between_food_log_scale_sd'],'xy_pixels_per_native_by_angle':diag['fitted_px_per_unit'],
         'training_lock_sha256':sha256(lock),'reference_sha256':sha256(ledger),'historical_test_evaluations':0}
    atomic_json(OUTPUT/'results.json',end)
    print('Native ruler',checks,{k:v['metrics']['selection_score'] for k,v in results.items()},flush=True)


if __name__=='__main__':
    run()
