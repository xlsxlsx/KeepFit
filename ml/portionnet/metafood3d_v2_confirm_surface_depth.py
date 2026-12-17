"""Compare camera-based and direct scan-depth estimators using paired training folds and the same images."""

import csv
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from . import metafood3d_v2_surface_shading as surface
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


def direct(data,ids,slots,features,native,fit,held,shuffle=False):
    f,q=[np.flatnonzero(np.isin(ids,a)) for a in (fit,held)]
    parts=[surface.similarities(v,f,q,i!=0) for i,v in enumerate(features)]
    k,r=[sum(w*p[i] for w,p in zip((.55,.20,.25),parts,strict=True)) for i in (0,1)]
    k.flat[::len(k)+1]+=.35
    pos=np.searchsorted(data.train,ids[f])
    # Keep each food's own set of three thickness targets; shuffle their correspondence with its views.
    ss=slots[f].copy()
    if shuffle:
        rng=np.random.default_rng(741)
        for row in ss.reshape(-1,3):
            original=row.copy()
            row[:]=np.roll(original,int(rng.integers(1,3)))
    y=native[pos,ss,2]
    mu=y.mean()
    return q,mu+r@cho_solve(cho_factor(k,check_finite=False),y-mu,check_finite=False)


def run():
    model,ruler=surface.model,surface.ruler
    data=model.Development.load(model.PREPARED)
    pose=ruler.physical.pose.load(data)
    ids,slots=pose['ids'],pose['slots']
    rgb,outline,rgb_proof=ruler.physical.visible.visual.rgb_inputs(data)
    depth,depth_proof=ruler.physical.visible.visual.checked_moge(ruler.physical.visible.DENSE,data,ruler.physical.visible.WEIGHT_SHA256)
    features=[rgb[0][ids,slots],outline[ids,slots],depth[ids,slots]]
    native,hull=ruler.scans(data,data.train)
    assets=(rgb[0],outline,depth,ids,slots,(native,hull))
    rules=(.5,1.)
    cv={r:[] for r in rules}
    for seed in (7,53):
        for_fit=ids[:len(data.train)*3]
        target=native[np.searchsorted(data.train,for_fit),slots[:len(for_fit)],2]
        actual=np.zeros((len(for_fit),2))
        folds=[]
        for fit,held in data.folds(seed):
            ix=np.flatnonzero(np.isin(for_fit,held))
            h,_,diag=ruler.forecast(data,assets,fit,held,pose[str(seed)][ix])
            q,guess=direct(data,ids,slots,features,native,fit,held)
            np.testing.assert_array_equal(ix,q)
            np.testing.assert_array_equal(h,q)
            actual[q]=np.column_stack((diag['thickness'],guess))
            folds.append(q)
        base=abs(np.exp(actual[:,0]-target)-1)*100
        for r in rules:
            loss=abs(np.exp((1-r)*actual[:,0]+r*actual[:,1]-target)-1)*100
            delta=loss-base
            cv[r].append({'mean_delta_pp':float(delta.mean()),'median_loss_pct':float(np.median(loss)),
                'wins':int(sum(delta[q].mean()<0 for q in folds)),
                'drop_best':float(np.sort(delta.reshape(-1,3).mean(1))[1:].mean())})
    valid=[r for r in rules if all(v['mean_delta_pp']<0 and v['wins']>=4 and v['drop_best']<0 for v in cv[r])]
    chosen=min(valid,key=lambda r:np.mean([v['mean_delta_pp'] for v in cv[r]]),default=0.)
    lock=surface.OUTPUT/'depth-training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'direct_kernel':sha256(surface.__file__),'image_features':rgb_proof,
                      'monocular_depth_sha':depth_proof['features_sha256'],'choice':chosen,'folds':cv,
                      'status':'Follow-up analysis after observing development direct-depth diagnostics. Numerical choice uses training folds.'})
    q,guess=direct(data,ids,slots,features,native,data.train,data.val)
    _,wrong=direct(data,ids,slots,features,native,data.train,data.val,True)
    _,_,diag=ruler.forecast(data,assets,data.train,data.val,pose['dev'])
    source=ruler.OUTPUT/'single-photo-with-thickness.csv'
    assert sha256(source)==read_json(ruler.OUTPUT/'side-output-verification.json')['ledger_sha256']
    with source.open(encoding='utf-8',newline='') as f:
        old=list(csv.DictReader(f))
    ref=np.log([float(v['view_depth_scan_units']) for v in old])
    np.testing.assert_allclose(ref,diag['thickness'],atol=1.e-9)
    primary=surface.parent.OUTPUT/'confirmed-predictions.csv'
    assert sha256(primary)==read_json(surface.parent.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    with primary.open(encoding='utf-8',newline='') as f:
        anchor=list(csv.DictReader(f))
    selected=(1.-chosen)*ref+chosen*guess
    outputs=[]
    for i,(item,a,b) in enumerate(zip(q,old,anchor,strict=True)):
        assert a['object_id']==b['object_id']==data.objects[ids[item]]['object_id']
        assert a['rgb_member']==b['rgb_member']==data.objects[ids[item]]['views'][slots[item]]
        outputs.append({**{k:b[k] for k in ('object_id','rgb_member','volume_ml','energy_kcal')},
                'view_depth_scan_units':float(np.exp(selected[i])),'old_view_depth_scan_units':float(np.exp(ref[i])),
                'direct_view_depth_scan_units':float(np.exp(guess[i]))})
    path=surface.OUTPUT/'single-photo-with-depth.csv'
    save_csv(path,outputs)
    native_dev,_=ruler.scans(data,data.val)
    target=native_dev[:,:,2].reshape(-1)
    ref_error=abs(np.exp(ref-target)-1).reshape(-1,model.VIEWS)*100
    large=data.targets[data.val,0]>=np.quantile(data.targets[data.train,0],.75)
    stats={}
    for key,p in [('camera',ref),('direct',guess),('direct-wrong-angle',wrong),('selected',selected)]:
        err=abs(np.exp(p-target)-1).reshape(-1,model.VIEWS)*100
        d=(err-ref_error).mean(1)
        draw=np.random.default_rng(226).integers(len(d),size=(20000,len(d)))
        stats[key]={'median_relative_pct':float(np.median(err)),'mean_relative_pct':float(err.mean()),
            'large_mean_relative_pct':float(err[large].mean()),'delta_mean_pp':float(d.mean()),
            'ci95_pp':np.quantile(d[draw].mean(1),[.025,.975]).tolist(),'object_wins':int((d< -1.e-8).sum())}
    with path.open(encoding='utf-8',newline='') as f:
        records=list(csv.DictReader(f))
    assert all(k in r and r[k]==a[k] for r,a in zip(records,anchor,strict=True) for k in ('object_id','rgb_member','volume_ml','energy_kcal'))
    atomic_json(surface.OUTPUT/'depth-verification.json',{'training_lock':sha256(lock),'comparisons':stats,
                 'large_foods':int(large.sum()),'new_ledger':sha256(path),'old_depth':sha256(source),'volume_energy':sha256(primary),
                 'unchanged_volume_kcal_rows':len(records),'historical_test_evaluations':0})
    print(chosen,stats,flush=True)


if __name__=='__main__':
    run()
