"""Distill nonconvex visual-hull occupancy into one-image food estimates."""

from argparse import ArgumentParser
from itertools import product

import numpy as np

from . import metafood3d_v2_registered_empty_space as carve
from . import metafood3d_v2_projected_scale as ruler
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics,save_predictions


OUTPUT=carve.OUTPUT
ARMS=('visible-notch','all cues','strict carve','wrong food')
STEPS=(.125,.25,.5,1.)


def geometry(data,phase):
    path=OUTPUT/(phase+'-geometry.npz')
    receipt=read_json(OUTPUT/(phase+'-geometry.json'))
    if receipt['dataset']!=data.fingerprint or receipt['sha256']!=sha256(path):
        raise ValueError('Visual hull teaching input changed.')
    with np.load(path) as z:
        result=dict(z)
    np.testing.assert_array_equal(result['ids'],data.train if phase=='train' else data.val)
    return result,receipt['sha256']


def readouts(data,features,labels,fit,held):
    rgb,outline,depth,visible,ids,slots=features
    f=np.searchsorted(data.train,fit)
    h=np.flatnonzero(np.isin(ids,held))
    if np.intersect1d(fit,held).size:
        raise ValueError('Training and held foods overlap.')
    hi,s=ids[h],slots[h]
    semantic=ruler.gallery(rgb,fit,hi,s)
    gaps=ruler.numeric(visible,fit,hi,s)
    shapes=ruler.numeric(outline,fit,hi,s)
    ranges=ruler.numeric(depth,fit,hi,s)
    full=tuple(semantic[i]+.4*gaps[i]+.3*shapes[i]+.4*ranges[i] for i in (0,1))
    notch=tuple(semantic[i]+gaps[i] for i in (0,1))
    ratio=np.log(labels['retained'][f,:2].clip(.02,1.))
    wrong=ruler.physical.visible.shuffled_group_rows(data,fit)
    ratio=np.column_stack((ratio,ratio[wrong,1],ratio[wrong,0]))
    # The uncarved hull and the carved hull each get a separate amount-per-native-volume
    # conversion on precisely the same training foods and semantic kernel.
    hull=labels['hull'][f]
    logamount=np.log(data.targets[fit].astype(float))
    convert=ruler.solve(semantic,logamount-np.log(hull[:,None]))
    predicted=ruler.solve(full,ratio).clip(np.log(.02),0.)
    visual=ruler.solve(semantic,ratio).clip(np.log(.02),0.)
    notch_only=ruler.solve(notch,ratio).clip(np.log(.02),0.)
    # Calibrate conversion jointly to preserve exact complementarity on the log scale.
    material_shift=ruler.solve(semantic,ratio)
    changes={'all cues':predicted[:,1]-material_shift[:,1],
             'strict carve':predicted[:,0]-material_shift[:,0],
             'visible-notch':notch_only[:,1]-material_shift[:,1],
             'wrong food':predicted[:,2]-material_shift[:,2],
             'wrong strict':predicted[:,3]-material_shift[:,3],
             'wrong notch':notch_only[:,2]-material_shift[:,2]}
    return h,changes,{'all':predicted[:,1],'rgb':visual[:,1],'notch':notch_only[:,1],
            'shuffled':predicted[:,2],'constant':np.repeat(np.median(ratio[:,1]),len(h)),
            'convert':convert,'carve_convert':convert-material_shift[:,1:2]}


def prediction(ref,shift,step):
    return ref*np.exp(step*shift.clip(-.45,.45))


def features(data,train_geom,add_dev):
    idx,slots,receipt=ruler.physical.parent.matches.signed_rows(data)
    visual,outline,digest=ruler.physical.visible.visual.rgb_inputs(data)
    depth,stamp=ruler.physical.visible.visual.checked_moge(ruler.physical.visible.DENSE,data,ruler.physical.visible.WEIGHT_SHA256)
    gaps=np.zeros((len(data.objects),VIEWS,3))
    gaps[data.train]=train_geom['visible']
    if add_dev:
        rgb=data.rgb_cache()
        for i in data.val:
            gaps[i]=[carve.mask_details(rgb[k].max(2)>2)[2] for k in data.view_indices[i]]
    return (visual[0],outline,depth,gaps,idx,slots),{'digest':digest,'depth':stamp['features_sha256'],'slots':receipt}


def grouped_train(data,assets,geometry,reference):
    base=reference.reshape(-1,2)
    ids=assets[4]
    actual=data.targets[ids[:len(base)]]
    grid={c:[] for c in product(ARMS[:3],STEPS,(0,1))}
    teacher=[]
    for seed in (7,53):
        oof={k:np.full(len(base),np.nan) for k in ARMS}
        fits={k:np.full(len(base),np.nan) for k in ('constant','rgb','notch','all','shuffled')}
        folds=[]
        for f,g in data.folds(seed):
            h,predicted,detail=readouts(data,assets,geometry,f,g)
            folds.append(h)
            for k in ARMS:
                oof[k][h]=predicted[k]
            for k in fits:
                fits[k][h]=detail[k]
        target=np.repeat(geometry['retained'][:,1],3)
        teacher.append({k:float(100*abs(np.exp(v)-target).mean()) for k,v in fits.items()})
        for (m,step,t),sets in grid.items():
            pred=prediction(base[:,t],oof[m],step)
            diff=abs(pred-actual[:,t])-abs(base[:,t]-actual[:,t])
            high=actual[:,t]>=np.quantile(actual[:,t],.75)
            groups=diff.reshape(-1,3).mean(1)
            sets.append({'mean':float(diff.mean()),'max_quantity_group':float(diff[high].mean()),
                         'after_drop_best':float(np.sort(groups)[1:].mean()),'folds':[float(diff[h].mean()) for h in folds]})
    rows=[]
    for (m,step,t),sets in grid.items():
        qualified=all(s['mean']<0 and s['max_quantity_group']<=0 and s['after_drop_best']<0 and sum(v<0 for v in s['folds'])>=4 for s in sets)
        rows.append({'method':m,'step':step,'endpoint':t,'runs':sets,'mean':float(np.mean([s['mean'] for s in sets])),'qualified':qualified})
    decisions={k:[min((r for r in rows if r['endpoint']==t and (r['qualified'] or k=='best-nonzero')),
                       key=lambda r:r['mean'],default=None) for t in (0,1)] for k in ('locked','best-nonzero')}
    return rows,decisions,teacher


def bootstrap(values):
    rng=np.random.default_rng(743)
    vals=np.asarray(values)
    sample=rng.integers(len(vals),size=(10000,len(vals)))
    return {'mean':float(vals.mean()),'ci95':np.quantile(vals[sample].mean(1),[.025,.975]).tolist()}


def run(phase):
    data=Development.load(PREPARED)
    train,digest=geometry(data,'train')
    assets,inputs=features(data,train,phase=='evaluate')
    ref,sources=ruler.physical.parent.training_reference(data)
    proof={'dataset':data.fingerprint,'teacher':digest,'carving_code':sha256(carve.__file__),'script_sha256':sha256(__file__),'inputs':inputs,'reference':sources}
    lock_file=OUTPUT/'training-lock.json'
    if phase=='train':
        rows,choice,teacher=grouped_train(data,assets,train,ref)
        atomic_json(lock_file,{**proof,'grid':rows,'decisions':choice,'held_food_gap_mae_pp':teacher,'developer_labels_used_to_select':0,
                              'historical_test_rows':0})
        print('Selected carving readouts',choice,'training geometry',teacher,flush=True)
        return
    lock=read_json(lock_file)
    if any(lock[k]!=v for k,v in proof.items()):
        raise ValueError('Training lock changed.')
    ledger=ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    receipt=read_json(ruler.physical.parent.caption.OUTPUT/'results.json')['results']['locked']
    if sha256(ledger)!=receipt['ledger_sha256']:
        raise ValueError('Locked amount reference changed.')
    base=open_ledger(ledger,data)
    h,delta,detail=readouts(data,assets,train,data.train,data.val)
    out={}
    for role,rules in (lock['decisions']|{'wrong-food-control':lock['decisions']['best-nonzero']}).items():
        pred=base.reshape(-1,2).copy()
        for t,r in enumerate(rules):
            if r:
                negative={'strict carve':'wrong strict','visible-notch':'wrong notch','all cues':'wrong food'}
                method=negative[r['method']] if role=='wrong-food-control' else r['method']
                pred[:,t]=prediction(pred[:,t],delta[method],r['step'])
        pred=pred.reshape(base.shape)
        path=OUTPUT/(role+'-predictions.csv')
        save_predictions(path,data,pred,data.val)
        np.testing.assert_array_equal(open_ledger(path,data),pred)
        out[role]={'metrics':metrics(data,pred,data.val),'paired':paired(data,base,pred),'sha256':sha256(path)}
    # Access held scan and the other photos only for assessing the geometry, after writing all single-photo outputs.
    held,stamp=geometry(data,'dev')
    np.testing.assert_allclose(assets[3][data.val],held['visible'],atol=1e-12)
    radii=held['retained'][:,1]
    truth=radii[:,None]
    photos={k:100*abs(np.exp(detail[k]).reshape(len(radii),VIEWS)-truth).mean(1) for k in ('constant','rgb','notch','all','shuffled')}
    real=np.repeat(np.log(held['hull']),VIEWS)[:,None]
    wet=np.repeat(np.log(radii),VIEWS)[:,None]
    oracle={'outer with learned conversion':np.exp(real+detail['convert']).reshape(base.shape),
            'carved with learned conversion':np.exp(real+wet+detail['carve_convert']).reshape(base.shape)}
    maepair=paired(data,*oracle.values())
    largegap=radii<=np.quantile(train['retained'][:,1],.25)
    estimates={}
    for name,v in oracle.items():
        per_food=abs(v-data.targets[data.val,None]).mean(1)
        estimates[name]={'metrics':metrics(data,v,data.val),'gap_group_mae':per_food[largegap].mean(0).tolist()}
    summary={'dataset':data.fingerprint,'lock_sha256':sha256(lock_file),'geometry_check_sha256':stamp,'reference':metrics(data,base,data.val),
             'single_photo':out,'held_gap_mae_pp':{k:bootstrap(v) for k,v in photos.items()},
             'single_photo_vs_constant_pp':bootstrap(photos['all']-photos['constant']),
             'held_reprojection_iou':held['reprojection'].mean((0,1)).tolist(),
             'held_reprojection_iou_gain':bootstrap((held['reprojection'][:,:,1]-held['reprojection'][:,:,0]).mean(1)),
             'original_training_reprojection_iou':train['reprojection'].mean((0,1)).tolist(),
             'held_true_scanned_surface_preserved_median':np.median(held['surface'],0).tolist(),
             'held_volume_retained_p10_p50_p90':np.quantile(radii,[.1,.5,.9]).tolist(),
             'geometry_diagnostics':estimates,'paired_scan_change':maepair,'training_defined_gap_group_n':int(largegap.sum()),
             'historical_test_rows':0}
    atomic_json(OUTPUT/'results.json',summary)
    print('Verified carving',summary['held_reprojection_iou'],summary['held_gap_mae_pp'],maepair,
          {k:v['metrics']['selection_score'] for k,v in out.items()},flush=True)


if __name__=='__main__':
    args=ArgumentParser(description=__doc__)
    args.add_argument('phase',choices=('train','evaluate'))
    run(args.parse_args().phase)
