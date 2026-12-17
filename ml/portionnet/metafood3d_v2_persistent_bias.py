"""Predict only the part of a training food's error shared by all of its held views."""

from itertools import product

import numpy as np

from . import metafood3d_v2_landmark_readout as parents
from . import metafood3d_v2_upright_area as upright
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,metrics,save_predictions


OUTPUT=parents.OUTPUT.parent/'portionnet-persistent-portion-bias-v1'
MODES=('mean','persistent','agreement')
STRENGTHS=(.125,.25,.5,1.)


def smooth(x,y,labels,semantic):
    anchors=x.mean(1)
    if semantic:
        left,right=upright.object_kernel(anchors,y)
    else:
        center=x.mean((0,1))
        scale=x.std((0,1)).clip(.03)
        a=((anchors-center)/scale).clip(-4.,4.)
        def kernel(rows):
            dot=rows@a.T/a.shape[1]
            dist=(np.square(rows).mean(1,keepdims=True)+np.square(a).mean(1)-2*dot).clip(0.)
            return .25*dot+np.exp(-.65*dist)
        left=kernel(a)
        right=kernel(((y-center)/scale).clip(-4.,4.))
    matrix=left.astype(np.float64)
    matrix.flat[::len(matrix)+1]+=2.5
    intercept=labels.mean(0)
    return intercept+right@np.linalg.solve(matrix,labels-intercept)


def estimate(data,ids,features,ref,fit,held):
    f=np.searchsorted(data.train,np.sort(fit))
    h=np.flatnonzero(np.isin(ids,held))
    frows=np.flatnonzero(np.isin(ids,fit))
    train=np.log1p(ref[f])
    error=np.log1p(data.targets[data.train[f],None])-train
    margin=error.min(1).clip(min=0)+error.max(1).clip(max=0)
    avg=error.mean(1)
    shuffled=upright.visible.shuffled_group_rows(data,data.train[f])
    labels=np.concatenate((avg,margin,margin[shuffled]),axis=1)
    heads=[]
    for i,feat in enumerate(features):
        heads.append(smooth(feat[frows].reshape(len(f),3,-1),feat[h],labels,semantic=i==0))
    a,b=heads
    accepted=(np.sign(a)==np.sign(b))*np.sign(a)*np.minimum(abs(a),abs(b))
    values=.5*(a+b)
    return h,{'mean':values[:,:2],'persistent':values[:,2:4],'agreement':accepted[:,2:4],
              'wrong-food':values[:,4:],'wrong-agreement':accepted[:,4:]}


def correct(current,change,step):
    return np.expm1((np.log1p(current)+step*change.clip(-.5,.5)).clip(0.))


def diagnosis(data,ref):
    actual=data.targets[data.val,None]
    scale=data.targets[data.train].astype(np.float64).mean(0)
    differences=ref-actual
    scores=(abs(differences)/scale).mean(-1)*100
    same_side=differences.min(1)*differences.max(1)>0
    return {'mean_all_views_per_food_diagnostic_pct':float((abs(ref.mean(1,keepdims=True)-actual)/scale).mean()*100),
            'best_existing_single_view_chosen_with_truth_pct':float(scores.min(1).mean()),
            'foods_all_views_over_20':int((scores.min(1)>=20).sum()),'foods_all_views_under_20':int((scores.max(1)<20).sum()),
            'foods_same_side_volume_energy':same_side.sum(0).tolist(),
            'all_views_over_20':[{ 'object_id':data.objects[data.val[i]]['object_id'],'best_view_error_pct':float(scores[i].min())}
                                 for i in np.flatnonzero(scores.min(1)>=20)]}


def run():
    data=Development.load(PREPARED)
    ref,proof=parents.training_reference(data)
    ids,slots,rows=parents.matches.signed_rows(data)
    z,shape,appearance_hash=upright.visible.visual.rgb_inputs(data)
    depth,depth_stamp=upright.visible.visual.checked_moge(upright.visible.DENSE,data,upright.visible.WEIGHT_SHA256)
    # Pixel features alone on both sides. Reference predictions are added after the training choice is locked.
    features=(z[0][ids,slots],np.concatenate((shape[ids,slots],depth[ids,slots]),axis=1))
    norm=data.targets[data.train].astype(np.float64).mean(0)
    all_trials={key:[] for key in product(MODES,STRENGTHS,(0,1))}
    base=ref.reshape(-1,2)
    true=data.targets[ids[:len(base)]]
    for seed in (7,53):
        preds={name:np.full_like(base,np.nan) for name in MODES}
        splits=[]
        for fit,held in data.folds(seed):
            h,out=estimate(data,ids,features,ref,fit,held)
            splits.append(h)
            for name in MODES:
                preds[name][h]=out[name]
        for (name,step,t),runs in all_trials.items():
            pred=correct(base[:,t],preds[name][:,t],step)
            err=abs(pred-true[:,t])-abs(base[:,t]-true[:,t])
            per_food=err.reshape(-1,3).mean(1)
            runs.append({'mean':float(err.mean()),'folds':[float(err[h].mean()) for h in splits],
                         'without_best':float(np.sort(per_food)[1:].mean()),'high':float(err[true[:,t]>=np.quantile(true[:,t],.75)].mean())})
    trials=[]
    for (name,step,t),rs in all_trials.items():
        passed=all(r['mean']<0 and r['without_best']<0 and r['high']<=0 and sum(x<0 for x in r['folds'])>=4 for r in rs)
        trials.append({'method':name,'step':step,'endpoint':t,'runs':rs,'qualified':passed,'change':float(np.mean([r['mean'] for r in rs]))})
    choices={}
    for label,names,guard in [('locked-persistent',MODES[1:],True),('training-best-persistent',MODES[1:],False),('average-control',MODES[:1],True)]:
        choices[label]=[min((r for r in trials if r['endpoint']==t and r['method'] in names and (r['qualified'] or not guard)),
                            key=lambda r:r['change'],default=None) for t in (0,1)]
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'base':proof,'slots_signature':rows,
                      'features':[appearance_hash,depth_stamp['features_sha256']],'choices':choices,'trials':trials,'dev_labels_used_to_choose':0})
    path=parents.caption.OUTPUT/'locked-predictions.csv'
    if sha256(path)!=read_json(parents.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Baseline comparison changed.')
    held_ref=open_ledger(path,data)
    h,out=estimate(data,ids,features,ref,data.train,data.val)
    records={}
    for label,rules in (choices|{'wrong-food-control':choices['training-best-persistent']}).items():
        pred=held_ref.reshape(-1,2).copy()
        for t,r in enumerate(rules):
            if r:
                mode=r['method']
                if label=='wrong-food-control':
                    mode='wrong-agreement' if mode=='agreement' else 'wrong-food'
                pred[:,t]=correct(pred[:,t],out[mode][:,t],r['step'])
        pred=pred.reshape(held_ref.shape)
        ledger=OUTPUT/(label+'-predictions.csv')
        save_predictions(ledger,data,pred,data.val)
        np.testing.assert_array_equal(pred,open_ledger(ledger,data))
        loss=((abs(pred-data.targets[data.val,None])-abs(held_ref-data.targets[data.val,None]))/norm).mean((1,2))*100
        records[label]={'metrics':metrics(data,pred,data.val),'paired':paired(data,held_ref,pred),'ledger_sha256':sha256(ledger),
                        'improved_foods':int((loss<-1.e-9).sum()),'after_drop_best_pp':float(np.sort(loss)[1:].mean())}
    result={'training_lock_sha256':sha256(lock),'outputs':records,'reference':metrics(data,held_ref,data.val),
            'reference_angle_diagnosis':diagnosis(data,held_ref),'historical_test_evaluations':0}
    atomic_json(OUTPUT/'results.json',result)
    print('Persistent food errors',[(k,v['metrics']['selection_score']) for k,v in records.items()],flush=True)


if __name__=='__main__':
    run()
