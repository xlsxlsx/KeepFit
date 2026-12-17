"""Measure how much of the existing predictor's error changes with foreshortening."""

from itertools import product

import numpy as np

from . import metafood3d_v2_upright_area as physical
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,metrics,save_predictions


OUTPUT=physical.OUTPUT.parent/'portionnet-learned-foreshortening-v1'
SCOPES=('same-food','labeled-residual')
MODELS=('shared','by-direction','by-size')
STEPS=(.25,.5,1.)


def design(x,prediction,center,scale,mode):
    if mode=='shared':
        return x[...,None]
    if mode=='by-direction':
        return np.stack((x.clip(max=0),x.clip(min=0)),axis=-1)
    relative=np.tanh((prediction-center)/scale)
    return np.stack((x,x*relative),axis=-1)


def readout(x,fit_prediction,ys,query_shift,query_prediction,scope,mode):
    fit_log=np.log1p(fit_prediction)
    query_log=np.log1p(query_prediction)
    delta=[]
    slopes=[]
    for t in (0,1):
        p=fit_log[...,t]
        center,scale=np.median(p),max(.2,p.std())
        a=design(x,p,center,scale,mode)
        b=design(query_shift,query_log[...,t],center,scale,mode)
        y=p-np.log1p(ys[:,None,t])
        if scope=='same-food':
            a=a-a.mean(1,keepdims=True)
            y=y-y.mean(1,keepdims=True)
        a=a.reshape(-1,a.shape[-1])
        y=y.ravel()
        weights=np.ones_like(y)
        for _ in range(4):
            gram=(a.T*weights)@a+.012*len(y)*np.eye(a.shape[-1])
            coef=np.linalg.solve(gram,(a.T*weights)@y).clip(-1.5,1.5)
            weights=np.minimum(1.,.4/np.maximum(abs(y-a@coef),1.e-6))
        delta.append(-(b@coef).clip(-.4,.4))
        slopes.append(coef.tolist())
    return np.stack(delta,-1),slopes


def settings(data,bank,ref,fit,held,seed):
    poses,_,outline,_,_=bank
    ids,slots=poses['ids'],poses['slots']
    nf=len(ref)*3
    f=np.searchsorted(data.train,np.sort(fit))
    h=np.flatnonzero(np.isin(ids,held))
    hs=poses['dev'] if seed is None else poses[str(seed)][h]
    rows,_,est=physical.forecast(data,bank,fit,held,hs)
    np.testing.assert_array_equal(rows,h)
    fx=outline[data.train,:,0]
    centered=fx-fx.mean(1,keepdims=True)
    target_shift=np.take_along_axis(centered,slots[:nf].reshape(-1,3),axis=1)
    return f,h,target_shift[f],est


def evaluate_scope(data,bank,ref,receipts):
    ids=bank[0]['ids']
    truth=data.targets[ids[:len(ref)*3]]
    flat=ref.reshape(-1,2)
    runs={key:[] for key in product(SCOPES,MODELS,STEPS,(0,1))}
    for seed in physical.pose.SEEDS:
        delta={(s,m):np.full_like(flat,np.nan) for s,m in product(SCOPES,MODELS)}
        folds=[]
        for fit,held in data.folds(seed):
            f,h,x,est=settings(data,bank,ref,fit,held,seed)
            folds.append(h)
            for scope,mode in delta:
                correction,_=readout(x,ref[f],data.targets[data.train[f]],est['area-shape'],flat[h],scope,mode)
                delta[scope,mode][h]=correction
        for (scope,model,step,t),entries in runs.items():
            p=np.expm1(np.log1p(flat[:,t])+step*delta[scope,model][:,t])
            change=abs(p-truth[:,t])-abs(flat[:,t]-truth[:,t])
            entries.append({'mean':float(change.mean()),'folds':[float(change[h].mean()) for h in folds],
                'high':float(change[truth[:,t]>=np.quantile(truth[:,t],.75)].mean())})
    trials=[]
    for (scope,mode,step,t),entries in runs.items():
        passed=all(r['mean']<0 and r['high']<=0 and sum(v<0 for v in r['folds'])>=4 for r in entries)
        trials.append({'scope':scope,'mode':mode,'step':step,'endpoint':t,'seeds':entries,'qualified':passed,
                       'mean_change':float(np.mean([r['mean'] for r in entries]))})
    decisions={'locked':[],'training-best':[]}
    for t in (0,1):
        opts=sorted((r for r in trials if r['endpoint']==t),key=lambda x:x['mean_change'])
        decisions['locked'].append(next((r for r in opts if r['qualified']),None))
        decisions['training-best'].append(opts[0])
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'parent':receipts,'physical_lock':sha256(physical.OUTPUT/'training-lock.json'),
        'source_sha256':sha256(__file__),'trials':trials,'decisions':decisions,'development_labels_in_selection':0})
    path=physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(path)!=read_json(physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Parent changed.')
    ref_dev=open_ledger(path,data)
    base=ref_dev.reshape(-1,2)
    f,h,x,est=settings(data,bank,ref,data.train,data.val,None)
    out={}
    for role,rules in [('locked',decisions['locked']),('training-best',decisions['training-best']),
                       ('wrong-orientation',decisions['training-best'])]:
        pred=base.copy()
        fits=[]
        for t,r in enumerate(rules):
            if not r:
                fits.append(None)
                continue
            shift=est['wrong-view-area' if role=='wrong-orientation' else 'area-shape']
            z,s=readout(x,ref[f],data.targets[data.train[f]],shift,base,r['scope'],r['mode'])
            fits.append(s[t])
            pred[:,t]=np.expm1(np.log1p(base[:,t])+r['step']*z[:,t])
        pred=pred.reshape(ref_dev.shape)
        ledger=OUTPUT/(role+'-predictions.csv')
        save_predictions(ledger,data,pred,data.val)
        np.testing.assert_array_equal(pred,open_ledger(ledger,data))
        def score_region(indices):
            return 100*metrics(data,pred[:,indices],data.val)['selection_score']
        variation=np.mean(np.std(np.log1p(pred),axis=1),axis=0)
        out[role]={'metrics':metrics(data,pred,data.val),'ci':paired(data,ref_dev,pred),'ledger_sha256':sha256(ledger),
                   'fitted_slopes':fits,'mean_within_food_log_sd':variation.tolist(),
                   'angles_pct':{'preferred':score_region([13]),'either-side':score_region([7,13]),'above':score_region(range(6,15))}}
    atomic_json(OUTPUT/'results.json',{'reference':metrics(data,ref_dev,data.val),'outputs':out,'training_lock_sha256':sha256(lock),
            'reference_within_food_log_sd':np.log1p(ref_dev).std(1).mean(0).tolist(),'historical_test_evaluations':0})
    print('Estimated residual sensitivity',[(k,v['metrics']['selection_score']) for k,v in out.items()],flush=True)


if __name__=='__main__':
    data=Development.load(PREPARED)
    bank=physical.load(data)
    ref,receipts=physical.parent.training_reference(data)
    evaluate_scope(data,bank,ref,receipts)
