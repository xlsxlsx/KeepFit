"""Use inferred scan volume only to check whether the parent amount is plausible for similar foods."""

from itertools import product

import numpy as np

from . import metafood3d_v2_projected_scale as ruler
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,metrics,save_predictions


OUTPUT=ruler.OUTPUT.parent/'portionnet-shell-material-bounds-v1'
ARMS=('plain-amount','shell-material','shell-and-recipe','wrong-shell')
RANGES=((.1,.9),(.25,.75),(.5,.5))
STEPS=(.125,.25,.5)


def quantile(values,weights,level):
    index=np.argsort(values,axis=1)
    sorted_w=np.take_along_axis(weights,index,axis=1)
    places=(np.cumsum(sorted_w,axis=1)<level).sum(1).clip(max=index.shape[1]-1)
    return values[np.arange(len(values)),index[np.arange(len(index)),places]]


def candidates(data,assets,bg,ref_train,query_ref,fit,held,seed):
    ids,slots=assets[3:5]
    h=np.flatnonzero(np.isin(ids,held))
    probs=bg['dev'] if seed is None else bg[str(seed)][h]
    q,_,geometry=ruler.forecast(data,assets,fit,held,probs)
    np.testing.assert_array_equal(q,h)
    log_shell=3*geometry['native_diameter']+geometry['shape']
    features=assets[0]
    a=features[fit].mean(1)
    c=a.mean(0)
    normalize=ruler.physical.visible.visual.unit
    sim=(normalize(features[ids[h],slots[h]]-c)@normalize(a-c).T).astype(np.float64)
    f=np.searchsorted(data.train,fit)
    shell=assets[-1][1][f]
    wrong=ruler.physical.visible.shuffled_group_rows(data,fit)
    amount=np.log(data.targets[fit].astype(np.float64))
    p=np.log(query_ref)
    # Energy per mL comes from the query photo's existing prediction.
    ratio_query=p[:,1]-p[:,0]
    pf=np.log(ref_train[f]).mean(1)
    ratio_fit=pf[:,1]-pf[:,0]
    out={}
    for arm in ARMS:
        score=sim
        if arm=='shell-and-recipe':
            score=sim-.15*abs(ratio_query[:,None]-ratio_fit[None,:]).clip(max=2.)
        ix=np.argsort(-score,axis=1)[:,:16]
        s=np.take_along_axis(score,ix,axis=1)
        w=np.exp(12.*(s-s[:,:1]))
        w/=w.sum(1,keepdims=True)
        values=amount if arm=='plain-amount' else amount-shell[wrong if arm=='wrong-shell' else np.arange(len(fit)),None]
        offset=0. if arm=='plain-amount' else log_shell[:,None]
        for low,high in RANGES:
            lower=np.stack([quantile(values[ix,t],w,low) for t in (0,1)],axis=1)+offset
            upper=np.stack([quantile(values[ix,t],w,high) for t in (0,1)],axis=1)+offset
            out[arm,low]=np.clip(np.clip(p,lower,upper)-p,-.55,.55)
    return h,out


def run():
    data=Development.load(PREPARED)
    bg=ruler.physical.pose.load(data)
    rgb,shape,digest=ruler.physical.visible.visual.rgb_inputs(data)
    depth,stamp=ruler.physical.visible.visual.checked_moge(ruler.physical.visible.DENSE,data,ruler.physical.visible.WEIGHT_SHA256)
    ids,slots=bg['ids'],bg['slots']
    assets=rgb[0],shape,depth,ids,slots,ruler.scans(data,data.train)
    ref,proof=ruler.physical.parent.training_reference(data)
    base=ref.reshape(-1,2)
    truth=data.targets[ids[:len(base)]]
    trials={key:[] for key in product(ARMS[:3],[a for a,_ in RANGES],STEPS,(0,1))}
    for seed in ruler.physical.pose.SEEDS:
        oof={}
        folds=[]
        for f,h in data.folds(seed):
            ix=np.flatnonzero(np.isin(ids[:len(base)],h))
            rows,delta=candidates(data,assets,bg,ref,base[ix],f,h,seed)
            np.testing.assert_array_equal(ix,rows)
            folds.append(ix)
            for name,v in delta.items():
                oof.setdefault(name,np.full_like(base,np.nan))[ix]=v
        for (arm,q,step,t),runs in trials.items():
            estimate=base[:,t]*np.exp(step*oof[arm,q][:,t])
            change=abs(estimate-truth[:,t])-abs(base[:,t]-truth[:,t])
            group=change.reshape(-1,3).mean(1)
            runs.append({'mean':float(change.mean()),'folds':[float(change[ix].mean()) for ix in folds],
                'drop_best':float(np.sort(group)[1:].mean()),'high':float(change[truth[:,t]>=np.quantile(truth[:,t],.75)].mean())})
    rows=[]
    for (arm,q,step,t),runs in trials.items():
        eligible=all(r['mean']<0 and r['drop_best']<0 and r['high']<=0 and sum(v<0 for v in r['folds'])>=4 for r in runs)
        rows.append({'arm':arm,'quantile':q,'strength':step,'endpoint':t,'eligible':eligible,'runs':runs,
                     'mean':float(np.mean([r['mean'] for r in runs]))})
    choices={}
    for name,arms,qualified in [('locked',ARMS[1:3],True),('best-nonzero',ARMS[1:3],False),('matched-plain',ARMS[:1],True)]:
        choices[name]=[min((r for r in rows if r['endpoint']==t and r['arm'] in arms and (r['eligible'] or not qualified)),
                            key=lambda r:r['mean'],default=None) for t in (0,1)]
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'ruler_lock_sha256':sha256(ruler.OUTPUT/'training-lock.json'),
                      'rgb':digest,'depth':stamp['features_sha256'],'trials':rows,'choices':choices,'parent':proof,'dev_labels_in_choice':0})
    ledger=ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(ledger)!=read_json(ruler.physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Reference prediction signature changed.')
    anchor=open_ledger(ledger,data)
    before=anchor.reshape(-1,2)
    h,corr=candidates(data,assets,bg,ref,before,data.train,data.val,None)
    records={}
    for name,rules in (choices|{'wrong-shell-control':choices['best-nonzero']}).items():
        pred=before.copy()
        for t,r in enumerate(rules):
            if r:
                arm='wrong-shell' if name=='wrong-shell-control' else r['arm']
                pred[:,t]*=np.exp(r['strength']*corr[arm,r['quantile']][:,t])
        pred=pred.reshape(anchor.shape)
        path=OUTPUT/(name+'-predictions.csv')
        save_predictions(path,data,pred,data.val)
        np.testing.assert_array_equal(pred,open_ledger(path,data))
        records[name]={'metrics':metrics(data,pred,data.val),'paired':paired(data,anchor,pred),'sha256':sha256(path),
            'changed_rows':np.sum(abs(pred-anchor)>1.e-7,axis=(0,1)).tolist()}
    atomic_json(OUTPUT/'results.json',{'reference':metrics(data,anchor,data.val),'training_lock_sha256':sha256(lock),
                'outputs':records,'historical_test_evaluations':0})
    print('Material bounds',[(k,v['metrics']['selection_score']) for k,v in records.items()],flush=True)


if __name__=='__main__':
    run()
