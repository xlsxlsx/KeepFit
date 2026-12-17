"""Apply the learned absence correction only where the current RGB supplies corroborating evidence."""

from itertools import product

import numpy as np

from . import metafood3d_v2_registered_empty_readout as gaps
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import paired,open_ledger
from .metafood3d_v2_under30 import Development,PREPARED,metrics,save_predictions


OUTPUT=gaps.OUTPUT/'visible-guard'
GUARDS=('visible','geometry agrees','visible and geometry agree')
STEPS=(.125,.25,.5)


def corrections(data,bank,geometric,train,reference,fit,held,seed,base):
    assets,geom,idx,slots=bank
    h,pred,_=gaps.readouts(data,assets,train,fit,held)
    pose=geometric[str(seed)][h] if seed is not None else geometric['dev']
    rows,physical,_=gaps.ruler.forecast(data,geom,fit,held,pose)
    np.testing.assert_array_equal(rows,h)
    raw=pred['strict carve']
    agree=(physical['full'][:,0]-base)*raw>0
    threshold=np.quantile(assets[3][fit,:,0],.75)
    visible=assets[3][idx[h],slots[h],0]>=threshold
    return h, [{'visible':visible,'geometry agrees':agree,'visible and geometry agree':visible&agree}[g]*raw for g in GUARDS]


def run():
    data=Development.load(PREPARED)
    train,stamp=gaps.geometry(data,'train')
    assets,inputs=gaps.features(data,train,False)
    rgb,outline,depth,visible,idx,slots=assets
    geometric=gaps.ruler.physical.pose.load(data)
    scans=gaps.ruler.scans(data,data.train)
    bank=assets,(rgb,outline,depth,idx,slots,scans),idx,slots
    reference,proof=gaps.ruler.physical.parent.training_reference(data)
    base=reference[:,:,0].ravel()
    y=data.targets[idx[:len(base)],0]
    trials={key:[] for key in product(range(len(GUARDS)),STEPS)}
    for seed in (7,53):
        estimates=np.zeros((len(GUARDS),len(base)))
        folds=[]
        for f,hh in data.folds(seed):
            ix=np.flatnonzero(np.isin(idx[:len(base)],hh))
            h,out=corrections(data,bank,geometric,train,reference,f,hh,seed,base[ix])
            np.testing.assert_array_equal(ix,h)
            estimates[:,ix]=out
            folds.append(ix)
        for (j,step),runs in trials.items():
            adjust=gaps.prediction(base,estimates[j],step)
            error=abs(adjust-y)-abs(base-y)
            by_food=error.reshape(-1,3).mean(1)
            runs.append({'mean':float(error.mean()),'high':float(error[y>=np.quantile(y,.75)].mean()),
                         'without_best':float(np.sort(by_food)[1:].mean()),'folds':[float(error[ix].mean()) for ix in folds]})
    pool=[]
    for (j,step),runs in trials.items():
        eligible=all(r['mean']<0 and r['without_best']<0 and r['high']<=0 and sum(x<0 for x in r['folds'])>=4 for r in runs)
        pool.append({'guard':GUARDS[j],'step':step,'eligible':eligible,'runs':runs,'mean':float(np.mean([r['mean'] for r in runs]))})
    chosen={'locked':min((p for p in pool if p['eligible']),key=lambda r:r['mean'],default=None),
            'best-nonzero':min(pool,key=lambda r:r['mean'])}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source_sha256':sha256(__file__),'source_training':sha256(gaps.OUTPUT/'training-lock.json'),
                'native_ruler':sha256(gaps.ruler.OUTPUT/'training-lock.json'),'choices':chosen,'trials':pool,'teacher':stamp,
                'inputs':inputs,'reference':proof,'dev_labels_for_selection':0,'historical_test_rows':0})
    source=gaps.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(source)!=read_json(source.parent/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Reference ledger changed.')
    ref=open_ledger(source,data)
    raw=data.rgb_cache()
    for i in data.val:
        visible[i]=[gaps.carve.mask_details(raw[k].max(2)>2)[2] for k in data.view_indices[i]]
    h,shifts=corrections(data,bank,geometric,train,reference,data.train,data.val,None,ref[:,:,0].ravel())
    results={}
    for k,rule in chosen.items():
        pred=ref.copy()
        if rule:
            v=gaps.prediction(ref[:,:,0].ravel(),shifts[GUARDS.index(rule['guard'])],rule['step'])
            pred[:,:,0]=v.reshape(ref.shape[:2])
        path=OUTPUT/(k+'-predictions.csv')
        save_predictions(path,data,pred,data.val)
        np.testing.assert_array_equal(open_ledger(path,data),pred)
        results[k]={'metrics':metrics(data,pred,data.val),'paired':paired(data,ref,pred),'sha256':sha256(path),
                    'photos_edited':int((abs(pred[:,:,0]-ref[:,:,0])>1e-9).sum())}
    atomic_json(OUTPUT/'results.json',{'training_lock_sha256':sha256(lock),'outputs':results,'historical_test_rows':0})
    print('Gated empty space', {k:None if v is None else [v['guard'],v['step'],v['mean']] for k,v in chosen.items()},
          {k:v['metrics']['selection_score'] for k,v in results.items()},flush=True)


if __name__=='__main__':
    run()
