"""Protect high predicted portions when the similar-food filling estimate suggests shrinking them."""

from itertools import product

import numpy as np

from . import metafood3d_v2_shell_material_bounds as bounds
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,metrics,save_predictions


OUTPUT=bounds.OUTPUT.parent/'portionnet-shell-material-guard-v1'
GUARDS=('high-up-only','high-frozen','upper-only','lower-only','ordinary-same-direction')


def guarded(base,delta,other,threshold,mode):
    if mode=='high-up-only':
        keep=(base<threshold)|(delta>0)
    elif mode=='high-frozen':
        keep=base<threshold
    elif mode=='upper-only':
        keep=delta>0
    elif mode=='lower-only':
        keep=delta<0
    else:
        keep=(base<threshold)&(delta*other>0)
    return np.where(keep,delta,0.)


def run():
    data=Development.load(PREPARED)
    ruler=bounds.ruler
    bg=ruler.physical.pose.load(data)
    rgb,shape,digest=ruler.physical.visible.visual.rgb_inputs(data)
    depth,stamp=ruler.physical.visible.visual.checked_moge(ruler.physical.visible.DENSE,data,ruler.physical.visible.WEIGHT_SHA256)
    ids,slots=bg['ids'],bg['slots']
    assets=rgb[0],shape,depth,ids,slots,ruler.scans(data,data.train)
    ref,proof=ruler.physical.parent.training_reference(data)
    base=ref.reshape(-1,2)
    truth=data.targets[ids[:len(base)]]
    parent_file=bounds.OUTPUT/'training-lock.json'
    rules=read_json(parent_file)['choices']['best-nonzero']
    trials={key:[] for key in product(GUARDS,(.125,.25,.5),(0,1))}
    for seed in ruler.physical.pose.SEEDS:
        deltas={}
        folds=[]
        for f,h in data.folds(seed):
            ix=np.flatnonzero(np.isin(ids[:len(base)],h))
            rows,corrections=bounds.candidates(data,assets,bg,ref,base[ix],f,h,seed)
            np.testing.assert_array_equal(rows,ix)
            cuts=np.quantile(ref[np.searchsorted(data.train,f)],.75,axis=(0,1))
            folds.append(ix)
            for key in GUARDS:
                for t,r in enumerate(rules):
                    d=corrections[r['arm'],r['quantile']][:,t]
                    other=corrections['plain-amount',r['quantile']][:,t]
                    deltas.setdefault((key,t),np.full(len(base),np.nan))[ix]=guarded(base[ix,t],d,other,cuts[t],key)
        for (guard,strength,t),runs in trials.items():
            pred=base[:,t]*np.exp(strength*deltas[guard,t])
            delta=abs(pred-truth[:,t])-abs(base[:,t]-truth[:,t])
            g=delta.reshape(-1,3).mean(1)
            runs.append({'mean':float(delta.mean()),'folds':[float(delta[ix].mean()) for ix in folds],
                         'without_best':float(np.sort(g)[1:].mean()),'large':float(delta[truth[:,t]>=np.quantile(truth[:,t],.75)].mean())})
    results=[]
    for (guard,step,t),runs in trials.items():
        qualified=all(r['mean']<0 and r['without_best']<0 and r['large']<=0 and sum(v<0 for v in r['folds'])>=4 for r in runs)
        results.append({'guard':guard,'strength':step,'endpoint':t,'runs':runs,'qualified':qualified,'mean':float(np.mean([r['mean'] for r in runs]))})
    choice={}
    for name in ('locked','best-nonzero'):
        choice[name]=[min((r for r in results if r['endpoint']==t and (r['qualified'] or name=='best-nonzero')),
                          key=lambda r:r['mean'],default=None) for t in (0,1)]
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'parent_lock':sha256(parent_file),
        'rgb':digest,'depth':stamp['features_sha256'],'base':proof,'decisions':choice,'trials':results,'dev_labels_in_selection':0})
    ledger=ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(ledger)!=read_json(ruler.physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Reference ledger changed.')
    held_ref=open_ledger(ledger,data)
    query=held_ref.reshape(-1,2)
    h,corrections=bounds.candidates(data,assets,bg,ref,query,data.train,data.val,None)
    cuts=np.quantile(ref,.75,axis=(0,1))
    outputs={}
    for name,ruleset in choice.items():
        pred=query.copy()
        for t,r in enumerate(ruleset):
            if r:
                parent=rules[t]
                shift=corrections[parent['arm'],parent['quantile']][:,t]
                blank=corrections['plain-amount',parent['quantile']][:,t]
                pred[:,t]*=np.exp(r['strength']*guarded(query[:,t],shift,blank,cuts[t],r['guard']))
        pred=pred.reshape(held_ref.shape)
        path=OUTPUT/(name+'-predictions.csv')
        save_predictions(path,data,pred,data.val)
        np.testing.assert_array_equal(pred,open_ledger(path,data))
        obj=abs(pred-data.targets[data.val,None]).mean(1)-abs(held_ref-data.targets[data.val,None]).mean(1)
        scores=(obj/data.targets[data.train].astype(np.float64).mean(0)).mean(1)*100
        outputs[name]={'metrics':metrics(data,pred,data.val),'paired':paired(data,held_ref,pred),'sha256':sha256(path),
            'foods_improved':int((scores< -1e-8).sum()),'foods_worse':int((scores>1e-8).sum()),'without_best_pp':float(np.sort(scores)[1:].mean()),
            'upper_quarter_volume_energy_delta':[float(obj[data.targets[data.val,t]>=np.quantile(data.targets[data.train,t],.75),t].mean()) for t in (0,1)]}
    atomic_json(OUTPUT/'results.json',{'reference':metrics(data,held_ref,data.val),'outputs':outputs,'training_lock_sha256':sha256(lock),
                                      'historical_test_evaluations':0})
    print('Protected material estimates',[(k,v['metrics']['selection_score']) for k,v in outputs.items()],flush=True)


if __name__=='__main__':
    run()
