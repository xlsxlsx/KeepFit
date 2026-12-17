"""Estimate amount from several plausible names when a whole food's appearance is ambiguous."""

import csv
from pathlib import Path

import numpy as np

from . import ecustfd_two_food_sum as parts
from . import ecustfd_whole_object_masks as intact
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv

CAPTURE=parts.OUTPUT.parent/'ecustfd-two-food-recapture-v1'
OUTPUT=parts.OUTPUT.parent/'ecustfd-ambiguous-item-amount-v1'
RULES=[('one',0.)]+[(method,t) for method in ('mean','median') for t in (.25,.5,1.,2.)]


def csv_rows(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def candidates(x, masks, model, rule, local_rule):
    heat=parts.score_map(x,model)
    opts=intact.candidates(masks,heat,model[0])
    accepted=intact.choose(opts,rule)
    amounts=np.stack([model[-1][c] for c in model[0][2:]])
    if not accepted:
        name=parts.regions(heat,model[0],local_rule)[0][1]
        return np.repeat(model[-1][name][None],len(RULES),axis=0)
    pred=np.zeros((len(RULES),2))
    for name,mask in accepted:
        logits=heat[mask,2:].mean(0)
        assert model[0][2+logits.argmax()]==name
        # Standardize per crop to use the same temperature with different training galleries.
        centered=(logits-logits.max())/max(.01,logits.std())
        for k,(method,t) in enumerate(RULES):
            if method=='one':
                pred[k]+=model[-1][name]
                continue
            weights=np.exp(centered/t)
            weights/=weights.sum()
            if method=='mean':
                pred[k]+=weights @ amounts
            else:
                for endpoint in range(2):
                    ix=np.argsort(amounts[:,endpoint])
                    pred[k,endpoint]+=amounts[ix[np.searchsorted(np.cumsum(weights[ix]),.5)],endpoint]
    return pred


def select(fit,train,x,moments,masks):
    ids=sorted({train[i]['id'] for i in fit})
    blocks=np.array_split(np.random.default_rng(577).permutation(ids),5)
    errors,large=[],[]
    for block in blocks:
        h=set(block)
        f=[i for i in fit if train[i]['id'] not in h]
        model=parts.fit_detector(moments,train,f)
        foodrule,_=intact.train_rule(train,f,x,moments,masks)
        localrule,_=parts.select_rule(x,moments,train,f)
        size={train[i]['id']:[train[i]['volume_ml'],train[i]['mass_g']] for i in f}
        cut=np.quantile(list(size.values()),.75,axis=0)
        per_dish=[]
        large_dish=[]
        for obj in block:
            q=[i for i in fit if train[i]['id']==obj]
            y=np.array([train[q[0]]['volume_ml'],train[q[0]]['mass_g']])
            e=[abs(candidates(x[i],masks[i],model,foodrule,localrule)-y) for i in q]
            per_dish.append(np.mean(e,axis=0))
            large_dish.append(y>=cut)
        e=np.stack(per_dish)
        big=np.stack(large_dish)
        errors.append(e.mean(0))
        large.append(np.column_stack([e[big[:,t],:,t].mean(0) if big[:,t].any()
                     else np.zeros(len(RULES)) for t in range(2)]))
    d=np.stack(errors)-np.stack(errors)[:,:1]
    dlarge=np.stack(large)-np.stack(large)[:,:1]
    choice=[]
    for t in (0,1):
        ok=(d[:,:,t].mean(0)<0)&((d[:,:,t]<0).sum(0)>=4)&(dlarge[:,:,t].mean(0)<=0)
        ix=np.flatnonzero(ok)
        choice.append(int(ix[d[:,ix,t].mean(0).argmin()]) if len(ix) else 0)
    return choice,{'mae_delta':d.mean(0).tolist(),'large_delta':dlarge.mean(0).tolist(),
                   'winning_folds':(d<0).sum(0).tolist()}


def load_bank():
    train,first,_,_=intact.source.load(fold_pool=True)
    allrows=train+first
    def files(root,rows):
        with np.load(root/'features'/'patches.npz') as z:
            np.testing.assert_array_equal(z['paths'],[r['path'] for r in rows])
            return parts.unit(z['patches'].astype('f4')),z['boxes']
    x,boxes=files(parts.OUTPUT,allrows)
    proposals=read_json(intact.OUTPUT/'rgb-proposals.json')
    np.testing.assert_array_equal(proposals['plan']['names'],[r['path'] for r in allrows])
    masks=[intact.unpack(d) for d in proposals['masks']]
    m=read_json(CAPTURE/'rgb-proposals.json')
    names=m['plan']['names']
    last,unused=files(CAPTURE,[{'path':k} for k in names])
    return train,x,parts.training_stats(x[:len(train)],boxes[:len(train)]),masks,{
            r['path']:(x[len(train)+i],masks[len(train)+i]) for i,r in enumerate(first)} | {
            k:(last[i],intact.unpack(m['masks'][i])) for i,k in enumerate(names)}


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    train,x,moments,masks,queries=load_bank()
    prior=read_json(intact.OUTPUT/'results.json')
    prior_parts=read_json(parts.OUTPUT/'results.json')
    rec=read_json(CAPTURE/'results.json')
    results={}
    for name,s in prior['setups'].items():
        locks=[]
        datasets={'first':(intact.OUTPUT,s),'other':(CAPTURE,rec['setups'][name])}
        query={}
        for batch,(folder,evidence) in datasets.items():
            path=folder/(name+'-predictions.csv')
            assert sha256(path)==evidence['ledger']
            query[batch]=csv_rows(path)
        decisions=[]
        for i,lock in enumerate(s['locks']):
            fitlock=prior_parts['setups'][name]['protocols'][i]
            fit=intact.eligible(train,set(fitlock['fit_ids']))
            model=parts.fit_detector(moments,train,fit)
            choice,notes=select(fit,train,x,moments,masks)
            locks.append({'scenes':lock['scenes'],'chosen':choice,'training':notes})
            decisions.append((set(lock['scenes']),model,lock['rule'],fitlock['rule'],choice))
        lockfile=OUTPUT/(name+'-training.json')
        atomic_json(lockfile,{'source':sha256(__file__),'candidate_names':RULES,'folds':locks,
                   'held_answers_used_for_choice':0})
        results[name]={'selection':sha256(lockfile),'cohorts':{}}
        for batch,ledger in query.items():
            out=[]
            for r in ledger:
                _,model,rule,local,choice=next(spec for spec in decisions if r['id'] in spec[0])
                z,proposals=queries[r['photo']]
                pred=candidates(z,proposals,model,rule,local)
                np.testing.assert_allclose(pred[0],[float(r['intact-sum_ml']),float(r['intact-sum_g'])],rtol=0,atol=1.e-8)
                out.append({'id':r['id'],'photo':r['photo'],'view':r['view'],'true_ml':float(r['actual_ml']),
                    'true_g':float(r['actual_g']),'old_ml':pred[0,0],'old_g':pred[0,1],
                    'selected_ml':pred[choice[0],0],'selected_g':pred[choice[1],1]})
            path=OUTPUT/(name+'-'+batch+'.csv')
            save_csv(path,out)
            ids=np.array([r['id'] for r in out])
            views=np.array([r['view'] for r in out])
            y=np.array([[r['true_ml'],r['true_g']] for r in out])
            samples={}
            collected={}
            for method in ('old','selected'):
                p=np.array([[r[method+'_ml'],r[method+'_g']] for r in out])
                e=abs(p-y)
                def by_dish(error,indices):
                    return np.stack([error[(ids==k)&indices].mean(0) for k in sorted(set(ids[indices]))])
                samples[method]=by_dish(100*e/y,np.ones(len(y),bool))
                collected[method]={'mape':samples[method].mean(0).tolist(),'mae':by_dish(e,np.ones(len(y),bool)).mean(0).tolist(),
                         'mape_side':by_dish(100*e/y,views=='side').mean(0).tolist(),
                         'within_20':(e<=.2*y).sum(0).tolist()}
            delta=samples['selected']-samples['old']
            draws=np.random.default_rng(612).integers(len(delta),size=(18000,len(delta)))
            collected['paired_95_pct_points']=np.quantile(delta[draws].mean(1),[.025,.975],axis=0).T.tolist()
            results[name]['cohorts'][batch]={'ledger':sha256(path),'outcomes':collected}
            print(name,batch,collected,flush=True)
        atomic_json(OUTPUT/'results.json',{'source':sha256(__file__),'results':results})


if __name__=='__main__':
    run()
