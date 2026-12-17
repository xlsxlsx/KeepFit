"""Estimate a recognized item's size from comparable single foods using RGB crops and projected size."""

import csv
from collections import Counter, defaultdict

import numpy as np

from . import ecustfd_intact_crop_recognition as crop
from .ecustfd_crop_score import summarize
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv

OUTPUT=crop.OUTPUT.parent/'ecustfd-intact-item-size-v1'
METRICS=('appearance','area','appearance-area')
STEPS=(.25,.50,1.)
ARMS=['baseline',*METRICS,'selected']


def gallery(rows,fit):
    by_class=defaultdict(lambda:defaultdict(list))
    for i in fit:
        by_class[rows[i]['label']][rows[i]['id']].append(i)
    store={}
    for label,objects in by_class.items():
        ids=list(objects)
        columns=np.array([objects[k][0] for k in ids])
        values=np.array([[rows[i]['volume_ml'],rows[i]['mass_g']] for i in columns])
        indices=np.array([i for k in ids for i in objects[k]])
        group=np.array([j for j,k in enumerate(ids) for i in objects[k]])
        store[label]=(indices,group,values,np.median(values,axis=0))
    return store


def geometry(mask):
    ys,xs=np.where(mask.reshape(crop.GRID,crop.GRID))
    axes=sorted([np.ptp(xs)+1,np.ptp(ys)+1])
    # Physical distances are unknown; all three measurements are fractions of this photo.
    return np.log([*np.asarray(axes)/crop.GRID,np.sqrt(mask.mean())])


def alternatives(j,label,store,dist):
    cols,group,values,median=store[label]
    out={'baseline':median}
    for arm,raw in zip(METRICS,dist):
        if j is None or len(values)<3:
            out[arm]=median
            continue
        d=np.full(len(values),np.inf)
        np.minimum.at(d,group,raw[j,cols])
        # Limit duplicate camera views of the same food to one vote.
        rank=np.argsort(d,kind='stable')[:3]
        w=np.exp(-(d[rank]-d[rank].min()).clip(0,50))
        out[arm]=np.average(values[rank],axis=0,weights=w)
    return out


def train_choice(rows,fit,training,x,stats,sim,dist,recognition):
    ids=sorted({rows[i]['id'] for i in fit})
    options=[('baseline',0.)]+[(m,s) for m in METRICS for s in STEPS]
    measures=defaultdict(list)
    for seed in (24,984):
        for fold,held in enumerate(np.array_split(np.random.default_rng(seed).permutation(ids),4)):
            testing=set(held)
            f=[i for i in fit if rows[i]['id'] not in testing]
            q=[i for i in fit if rows[i]['id'] in testing]
            store=gallery(rows,f)
            predictor=crop.parts.fit_detector(stats,rows,f)
            reference=[predictor[0][2+crop.parts.score_map(x[i],predictor)[training[i],2:].mean(0).argmax()] for i in q]
            cats,v=crop.vote(sim,rows,f,q)
            labels=crop.named(cats,v,reference)[recognition]
            samples=[alternatives(i,c,store,dist) for i,c in zip(q,labels,strict=True)]
            truth=np.asarray([[rows[i]['volume_ml'],rows[i]['mass_g']] for i in q])
            ref=np.array([r['baseline'] for r in samples])
            e0=abs(ref-truth)
            groups=np.asarray([rows[i]['id'] for i in q])
            # Define "large" using measurements of distinct training objects in that fold.
            cut=np.quantile(np.vstack([r[2] for r in store.values()]),.75,axis=0)
            weights=np.asarray([1/np.count_nonzero(groups==g) for g in groups])
            for option in options:
                branch,fraction=option
                candidate=np.array([r[branch] for r in samples])
                e=abs(ref+fraction*(candidate-ref)-truth)-e0
                delta=(e/truth*100*weights[:,None]).sum(0)
                large=truth>=cut
                big=(e*weights[:,None]*large).sum(0)
                measures[option].append((delta,big,len(set(groups)),(weights[:,None]*large).sum(0)))
    scores={}
    for opt,data in measures.items():
        gain,large_gain,objects,large_objects=map(np.stack,zip(*data))
        scores[opt]={'mape_change':(gain.sum(0)/objects.sum()).tolist(),'large_mae_change':(large_gain.sum(0)/large_objects.sum(0)).tolist(),
                     'seed_mape':[(gain[s:s+4].sum(0)/objects[s:s+4].sum()).tolist() for s in (0,4)],
                     'seed_large_mae':[(large_gain[s:s+4].sum(0)/large_objects[s:s+4].sum(0)).tolist() for s in (0,4)],
                     'positive_folds':(gain<0).sum(0).tolist()}
    selected=[]
    for t in (0,1):
        valid=[a for a,v in scores.items() if all(g[t]<0 for g in v['seed_mape']) and
               all(g[t]<=0 for g in v['seed_large_mae']) and v['positive_folds'][t]>=5]
        selected.append(min(valid,key=lambda a:scores[a]['mape_change'][t],default=options[0]))
    return selected,[{'option':opt,**s} for opt,s in scores.items()]


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rows,n,first,_,x,stats,training,keys,setups=crop.prepare()
    parent=read_json(crop.OUTPUT/'results.json')
    lock=read_json(crop.OUTPUT/'selection-lock.json')
    assert parent['lock']==sha256(crop.OUTPUT/'selection-lock.json')
    file=crop.OUTPUT/'crop-features.npz'
    assert lock['crop_embeddings']==sha256(file)
    with np.load(file) as z:
        np.testing.assert_array_equal(z['keys'],list(keys))
        features=z['features'].astype('f4')
    sim=np.stack([features[:,mode]@features[:n,mode].T for mode in (0,1)],axis=1)
    shape=np.array([geometry(mask) for _,mask in keys.values()])
    app=(1-sim.mean(1)).clip(0)/.12
    area=abs(shape[:,None,:]-shape[None,:n,:]).mean(2)/.18
    dist=(app,area,.5*(app+area))
    index={k:j for j,k in enumerate(keys)}
    locks={}
    for setup,folds in setups.items():
        locks[setup]=[]
        for (fit,slots,_),old in zip(folds,lock['choices'][setup],strict=True):
            selected,table=train_choice(rows,fit,training,x,stats,sim,dist,old['choice'])
            locks[setup].append({'scenes':old['scenes'],'recognition':old['choice'],'size_rule_ml_g':selected,'oof':table})
    archive=OUTPUT/'training-lock.json'
    atomic_json(archive,{'source':sha256(__file__),'input':sha256(crop.OUTPUT/'results.json'),'seeds':[24,984],'neighbors':3,
              'rules':'two object CV layouts; require lower overall MAPE, no extra absolute error in large quartile in both seeds, 5/8 improved folds',
              'large_quartile':'per endpoint, train object 75th percentile','choices':locks})
    results={}
    for setup,folds in setups.items():
        before=crop.OUTPUT/(setup+'-predictions.csv')
        assert sha256(before)==parent['setups'][setup]['ledger']
        with before.open(encoding='utf8',newline='') as file:
            ledger={r['photo']:r for r in csv.DictReader(file)}
        records=[]
        for (fit,slots,_),chosen in zip(folds,locks[setup],strict=True):
            store=gallery(rows,fit)
            for j,items in slots:
                prev=ledger[rows[j]['path']]
                names=prev['selected_labels'].split('|')
                size=[alternatives(index[k] if k is not None else None,c,store,dist)
                          for c,(_,k) in zip(names,items,strict=True)]
                totals={a:sum(r[a] for r in size) for a in ['baseline',*METRICS]}
                center=totals['baseline']
                np.testing.assert_allclose(center,[float(prev['selected_ml']),float(prev['selected_g'])])
                totals['selected']=[center[t]+shrink*(totals[branch][t]-center[t])
                                      for t,(branch,shrink) in enumerate(chosen['size_rule_ml_g'])]
                rec={s:prev[s] for s in ('id','photo','cohort','view','expected','both_known','actual_ml','actual_g')}
                for a,v in totals.items():
                    rec.update({a+'_labels':prev['selected_labels'],a+'_ml':float(v[0]),a+'_g':float(v[1])})
                records.append(rec)
        dest=OUTPUT/(setup+'-predictions.csv')
        save_csv(dest,records)
        results[setup]={'ledger':sha256(dest),'summary':summarize(records,ARMS)}
        atomic_json(OUTPUT/'results.json',{'selection_lock':sha256(archive),'setups':results})
        print(setup,Counter(tuple(v['size_rule_ml_g'][0]) for v in locks[setup]),flush=True)


if __name__=='__main__':
    run()
