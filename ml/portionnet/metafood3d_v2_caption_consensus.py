"""Use caption/visual category agreement to apply a class-specific energy density from training."""

from itertools import product
import re

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer

from . import metafood3d_v2_caption_amount as amount
from . import metafood3d_v2_phase4_member as member
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = amount.OUTPUT.parent / 'portionnet-caption-consensus-v1'
MODES = ('visual', 'named', 'name-and-vision', 'two-classifiers', 'combined')


def words(s):
    def singular(t):
        if t.endswith('ies'):
            return t[:-3]+'y'
        return t[:-1] if t.endswith('s') and len(t)>4 else t
    return ' '+ ' '.join(singular(x) for x in re.findall('[a-z]+',s.lower()))+' '


def exact_name(labels, descriptions):
    # Only accept whole words. Choose the longest complete class name when a longer class includes a shorter one.
    names = [words(x) for x in labels]
    out = []
    for text in descriptions:
        text = words(text)
        hits = [j for j,key in enumerate(names) if key in text]
        maxlen = max((len(names[j]) for j in hits), default=0)
        winners = [j for j in hits if len(names[j])==maxlen]
        out.append(winners[0] if len(winners)==1 else -1)
    return np.asarray(out)


def bank(data, schemas, fit, query, train_captions, held_captions, slots, base, ref):
    categories, index, count=np.unique(data.classes[fit],return_inverse=True,return_counts=True)
    target=np.eye(len(categories))[index]
    kfit=kquery=0.
    for schema in schemas:
        k,c=amount.gallery.visual.visual_kernel(schema,fit,query)
        kfit+=.5*k
        kquery+=.5*c.reshape(len(query),VIEWS,-1)[np.arange(len(query))[:,None],slots].reshape(-1,len(fit))
    coeff=solve(kfit.astype(np.float64)+.14*np.eye(len(fit)),target,assume_a='pos')
    vision=kquery@coeff
    vector=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),min_df=2,max_features=1800)
    t=vector.fit_transform(train_captions.ravel()).toarray().reshape(*train_captions.shape,-1).mean(1)
    t=amount.unit(t)
    q=vector.transform(held_captions.ravel())
    language=(q@t.T)@solve(t@t.T+.15*np.eye(len(t)),target,assume_a='pos')
    names=np.array(data.labels)[categories]
    cap_id=exact_name(names,held_captions.ravel())
    vis_id=vision.argmax(1)
    cap_learned=language.argmax(1)
    combined=(.70*vision+.30*language).argmax(1)
    predicted={'visual':vis_id,'named':cap_id,'name-and-vision':np.where(vis_id==cap_id,vis_id,-1),
        'two-classifiers':np.where(vis_id==cap_learned,vis_id,-1),'combined':combined}
    y=data.targets[fit].astype(np.float64)
    residual=np.log1p(y[:,1:2])-np.log1p(base[...,1])
    spec=np.asarray([np.median(y[index==j,1]/y[index==j,0].clip(.01)) for j in range(len(categories))])
    bias=np.asarray([np.median(residual[index==j]) for j in range(len(categories))])
    predictions={}
    for name,guessed in predicted.items():
        shape=slots.shape
        ids=guessed.clip(0)
        vol=ref[...,0].ravel()
        calories=ref[...,1].ravel()
        concentration=np.log1p(vol*spec[ids])-np.log1p(calories)
        for method,deltas in [('density',concentration),('bias',bias[ids])]:
            predictions[name+'-'+method]=np.where(guessed>=0,deltas,0.).clip(-.45,.45).reshape(shape)
    recognition={k: np.where(ids>=0,categories[ids.clip(0)],-1).reshape(slots.shape) for k,ids in predicted.items()}
    return predictions,recognition


def scores(pred,truth):
    found=pred>=0
    return {'triggered':int(found.sum()),'total':int(pred.size),'on_triggered_accuracy':
            float(((pred==truth)&found).sum()/max(1,found.sum()))}


def run():
    data=Development.load(PREPARED)
    reference=amount.gallery.OUTPUT/'training-oof.npz'
    with np.load(reference,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],data.train)
        base,slots=z['base'],z['slots']
    (train,dev),proof=amount.feature_rows(data,slots)
    rgb,_,stamp=amount.gallery.visual.rgb_inputs(data)
    recipes,recipe_proof=member.irclip.verify_features(data,member.irclip.IR_FEATURES,768,
                                                       ['recipe_crop','recipe_full','recipe_parts'])
    schemas=(rgb,recipes)
    refs,groups,rec={},[],{}
    for fit,held in data.folds(7):
        f,h=(np.searchsorted(data.train,ids) for ids in (fit,held))
        p,classes=bank(data,schemas,fit,held,train[0][f],train[0][h],slots[h],base[f],base[h])
        for k,v in p.items():
            refs.setdefault(k,np.full(slots.shape,np.nan))[h]=v
        for k,v in classes.items():
            rec.setdefault(k,np.full(slots.shape,-1,int))[h]=v
        groups.append((f,h))
    if not all(np.isfinite(v).all() for v in refs.values()):
        raise ValueError('Incomplete OOF caption gates.')
    y=data.targets[data.train,None,1]
    cutoff=np.empty((len(y),1))
    big=np.zeros(len(y),bool)
    for f,h in groups:
        cutoff[h]=np.quantile(base[f,:,1],.75)
        big[h]=y[h,0]>=np.quantile(y[f,0],.75)
    trials=[]
    for k,mode,w in product(refs,('all','large-safe','raise'),(.125,.375,.75,1.)):
        p=amount.adjust(base[...,1],refs[k],w,mode,cutoff)
        delta=abs(p-y)-abs(base[...,1]-y)
        folds=[float(delta[h].mean()) for f,h in groups]
        positive=y[:,0]>0
        mape=float(100*(delta[positive]/y[positive]).mean())
        eligible=delta.mean()<0 and sum(v<0 for v in folds)>=4 and delta[big].mean()<=0 and mape<=0
        trials.append({'config':[k,mode,w],'overall':float(delta.mean()),'large':float(delta[big].mean()),
                      'mape_pp':mape,'fold_changes':folds,'eligible':bool(eligible)})
    trials.sort(key=lambda r:r['overall'])
    selected={}
    for family in (*MODES,'all'):
        eligible=(r for r in trials if r['eligible'] and
                  (family=='all' or r['config'][0].rsplit('-',1)[0]==family))
        selected[family]=next(eligible,None)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=OUTPUT/'training-lock.json'
    chosen=selected['all']
    output=base.copy()
    if chosen:
        k,m,w=chosen['config']
        output[...,1]=amount.adjust(base[...,1],refs[k],w,m,cutoff)
    archive=OUTPUT/'training-oof.npz'
    np.savez_compressed(archive,ids=data.train,slots=slots,base=base,selected=output)
    atomic_json(lock,{'code_sha256':sha256(__file__),'dataset':data.fingerprint,'vlm':proof,
        'rgb_sha256':stamp,'recipe_sha256':recipe_proof['sha256'],'training_oof_sha256':sha256(archive),
        'trials':trials,'choices':selected,'recognition':{k:scores(v,data.classes[data.train,None]) for k,v in rec.items()},
        'dev_evaluations':0,'test_evaluations':0})
    ref=open_ledger(amount.gallery.strong.tail.OUTPUT/'locked-predictions.csv',data)
    slots_dev=np.broadcast_to(np.arange(VIEWS),ref.shape[:2])
    signals,classes=bank(data,schemas,data.train,data.val,train[0],dev[0],slots_dev,base,ref)
    result={}
    for family,row in selected.items():
        out=ref.copy()
        if row:
            k,m,w=row['config']
            out[...,1]=amount.adjust(ref[...,1],signals[k],w,m,np.quantile(base[...,1],.75))
        path=OUTPUT/(family+'-predictions.csv')
        save_predictions(path,data,out,data.val)
        np.testing.assert_array_equal(open_ledger(path,data),out)
        result[family]={'metrics':metrics(data,out,data.val),'paired':paired(data,ref,out),'ledger_sha256':sha256(path)}
    atomic_json(OUTPUT/'results.json',{'lock_sha256':sha256(lock),'baseline':metrics(data,ref,data.val),'arms':result,
        'recognition':{k:scores(v,data.classes[data.val,None]) for k,v in classes.items()},'historical_test_evaluations':0})
    print('Confirmed', {k:v['metrics']['selection_score'] for k,v in result.items()}, flush=True)


if __name__=='__main__':
    run()
