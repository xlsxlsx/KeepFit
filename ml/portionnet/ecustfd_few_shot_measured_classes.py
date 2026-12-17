"""Exhaustive specimen-held-out addition of one or two measured examples of each unsupported class."""

from collections import Counter
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_unseen_single_cards as external
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUT = Path('research/portionnet/ecustfd-few-shot-measured-classes-v1')
crop, size, orth = external.crop, external.size, external.orth
ARMS = ('parent', 'names', 'measured', 'oracle')


def donor_sets(foods):
    plans = {}
    labels = sorted({r['label'] for r in foods})
    assert labels == ['plum','sachima']
    for r in foods:
        allowed = {label:[d['id'] for d in foods if d['label']==label and d['id']!=r['id'] and
                   (d['label']!=r['label'] or (d['volume_ml']!=r['volume_ml'] and d['mass_g']!=r['mass_g']))]
                   for label in labels}
        plans[r['id']] = {str(k):list(product(*(list(combinations(allowed[label],k)) for label in labels)))
                          for k in (1,2)}
    return plans


def study():
    parent = external.OUT
    protocol = read_json(parent/'protocol.json')
    source = read_json(parent/'results.json')
    assert sha256(parent/'protocol.json')==source['protocol'] and sha256(parent/'predictions.csv')==source['ledger']
    all_foods = protocol['specimens']
    foods = [r for r in all_foods if not r['class_in_train']]
    assert len(foods)==9 and all(not r['training_collisions'] for r in foods)
    plans = donor_sets(foods)
    OUT.mkdir(parents=True,exist_ok=True)
    lock = OUT/'protocol.json'
    atomic_json(lock,{'source':sha256(__file__),'parent':source['ledger'],'training_lock':protocol['orthogonal_lock'],
        'rule':'Add the same number of specimens from each new class (one or two) even when predicting the other class. Enumerate every eligible combination without using image scores. Hold out full specimen. Exclude any same-class donor matching the query in weight OR volume.',
        'recognition':'unchanged frozen guarded crop rule; training donors use their author boxes; held image uses automatic intact crop or existing fallback',
        'size':'recognized new name alone uses global singleton median as historical; with measurements use class median across distinct added specimens',
        'outcomes':'one independent RGB per physical specimen, original images only; average errors across combinations within specimen before averaging specimens; no tuning; oracle uses true name only to diagnose amount',
        'plans':plans})
    _,members = external.release.author_release(external.release.AUDIT)
    rows,pixels = external.variants(all_foods,members)
    train,_,folds,references,_,_ = orth.prepare()
    fit,detector,maskrule,sizerule,_,store,_ = folds['single']
    original,size_vectors = references[0],references[2]
    oldrule = read_json(size.OUTPUT/'training-lock.json')['choices']['global-exclusion'][0]['recognition']
    patchrule = read_json(crop.parts.OUTPUT/'results.json')['setups']['global-exclusion']['protocols'][0]['rule']
    known_ids={train[i]['id']:train[i] for i in fit}
    unknown_typical=np.median([[d['volume_ml'],d['mass_g']] for d in known_ids.values()],axis=0)
    patchdata,masks=orth.rescue.compose_baseline(rows,parent,'')
    ids={r['id']:i for i,r in enumerate(rows) if r['condition']=='original'}
    donor_keys={}
    query={}
    lookup={r['id']:r for r in foods}
    for key,r in lookup.items():
        i=ids[key]
        w,h,boxes=external.release.boxes((external.IMAGES/r['xml']).read_bytes())
        box=next(b for b in boxes if b['name'] not in external.release.COINS)['bbox_xyxy']
        roi=crop.training_mask(np.array(box)/[w,h,w,h],masks[i])
        donor_keys[crop.packed(i,roi)]=(i,roi)
        heat=crop.parts.score_map(patchdata[i],detector)
        selected=crop.objects.choose(crop.objects.candidates(masks[i],heat,detector[0]),maskrule)
        if selected:
            assert len(selected)==1
            old_name,mask=selected[0]
            query[key]=(old_name,crop.packed(i,mask),size.geometry(mask))
        else:
            query[key]=(crop.parts.regions(heat,detector[0],patchrule)[0][1],None,None)
    extra_folder=OUT/'donor-crops'
    extra_folder.mkdir(exist_ok=True)
    with patch.object(crop,'OUTPUT',extra_folder):
        donors=crop.encode(donor_keys,rows,pixels)
    files=parent/'intact-crops'
    assert sha256(files/'crop-features.npz')==read_json(files/'crop-features.json')['sha256']
    with np.load(files/'crop-features.npz') as f:
        desc=f['features'].astype('f4')
        index={k:i for i,k in enumerate(f['keys'])}
    refs=[*train,*foods]
    sim=orth.rescue.similarities(desc,np.concatenate([original,donors]))
    orig_dists=(1-sim[:,:,:len(train)].mean(1)).clip(0)/.12
    qshapes=np.array([size.geometry(np.unpackbits(np.frombuffer(bytes.fromhex(k.split(':')[1]),'u1'),count=crop.GRID**2).astype(bool)) for k in index])
    gdist=abs(qshapes[:,None]-size_vectors).mean(2)/.18
    distances=(orig_dists,gdist,.5*(orig_dists+gdist))
    known_preds={r['id']:r for r in orth.rescue.rows(parent/'predictions.csv') if r['condition']=='original'}
    ids_index={r['id']:len(train)+i for i,r in enumerate(foods)}
    records=[]
    for r in foods:
        key=r['id']
        name,k,_=query[key]
        j=index.get(k)
        def recognize(indices):
            if j is None:
                return name
            cats,scores=crop.vote(sim,refs,indices,[j])
            return str(crop.named(cats,scores,[name])[oldrule][0])
        def estimate_old(label):
            values=size.alternatives(j,label,store,distances)
            return np.array([values['baseline'][t]+weight*(values[method][t]-values['baseline'][t])
                             for t,(method,weight) in enumerate(sizerule)])
        before=recognize(fit)
        val=estimate_old(before)
        old=known_preds[key]
        assert before==old['raw_labels']
        np.testing.assert_allclose(val,[float(old['raw_ml']),float(old['raw_g'])],atol=.001,rtol=0)
        for budget,options in plans[key].items():
            for group in options:
                donor_ids=[d for cat in group for d in cat]
                train_new=[*fit,*[ids_index[d] for d in donor_ids]]
                after=recognize(train_new)
                typical={lookup[g[0]]['label']:np.median([[lookup[d]['volume_ml'],lookup[d]['mass_g']] for d in g],axis=0) for g in group}
                name_guess=unknown_typical if after in typical else estimate_old(after)
                measured=typical.get(after,name_guess)
                out={'id':key,'budget':int(budget),'references':'|'.join(donor_ids),'label':r['label'],
                     'actual_ml':r['volume_ml'],'actual_g':r['mass_g'],'parent_label':before,'after_label':after,
                     'automatic_crop':j is not None}
                for a,est in zip(ARMS,(val,name_guess,measured,typical[r['label']]),strict=True):
                    out[a+'_ml'],out[a+'_g']=map(float,est)
                records.append(out)
    ledger=OUT/'predictions.csv'
    save_csv(ledger,records)
    small={r['id'] for r in records if r['budget']==2}
    subsets={'one_all':[r for r in records if r['budget']==1],
             'one_common':[r for r in records if r['budget']==1 and r['id'] in small],
             'two_common':[r for r in records if r['budget']==2]}
    for lab in ('plum','sachima'):
        for b in (1,2):
            subsets[f'{lab}_{b}']=[r for r in records if r['budget']==b and r['label']==lab]
    scores={k:score(v) for k,v in subsets.items()}
    atomic_json(OUT/'results.json',{'source_protocol':sha256(lock),'ledger':sha256(ledger),'fallback_ml_g':unknown_typical.tolist(),'scores':scores})
    for k,s in scores.items():
        print(k,s['objects'],s['trials'],[(a,np.round(s[a]['mape_ml_g'],2).tolist()) for a in ARMS],s['name_accuracy_pct_after'],flush=True)


def score(rows):
    names=sorted({r['id'] for r in rows})
    draws=np.random.default_rng(12056).integers(len(names),size=(30000,len(names)))
    per_food={}
    for key in names:
        rs=[r for r in rows if r['id']==key]
        actual=np.array([rs[0]['actual_ml'],rs[0]['actual_g']])
        datum={'trials':len(rs),'actual_ml_g':actual.tolist(),
               'name_accuracy':float(np.mean([r['after_label']==r['label'] for r in rs])),
               'label_counts':dict(Counter(r['after_label'] for r in rs))}
        for a in ARMS:
            estimates=np.array([[r[a+'_ml'],r[a+'_g']] for r in rs])
            datum[a]={'mape_ml_g':(abs(estimates-actual)/actual*100).mean(0).tolist(),
                      'mean_prediction_ml_g':estimates.mean(0).tolist()}
        per_food[key]=datum
    result={'objects':len(names),'trials':len(rows),'name_accuracy_pct_after':100*np.mean([v['name_accuracy'] for v in per_food.values()]),'per_food':per_food}
    baseline=np.array([v['parent']['mape_ml_g'] for v in per_food.values()])
    for a in ARMS:
        errors=np.array([v[a]['mape_ml_g'] for v in per_food.values()])
        paired=baseline-errors
        result[a]={'mape_ml_g':errors.mean(0).tolist(),'mape_ci95':np.quantile(errors[draws].mean(1),[.025,.975],axis=0).T.tolist(),
                   'gain_over_parent':paired.mean(0).tolist(),'gain_ci95':np.quantile(paired[draws].mean(1),[.025,.975],axis=0).T.tolist()}
    return result


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    study()
