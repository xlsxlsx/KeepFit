"""Leave an entire dish out when expanding the gallery with measured items from other mixed dishes."""

import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import ecustfd_intact_crop_recognition as crop
from . import ecustfd_intact_item_size as size
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .ecustfd_crop_score import summarize

OUT=Path('research/portionnet/ecustfd-other-dish-gallery-v1')
ARMS=['baseline','more-names','new-category-typical','more-sizes','both','shuffled-names','shuffled-labels']


def build():
    rows,n,first,pixels,x,stats,training,keys,setups=crop.prepare()
    fit,queries,_=setups['global-exclusion'][0]
    raw=crop.mask_bank(crop.objects.OUTPUT,rows[:n+first],pixels)
    extra_train,more_keys,more_shapes=[],{},[]
    for i in range(n,n+first):
        row=rows[i]
        w,h=row['image_size']
        for it in row['items']:
            box=np.array(it['food'])/np.array([w,h,w,h])
            mask=crop.training_mask(box,raw[i])
            k=crop.packed(i,mask)
            assert k not in more_keys
            more_keys[k]=(i,mask)
            more_shapes.append(size.geometry(mask))
            extra_train.append({'id':row['id']+'/'+it['label'],'scene':row['id'],'label':it['label'],
                             'volume_ml':it['volume_ml'],'mass_g':it['mass_g'],'angle':row['angle']})
    feat_dir=OUT/'reference-crops'
    feat_dir.mkdir(exist_ok=True)
    with patch.object(crop,'OUTPUT',feat_dir):
        more=crop.encode(more_keys,rows,pixels)
    original=crop.OUTPUT/'crop-features.npz'
    assert sha256(original)==read_json(crop.OUTPUT/'selection-lock.json')['crop_embeddings']
    with np.load(original) as z:
        np.testing.assert_array_equal(z['keys'],list(keys))
        features=z['features'].astype('f4')
    by_key={k:i for i,k in enumerate(keys)}
    train=rows[:n]+extra_train
    train_features=np.concatenate([features[:n],more])
    train_shape=np.stack([size.geometry(k) for k in training]+more_shapes)
    shape=np.stack([size.geometry(mask) for _,mask in keys.values()])
    sim=np.stack([features[:,k]@train_features[:,k].T for k in (0,1)],axis=1)
    distance=(1-sim.mean(1)).clip(0)/.12
    geometry=abs(shape[:,None]-train_shape).mean(2)/.18
    return rows,n,first,fit,queries,train,sim,(distance,geometry,.5*(distance+geometry)),by_key


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    rows,n,first,fit,queries,train,sim,dist,by_key=build()
    frozen=read_json(size.OUTPUT/'training-lock.json')['choices']['global-exclusion'][0]
    path=size.OUTPUT/'global-exclusion-predictions.csv'
    assert sha256(path)==read_json(size.OUTPUT/'results.json')['setups']['global-exclusion']['ledger']
    with path.open(encoding='utf8',newline='') as f:
        parent={r['photo']:r for r in csv.DictReader(f)}
    scenes=sorted({rows[i]['id'] for i,_ in queries})
    locks=[]
    results=[]
    for dish in scenes:
        items=next(r['items'] for r in rows[n:n+first] if r['id']==dish)
        def collides(r):
            return any(r['label']==it['label'] and (r['mass_g']==it['mass_g'] or r['volume_ml']==it['volume_ml']) for it in items)
        add=[i for i in range(n,len(train)) if train[i]['scene']!=dish and not collides(train[i])]
        wider=[*fit,*add]
        assert not any(collides(train[i]) for i in wider)
        old=size.gallery(train,fit)
        all_store=size.gallery(train,wider)
        # For a newly named category with no singleton measurements, isolate the recognition-only intervention
        # by assigning the singleton gallery's unconditional median.
        singleton_rows={train[i]['id']:train[i] for i in fit}
        unknown_median=np.median([[r['volume_ml'],r['mass_g']] for r in singleton_rows.values()],axis=0)
        neg=[dict(r) for r in train]
        unique=sorted({train[i]['id'] for i in add})
        raw=[train[next(i for i in add if train[i]['id']==k)]['label'] for k in unique]
        crossed=dict(zip(unique,np.random.default_rng(746).permutation(raw)))
        for i in add:
            neg[i]['label']=str(crossed[train[i]['id']])
        wrong_store=size.gallery(neg,wider)
        locks.append({'held':dish,'added_object_ids':unique,'added_photo_crops':len(add),
            'added_new_categories':sorted(set(all_store)-set(old))})
        for q,objects in queries:
            r=rows[q]
            if r['id']!=dish:
                continue
            src=parent[r['path']]
            baseline=src['selected_labels'].split('|')
            out={k:src[k] for k in ('id','photo','cohort','view','expected','both_known','actual_ml','actual_g')}
            out['actual_ml'],out['actual_g']=float(out['actual_ml']),float(out['actual_g'])
            for arm in ARMS:
                use_more_names=arm in ('more-names','new-category-typical','both','shuffled-names','shuffled-labels')
                use_more_size=arm in ('more-sizes','both','shuffled-labels')
                gallery=all_store if use_more_size else old
                labels=baseline.copy()
                if use_more_names:
                    valid=[i for i,(_,key) in enumerate(objects) if key is not None]
                    if valid:
                        qs=[by_key[objects[i][1]] for i in valid]
                        refs=neg if arm in ('shuffled-names','shuffled-labels') else train
                        if arm=='shuffled-labels':
                            gallery=wrong_store
                        cats,votes=crop.vote(sim,refs,wider,qs)
                        predicted=crop.named(cats,votes,[objects[i][0] for i in valid])[frozen['recognition']]
                        for i,c in zip(valid,predicted):
                            labels[i]=str(c)
                values=[]
                for label,(_,key) in zip(labels,objects,strict=True):
                    if label in gallery:
                        p=size.alternatives(by_key.get(key),label,gallery,dist)
                        v=np.array([p['baseline'][t]+fraction*(p[option][t]-p['baseline'][t])
                                for t,(option,fraction) in enumerate(frozen['size_rule_ml_g'])])
                    elif arm=='new-category-typical' and label in all_store:
                        v=all_store[label][3]
                    else:
                        v=unknown_median
                    values.append(v)
                total=np.sum(values,axis=0)
                out[arm+'_labels']='|'.join(labels)
                out[arm+'_ml'],out[arm+'_g']=total
                if arm=='baseline':
                    np.testing.assert_allclose(total,[float(src['selected_ml']),float(src['selected_g'])],atol=1.e-7)
            results.append(out)
    dest=OUT/'predictions.csv'
    save_csv(dest,results)
    scores=summarize(results,ARMS)
    atomic_json(OUT/'results.json',{'source':sha256(__file__),'reference_model':sha256(size.OUTPUT/'training-lock.json'),'rules':frozen,
       'reference_images_per_donor':2,'outer_holdout_entire_plate':True,'fit_for_each_dish':locks,
       'negative_control':'permute added class names by physical item inside each training fold, keep measurements',
       'ledger':sha256(dest),'scores':scores})
    for a in ARMS:
        print(a,[(k,round(scores[a][k]['all']['mape_pct_equal_dish'][0],2),scores[a][k]['all']['all_names_correct'])
                      for k in ('first','repeat')],flush=True)


if __name__=='__main__':
    run()
