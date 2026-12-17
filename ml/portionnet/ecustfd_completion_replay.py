"""Replay the locked two-food estimator on a batch of arbitrary single RGBs."""

from unittest.mock import patch

import numpy as np

from . import ecustfd_controlled_occlusion as oc
from .common import read_json,sha256


def predict(variants,images,out):
    crop,size=oc.crop,oc.size
    train,first,pixels,_=crop.source.load(fold_pool=True)
    features=out/'features'
    features.mkdir(parents=True,exist_ok=True)
    with patch.object(oc.patches,'OUTPUT',features):
        x,_,_=oc.patches.encode(variants,images)
    x=crop.parts.unit(x)
    with patch.object(crop.objects,'OUTPUT',out):
        proposals=crop.objects.bank(variants,images)
    native,boxes=crop.load_features(crop.parts.OUTPUT,train+first)
    stats=crop.parts.training_stats(native[:len(train)],boxes[:len(train)])
    train_masks=crop.mask_bank(crop.objects.OUTPUT,train+first,pixels)
    training=[crop.training_mask(boxes[i,0],train_masks[i]) for i in range(len(train))]
    previous=crop.OUTPUT/'crop-features.npz'
    assert sha256(previous)==read_json(previous.with_name('crop-features.json'))['sha256']
    with np.load(previous) as db:
        np.testing.assert_array_equal(db['keys'][:len(train)],[crop.packed(i,m) for i,m in enumerate(training)])
        old=db['features'][:len(train)].astype('f4')
    partlock=read_json(crop.parts.OUTPUT/'results.json')['setups']['per-dish-exclusion']['protocols']
    masklock=read_json(crop.objects.OUTPUT/'results.json')['setups']['per-dish-exclusion']['locks']
    sizelock=read_json(size.OUTPUT/'training-lock.json')['choices']['per-dish-exclusion']
    keys,slots={},[]
    for cfg,masks,prev in zip(partlock,masklock,sizelock,strict=True):
        assert cfg['scenes']==masks['scenes']==prev['scenes']
        fit=crop.objects.eligible(train,set(cfg['fit_ids']))
        model=crop.parts.fit_detector(stats,train,fit)
        for j,row in enumerate(variants):
            if row['id'] not in cfg['scenes']:
                continue
            heat=crop.parts.score_map(x[j],model)
            found=crop.objects.choose(crop.objects.candidates(proposals[j],heat,model[0]),masks['rule'])
            items=[]
            for name,mask in found:
                key=crop.packed(j,mask)
                keys[key]=(j,mask)
                items.append((name,key))
            if not items:
                items=[(crop.parts.regions(heat,model[0],cfg['rule'])[0][1],None)]
            slots.append((fit,prev,j,items))
    folder=out/'crops'
    folder.mkdir(exist_ok=True)
    with patch.object(crop,'OUTPUT',folder):
        descriptors=crop.encode(keys,variants,images)
    sim=np.stack([descriptors[:,k]@old[:,k].T for k in (0,1)],axis=1)
    app=(1-sim.mean(1)).clip(0)/.12
    shape=np.stack([size.geometry(mask) for _,mask in keys.values()])
    native_shape=np.stack([size.geometry(mask) for mask in training])
    geom=abs(shape[:,None,:]-native_shape[None,:,:]).mean(2)/.18
    dist=(app,geom,.5*(app+geom))
    index={key:j for j,key in enumerate(keys)}
    predictions={}
    for fit,lock,j,items in slots:
        store=size.gallery(train,fit)
        names=[c for c,_ in items]
        valid=[i for i,(_,k) in enumerate(items) if k is not None]
        if valid:
            cats,v=crop.vote(sim,train,fit,[index[items[i][1]] for i in valid])
            recognized=crop.named(cats,v,[names[i] for i in valid])[lock['recognition']]
            for i,c in zip(valid,recognized,strict=True):
                names[i]=str(c)
        options=[size.alternatives(index[k] if k is not None else None,c,store,dist)
                 for c,(_,k) in zip(names,items,strict=True)]
        quantities=[]
        for endpoint,(arm,weight) in enumerate(lock['size_rule_ml_g']):
            base=sum(v['baseline'][endpoint] for v in options)
            quantities.append(base+weight*(sum(v[arm][endpoint] for v in options)-base))
        predictions[variants[j]['path']]={'guessed':'|'.join(names),'prediction_ml':quantities[0],'prediction_g':quantities[1]}
    assert len(predictions)==len(variants)
    return predictions
