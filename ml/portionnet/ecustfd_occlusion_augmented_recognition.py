"""Recognize a partly visible food using additional cropped photographs of occluded training foods."""

from collections import Counter
import csv
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_controlled_occlusion as study
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv

crop=study.crop
size=study.size
OUTPUT=study.OUTPUT.parent/'ecustfd-occlusion-augmented-recognition-v1'
SETTINGS=(('old',0.),('blend',.5),('augmented',1.),('guarded',1.))


def paper_mask(img):
    """Find a large, uniformly colored rectangular patch without knowing its color or location."""
    flat=np.zeros(img.shape[:2],np.uint8)
    mid=img[1:-1,1:-1]
    flat[1:-1,1:-1]=np.all((mid==img[:-2,1:-1])&(mid==img[2:,1:-1])&
                             (mid==img[1:-1,:-2])&(mid==img[1:-1,2:]),axis=2)
    n,labels,stats,_=cv2.connectedComponentsWithStats(flat)
    boxes=[]
    h,w=flat.shape
    for i in range(1,n):
        x,y,a,b,p=stats[i]
        if x<=1 or y<=1 or x+a>=w-1 or y+b>=h-1:
            continue
        if min(a,b)<7 or p<h*w*.0015 or p>a*b or p<.985*a*b:
            continue
        boxes.append((x-1,y-1,x+a+1,y+b+1))
    mask=np.zeros_like(flat)
    for x,y,r,b in boxes:
        mask[y:b,x:r]=1
    return cv2.resize(mask.astype('f4'),(crop.GRID,crop.GRID),interpolation=cv2.INTER_AREA)>.12


def near_paper(region,paper):
    visual=region.reshape(crop.GRID,crop.GRID).astype('u1')
    adjacent=cv2.dilate(visual,np.ones((3,3),'u1'))>0
    return bool(np.count_nonzero(adjacent & paper)>=2)


def augmented_bank(train,pixels,regions):
    result=[]
    for n,(fraction,color,reverse) in enumerate(((.28,(82,83,86),False),(.48,(211,198,190),True),(.37,(134,159,146),True))):
        folder=OUTPUT/f'train-{n}'
        folder.mkdir(exist_ok=True)
        rows=[]
        keys={}
        data={}
        for i,r in enumerate(train):
            img=cv2.imdecode(np.frombuffer(pixels[r['path']],'u1'),cv2.IMREAD_COLOR)
            h,w=img.shape[:2]
            a,b,c,d=r['food']
            width=round(fraction*(c-a))
            left=a if (bool(i%2)^reverse) else c-width
            img[b:d,left:left+width]=color
            drop=np.zeros((h,w),'u1')
            drop[b:d,left:left+width]=1
            cover=cv2.resize(drop.astype('f4'),(crop.GRID,crop.GRID),interpolation=cv2.INTER_AREA)>.5
            remaining=regions[i] & ~cover.ravel()
            if not remaining.any():
                remaining=regions[i]
            k=f'{n}/{r["path"]}'
            data[k]=cv2.imencode('.png',img,[cv2.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()
            rows.append({'path':k})
            keys[crop.packed(i,remaining)]=(i,remaining)
        with patch.object(crop,'OUTPUT',folder):
            result.append(crop.encode(keys,rows,data))
        print('Occluded training bank',n+1,len(rows),flush=True)
    return result


def similarity(q,b):
    return np.stack([q[:,k]@b[:,k].T for k in (0,1)],axis=1)


def names_for(oldvotes,newvotes,cats,prior):
    old=oldvotes.mean(1)
    aug=newvotes.mean(1)
    options=[prior,cats[(.5*old+.5*aug).argmax(1)],cats[aug.argmax(1)]]
    sorted_votes=np.sort(aug,axis=1)
    options.append(np.where(sorted_votes[:,-1]-sorted_votes[:,-2]>.035,options[2],prior))
    return options


def learn(train,fit,original,augmented):
    ids=sorted({train[i]['id'] for i in fit})
    scores=[]
    for group in np.array_split(np.random.default_rng(805).permutation(ids),4):
        hold=set(group)
        f=[i for i in fit if train[i]['id'] not in hold]
        q=[i for i in fit if train[i]['id'] in hold]
        cats,old=crop.vote(original,train,f,q)
        _,new=crop.vote(augmented,train,f,q)
        options=names_for(old,new,cats,cats[old.mean(1).argmax(1)])
        groups=np.array([train[i]['id'] for i in q])
        labels=np.array([train[i]['label'] for i in q])
        scores.append([float(np.mean([np.mean((r!=labels)[groups==k]) for k in set(groups)])) for r in options])
    errors=np.array(scores)-np.array(scores)[:,:1]
    usable=[j for j in range(1,len(SETTINGS)) if errors[:,j].mean()<0 and (errors[:,j]<0).sum()>=2 and
                       (errors[:,j]>0).sum()==0]
    best=min(usable,key=lambda j:errors[:,j].mean(),default=0)
    return best,scores


def read_rows(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def prepare():
    train,held,pixels,_=crop.source.load(fold_pool=True)
    variants,images,_=study.treatments(held,pixels)
    qt,_=crop.load_features(study.OUTPUT,variants)
    tx,boxes=crop.load_features(crop.parts.OUTPUT,train+held)
    stats=crop.parts.training_stats(tx[:len(train)],boxes[:len(train)])
    region_bank=crop.mask_bank(crop.objects.OUTPUT,train+held,pixels)
    train_regions=[crop.training_mask(boxes[i,0],region_bank[i]) for i in range(len(train))]
    with np.load(crop.OUTPUT/'crop-features.npz') as db:
        np.testing.assert_array_equal(db['keys'][:len(train)],[crop.packed(i,m) for i,m in enumerate(train_regions)])
        old=db['features'][:len(train)].astype('f4')
    variants_bank=crop.mask_bank(study.OUTPUT,variants,images)
    paper=[paper_mask(cv2.imdecode(np.frombuffer(images[r['path']],'u1'),cv2.IMREAD_COLOR)) for r in variants]
    maskspec=read_json(crop.objects.OUTPUT/'results.json')['setups']['per-dish-exclusion']['locks']
    protocols=read_json(crop.parts.OUTPUT/'results.json')['setups']['per-dish-exclusion']['protocols']
    fitted=read_json(size.OUTPUT/'training-lock.json')['choices']['per-dish-exclusion']
    targetcrop=study.OUTPUT/'crops'/'crop-features.npz'
    assert sha256(targetcrop)==read_json(targetcrop.with_suffix('.json'))['sha256']
    with np.load(targetcrop) as db:
        index={str(k):i for i,k in enumerate(db['keys'])}
        qrepr=db['features'].astype('f4')
    folds=[]
    shape=np.zeros((len(index),3))
    for f,a,b in zip(protocols,maskspec,fitted,strict=True):
        assert f['scenes']==a['scenes']==b['scenes']
        fit=crop.objects.eligible(train,set(f['fit_ids']))
        model=crop.parts.fit_detector(stats,train,fit)
        queries=[]
        for j,r in enumerate(variants):
            if r['id'] not in f['scenes']:
                continue
            scores=crop.parts.score_map(qt[j],model)
            found=crop.objects.choose(crop.objects.candidates(variants_bank[j],scores,model[0]),a['rule'])
            if not found:
                queries.append((j,[(crop.parts.regions(scores,model[0],f['rule'])[0][1],None,False)]))
                continue
            items=[]
            for label,mask in found:
                k=index[crop.packed(j,mask)]
                shape[k]=size.geometry(mask)
                items.append((label,k,near_paper(mask,paper[j])))
            queries.append((j,items))
        folds.append((fit,b,queries))
    aug=augmented_bank(train,pixels,train_regions)
    fit_old=similarity(aug[2],old)
    fit_aug=np.maximum(similarity(aug[2],aug[0]),similarity(aug[2],aug[1]))
    oldsim=similarity(qrepr,old)
    new=np.maximum(similarity(qrepr,aug[0]),similarity(qrepr,aug[1]))
    assert not np.any(np.all(shape==0,axis=1))
    app=(1-oldsim.mean(1)).clip(0)/.12
    geom=abs(shape[:,None,:]-np.stack([size.geometry(m) for m in train_regions])[None,:,:]).mean(2)/.18
    return train,variants,paper,folds,fit_old,fit_aug,oldsim,new,(app,geom,.5*(app+geom))


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    train,rows,paper,folds,fit_old,fit_aug,oldsim,newsim,dist=prepare()
    choice=[]
    for fit,prior,queries in folds:
        best,cv=learn(train,fit,fit_old,fit_aug)
        choice.append({'scenes':prior['scenes'],'rule':best,'class_error_by_fold':cv})
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'origins':sha256(study.OUTPUT/'results.json'),
                'gallery_clipping_fractions':[.28,.48],'training_validation_clipping_fraction':.37,'rule_names':SETTINGS,
                'selection':'four held-object folds in each fit gallery, mean lower, at least two wins, no losing fold',
                'decisions':choice,'seen_test_labels':0})
    original={r['condition']+'/'+r['photo']:r for r in read_rows(study.OUTPUT/'predictions.csv')}
    output=[]
    for (fit,cfg,queries),decision in zip(folds,choice,strict=True):
        store=size.gallery(train,fit)
        for j,items in queries:
            row=rows[j]
            rec=original[row['path']]
            labels=[a for a,_,_ in items]
            available=[i for i,(_,k,_) in enumerate(items) if k is not None]
            ids=[items[i][1] for i in available]
            by_option=[list(labels) for _ in SETTINGS]
            if ids:
                cats,old=crop.vote(oldsim,train,fit,ids)
                _,new=crop.vote(newsim,train,fit,ids)
                base=crop.named(cats,old,[labels[i] for i in available])[cfg['recognition']]
                options=names_for(old,new,cats,base)
                for dest,option in zip(by_option,options):
                    for i,prior,update in zip(available,base,option):
                        dest[i]=update if items[i][2] else prior
            assert '|'.join(by_option[0])==rec['guessed']
            entry={**rec,'rectangle_detected':int(paper[j].any()),'activated_masks':sum(int(v) for _,_,v in items)}
            for mode,k in [('baseline',0),('selected',decision['rule']),('forced',2)]:
                names=by_option[k]
                estimates=[size.alternatives(key,name,store,dist) for name,(_,key,_) in zip(names,items)]
                vals=[]
                for t,(rule,w) in enumerate(cfg['size_rule_ml_g']):
                    center=sum(r['baseline'][t] for r in estimates)
                    vals.append(center+w*(sum(r[rule][t] for r in estimates)-center))
                if mode=='baseline':
                    np.testing.assert_allclose(vals,[float(rec['prediction_ml']),float(rec['prediction_g'])],atol=2.e-5)
                entry[mode+'_labels']='|'.join(names)
                entry[mode+'_ml'],entry[mode+'_g']=vals
            output.append(entry)
    file=OUTPUT/'predictions.csv'
    save_csv(file,output)
    out={}
    for mode in ('baseline','selected','forced'):
        table=[{**r,'guessed':r[mode+'_labels'],'volume_ml':float(r['volume_ml']),'mass_g':float(r['mass_g']),
                'prediction_ml':r[mode+'_ml'],'prediction_g':r[mode+'_g']} for r in output]
        out[mode]=study.summary(table)
    conditions={}
    for arm in study.ARMS:
        r=[row for row in output if row['condition']==arm]
        y=np.array([float(v['volume_ml']) for v in r])
        se=abs(np.array([v['selected_ml'] for v in r])-y)/y*100
        be=abs(np.array([v['baseline_ml'] for v in r])-y)/y*100
        groups=np.array([v['id'] for v in r])
        d=np.array([(se-be)[groups==i].mean() for i in sorted(set(groups))])
        boot=np.random.default_rng(7781).integers(len(d),size=(20000,len(d)))
        conditions[arm]={'photos_with_rectangle':sum(v['rectangle_detected'] for v in r),
               'photos_activated':sum(v['activated_masks']>0 for v in r),'labels_changed':sum(v['selected_labels']!=v['baseline_labels'] for v in r),
               'volume_change_paired_95':np.quantile(d[boot].mean(1),[.025,.975]).tolist()}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'ledger':sha256(file),'scores':out,'diagnostics':conditions})
    print('Selections',Counter(v['rule'] for v in choice),flush=True)
    for arm in study.ARMS:
        print(arm,conditions[arm],[(k,out[k][arm]['both_names'],out[k][arm]['mape']) for k in out],flush=True)


if __name__=='__main__':
    run()
