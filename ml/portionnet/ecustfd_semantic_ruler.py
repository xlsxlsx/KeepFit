"""Estimate same-class portion variation after RGB-only recognition and optional learned landmark localization."""

from collections import Counter
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.linalg import solve
from sklearn.model_selection import StratifiedKFold
import torch

from . import ecustfd_real_angle_portions as dataset
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUTPUT = dataset.OUTPUT.parent/'ecustfd-semantic-ruler-v1'
GRID = 24
ARMS = ('typical-from-photo','learned-outline','learned-ruler','appearance-residual','blend-ruler-rgb')
ORACLE = 'annotated-ruler'


def encode(rows,source):
    cache=OUTPUT/'patches.npz'
    paths=[r['path'] for r in rows]
    evidence=OUTPUT/'features.json'
    if cache.is_file() and evidence.is_file() and read_json(evidence)['sha256']==sha256(cache):
        with np.load(cache) as data:
            np.testing.assert_array_equal(data['paths'],paths)
            return data['patches'].astype('f4'),data['boxes'],data['sizes']
    land=dataset.land
    assert sha256(land.weights.CHECKPOINT)==land.dino.HF_SHA
    device=torch.device('cuda')
    sys.path.append(str(Path('.cache/official-moge2/deps').resolve()))
    net=land.dino.load_model(land.weights.CHECKPOINT,land.weights.SOURCE,device,torch.bfloat16)
    mu=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    proj=np.random.default_rng(776).normal(size=(1024,80)).astype('f4')/32
    proj=torch.from_numpy(proj).to(device)
    vectors,boxes,sizes=[],[],[]
    with torch.inference_mode():
        for start in range(0,len(rows),10):
            images=[]
            for r in rows[start:start+10]:
                img=cv2.imdecode(np.frombuffer(source[r['path']],'u1'),cv2.IMREAD_COLOR)
                h,w=img.shape[:2]
                boxes.append(np.asarray([r['food'],r['coin']])/np.array([w,h,w,h]))
                sizes.append([w,h])
                images.append(cv2.resize(img,(GRID*14,GRID*14),interpolation=cv2.INTER_AREA)[:,:,::-1])
            batch=torch.as_tensor(np.stack(images),device=device).permute(0,3,1,2)
            state=net.forward_features(((batch.float()/255-mu)/sd).bfloat16())
            vectors.append((state['x_norm_patchtokens'].float()@proj).cpu().numpy().astype('f2'))
    patches=np.concatenate(vectors)
    size=np.asarray(sizes)
    box=np.asarray(boxes)
    np.savez_compressed(cache,paths=paths,patches=patches,sizes=size,boxes=box)
    atomic_json(evidence,{'sha256':sha256(cache),'model':land.dino.HF_SHA,'grid':GRID,'source':sha256(__file__)})
    return patches.astype('f4'),box,size


def landmarks(patches,boxes):
    yy,xx=np.mgrid[:GRID,:GRID]
    pos=np.stack([(xx.ravel()+.5)/GRID,(yy.ravel()+.5)/GRID],axis=1)
    centered=2*pos-1
    coords=np.column_stack((np.ones(len(pos)),centered,centered**2,centered.prod(1))).astype('f4')
    x=np.concatenate((patches,np.broadcast_to(coords,(len(patches),*coords.shape))),axis=2)
    # Balanced normal equations for each specimen image. Pool only fit-image contributions in each split.
    features=x.shape[-1]
    gram=np.zeros((len(x),2,features,features),dtype='f4')
    signal=np.zeros((len(x),2,features),dtype='f4')
    for i,raw in enumerate(x):
        for t,(x0,y0,x1,y1) in enumerate(boxes[i]):
            center=np.array([(x0+x1)/2,(y0+y1)/2])
            half=np.maximum(np.array([x1-x0,y1-y0])/2,.5/GRID)
            r=abs((pos-center)/half)
            positive=(r**2).sum(1)<.80
            if not np.any(positive):
                positive[np.argmin((r**2).sum(1))]=True
            negative=r.max(1)>1.1
            posx,negx=raw[positive],raw[negative]
            gram[i,t]=posx.T@posx/len(posx)+negx.T@negx/len(negx)
            signal[i,t]=posx.mean(0)-negx.mean(0)
    return x,gram,signal


def detect(bank,f,rows):
    x,gram,signal=bank
    means=gram[f].mean(0).astype(float)
    weights=np.stack([solve(a+.16*np.eye(len(a)),b,assume_a='pos') for a,b in zip(means,signal[f].mean(0))],axis=1)
    heatmaps=(x[rows]@weights.astype('f4')).reshape(-1,GRID,GRID,2)
    boxes=np.zeros((len(rows),2,4))
    for i,heat in enumerate(heatmaps):
        for t in (0,1):
            score=np.ascontiguousarray(heat[:,:,t])
            # Select connected high-response region, using only the current RGB photograph.
            cut=max(.02,float(score.max())*.30)
            mask=np.asarray(score>cut,dtype='u1')
            n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
            if n>1:
                energy=np.bincount(labels.ravel(),weights=np.maximum(score.ravel(),0.)**2,minlength=n)
                best=1+int(energy[1:].argmax())
                a,b,w,h=stats[best,:4]
            else:
                b,a=np.unravel_index(score.argmax(),score.shape)
                w=h=1
            boxes[i,t]=np.asarray([a,b,a+w,b+h])/GRID
    return boxes


def iou(a,b):
    lo=np.maximum(a[...,:2],b[...,:2])
    hi=np.minimum(a[...,2:],b[...,2:])
    inter=(hi-lo).clip(min=0).prod(-1)
    return inter/((a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter).clip(1.e-10)


def geometry(boxes,sizes):
    food=(boxes[:,0,2:]-boxes[:,0,:2])*sizes
    coin=(boxes[:,1,2:]-boxes[:,1,:2])*sizes
    px=coin.max(1)
    # Two food axes in millimeters versus their apparent size as a fraction of the frame.
    return {'learned-ruler':np.log(np.sort(25*food/px[:,None],axis=1).clip(.1)),
            'learned-outline':np.log(np.sort(food/np.sqrt(sizes.prod(1))[:,None],axis=1).clip(.001))}


def recognizer(x,fit,hold,classes):
    query=x[hold]
    samples=x[fit].reshape(-1,6,x.shape[-1])
    sim=(query@ samples.reshape(-1,x.shape[-1]).T)/2
    by_food=sim.reshape(len(query),len(samples),6).max(2)
    # One vote per original food specimen. Three nearest examples per class limit class-count bias.
    categories=np.unique(classes[fit])
    s=np.stack([np.sort(by_food[:,classes[fit][::6]==c],axis=1)[:,-3:].mean(1) for c in categories],axis=1)
    return categories[s.argmax(1)]


def portion_correction(z,base,residual,classes,fi,query_classes):
    centered=z[fi].copy()
    centers={}
    for c in np.unique(classes[fi]):
        m=classes[fi]==c
        centers[c]=np.median(centered[m],axis=0)
        centered[m]-=centers[c]
    # Regularized two-axis elasticity shared across classes. Anchor at the class median to avoid cross-class size bias.
    cov=centered.T@centered
    ridge=.5*len(centered)*np.eye(centered.shape[-1])
    beta=solve(cov+ridge,centered.T@residual,assume_a='pos')
    test=z[len(fi):]-np.stack([centers[c] for c in query_classes])
    return base*np.exp((test@beta).clip(-.55,.55))


def predict(x,bank,boxes,sizes,classes,y,fit_objects,held_objects):
    def photos(objects):
        return (np.asarray(objects)[:,None]*6+np.arange(6)).ravel()
    fit,held=photos(fit_objects),photos(held_objects)
    all_ids=np.r_[fit,held]
    pred_class=recognizer(x,fit,held,classes)
    medians={c:np.median(y[fit][classes[fit]==c],axis=0) for c in np.unique(classes[fit])}
    center=np.stack([medians[c] for c in pred_class])
    resid=np.log(y[fit]/np.stack([medians[c] for c in classes[fit]]))
    out={'typical-from-photo':center}
    out['appearance-residual']=center*np.exp(dataset.regress(x,fit,held,resid,6*.45).clip(-.55,.55))
    detected=detect(bank,fit,all_ids)
    measures=geometry(detected,sizes[all_ids])
    measures[ORACLE]=geometry(boxes[all_ids],sizes[all_ids])['learned-ruler']
    for method,z in measures.items():
        out[method]=portion_correction(z,center,resid,classes[all_ids],np.arange(len(fit)),pred_class)
    out['blend-ruler-rgb']=np.sqrt(out['learned-ruler']*out['appearance-residual'])
    return out,pred_class,iou(detected[len(fit):],boxes[held])


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    prev=read_json(dataset.OUTPUT/'results.json')
    assert sha256(dataset.OUTPUT/'predictions.csv')==prev['ledger']
    assert sha256(dataset.OUTPUT/'protocol.json')==prev['protocol']
    protocol=read_json(dataset.OUTPUT/'protocol.json')
    rows,original,commit=dataset.package()
    assert [r['path'] for r in rows]==protocol['frames']
    with (dataset.OUTPUT/'predictions.csv').open(encoding='utf-8',newline='') as f:
        old=list(csv.DictReader(f))
    y=np.array([[r['volume_ml'],r['mass_g']] for r in rows])
    np.testing.assert_array_equal(y,[[float(r['actual_ml']),float(r['actual_g'])] for r in old])
    np.testing.assert_array_equal([r['path'] for r in rows],[r['photo'] for r in old])
    base=np.array([[float(r['six_ml']),float(r['six_g'])] for r in old])
    for arm,record in prev['results'].items():
        arr=np.array([[float(r[arm+'_ml']),float(r[arm+'_g'])] for r in old])
        error=abs(arr-y)
        np.testing.assert_allclose(error.mean(0),record['mae_ml_g'])
        np.testing.assert_allclose((100*error/y).mean(0),record['mape_pct'])
    classes=np.asarray([r['label'] for r in rows])
    with np.load(dataset.OUTPUT/'rgb-features.npz') as data:
        assert sha256(dataset.OUTPUT/'rgb-features.npz')==read_json(dataset.OUTPUT/'features.json')['sha256']
        np.testing.assert_array_equal(data['names'],protocol['frames'])
        x=data['visual'].astype(float)
    cv2.setNumThreads(1)
    patches,box,sizes=encode(rows,original)
    bank=landmarks(patches,box)
    del original,patches
    predictions={a:np.zeros_like(y) for a in (*ARMS,ORACLE,'selected')}
    detected_class=np.full(len(y),'',dtype='<U40')
    overlaps=np.zeros((len(y),2))
    selections=[]
    for fold,(fit,hold) in enumerate(protocol['folds']):
        fit,hold=np.array(fit),np.array(hold)
        assert not set(fit)&set(hold)
        losses={a:[] for a in ARMS}
        for inner_train,inner_val in StratifiedKFold(4,shuffle=True,random_state=778+fold).split(fit,classes[6*fit]):
            p,_,_=predict(x,bank,box,sizes,classes,y,fit[inner_train],fit[inner_val])
            test=(6*fit[inner_val,None]+np.arange(6)).ravel()
            scale=y[6*fit[inner_train]].mean(0)
            for a in ARMS:
                losses[a].append(abs(p[a]-y[test]).mean(0)/scale)
        # Choose only on the inner held specimens. Treat mass and volume as separate endpoints.
        choices=[min(ARMS,key=lambda a:np.mean(losses[a],axis=0)[t]) for t in (0,1)]
        selections.append({'held_fold':fold,'choices':choices,'inner_loss':{a:np.mean(v,axis=0).tolist() for a,v in losses.items()}})
        p,c,i=predict(x,bank,box,sizes,classes,y,fit,hold)
        q=(6*hold[:,None]+np.arange(6)).ravel()
        for k,v in p.items():
            predictions[k][q]=v
        predictions['selected'][q]=np.column_stack([p[k][:,t] for t,k in enumerate(choices)])
        detected_class[q],overlaps[q]=c,i
    dest=OUTPUT/'held-predictions.csv'
    save_csv(dest,[{'specimen':r['id'],'photo':r['path'],'label':r['label'],'predicted_class':str(detected_class[i]),
        'food_iou':float(overlaps[i,0]),'coin_iou':float(overlaps[i,1]),'true_ml':y[i,0],'true_g':y[i,1],
        **{k+'_'+u:float(v[i,t]) for k,v in predictions.items() for t,u in enumerate(('ml','g'))}} for i,r in enumerate(rows)])
    draws=np.random.default_rng(610).integers(len(y)//6,size=(15000,len(y)//6))
    results={}
    high=np.zeros(len(y),bool)
    for fit,held in protocol['folds']:
        idx=np.asarray(held)*6
        high[(idx[:,None]+np.arange(6)).ravel()]=np.repeat(y[idx,0]>=np.quantile(y[np.asarray(fit)*6,0],.75),6)
    for a,p in {'six-rgb':base,**predictions}.items():
        er=abs(p-y)
        d=(er-abs(base-y)).reshape(-1,6,2).mean(1)
        pv=p.reshape(-1,3,2,2)
        results[a]={'mae_ml_g':er.mean(0).tolist(),'mape_pct':(100*er/y).mean(0).tolist(),'wape_pct':(100*er.sum(0)/y.sum(0)).tolist(),
            'top_side_drift_ml_g':abs(pv[:,:,0]-pv[:,:,1]).mean((0,1)).tolist(),'mae_big':er[high].mean(0).tolist(),
            'mae_others':er[~high].mean(0).tolist(),'mae_change_ci95':np.quantile(d[draws].mean(1),[.025,.975],axis=0).tolist(),
            'improved_tied_worse_volume_specimens':[int((d[:,0]<-1.e-8).sum()),int((abs(d[:,0])<=1.e-8).sum()),int((d[:,0]>1.e-8).sum())],
            'within_twenty_volume_photos':int((er[:,0]<=.2*y[:,0]).sum()),
            'by_class':{c:er[classes==c].mean(0).tolist() for c in np.unique(classes)}}
    atomic_json(OUTPUT/'results.json',{'source':sha256(__file__),'official':commit,'parent_protocol':prev['protocol'],
        'original_ledger_verified':prev['ledger'],'ledger':sha256(dest),'specimens':len(y)//6,'photos':len(y),'high_specimens':int(high.sum()//6),
        'category_recognition':float((detected_class==classes).mean()),'localization_iou50':(overlaps>=.5).mean(0).tolist(),
        'selection':selections,'results':results})
    print('Recognition, detection',float((detected_class==classes).mean()),(overlaps>=.5).mean(0),flush=True)
    print({a:(v['mae_ml_g'],v['mape_pct']) for a,v in results.items()},flush=True)


if __name__=='__main__':
    run()
