"""Test how much of a partly covered food a single image can reconstruct."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold

from . import ecustfd_completion_replay as replay
from . import ecustfd_controlled_occlusion as oc
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv

OUTPUT=Path('research/portionnet/ecustfd-occlusion-completion-v1')
METHODS=('visible','boundary','ellipse','diffusion','blend')


def flat_rectangle(image):
    # An axis-aligned, single-color surface can have any RGB color. No color is supplied by the renderer.
    same=np.zeros(image.shape[:2],'u1')
    same[1:,1:]=np.all(image[1:,1:]==image[:-1,1:],axis=-1)&np.all(image[1:,1:]==image[1:,:-1],axis=-1)
    n,lab,stats,_=cv2.connectedComponentsWithStats(same,connectivity=4)
    for j in np.argsort(stats[1:,4])[::-1]+1:
        x,y,w,h,count=map(int,stats[j])
        if count<150:
            break
        if min(w,h)<5 or max(w,h)>max(image.shape[:2])*.92 or count<.95*w*h:
            continue
        a,b=max(0,x-1),max(0,y-1)
        r,t=x+w,y+h
        box=image[b:t,a:r]
        middle=box[len(box)//2,box.shape[1]//2]
        if np.all(box==middle,axis=2).mean()>=.986:
            return (a,b,r,t)
    return None


def sides(image,rect):
    a,b,r,t=rect
    w,h=r-a,t-b
    strips=[]
    delta=max(3,round(.1*w))
    py=np.arange(b,t)
    for start,direction in [(a-1,-1),(r,1)]:
        xx=np.clip(start+direction*np.arange(delta),0,image.shape[1]-1)
        side=image[py[:,None],xx].astype('f4')
        ends=image[np.clip([b-3,t+2],0,image.shape[0]-1)[:,None],xx].mean(1)
        # Score how different, textured and colorful the exposed side looks relative to its two ends.
        reference=np.linspace(ends[0],ends[1],h)
        profile=side.mean(1)
        contrast=abs(profile-reference).mean(1)
        texture=np.abs(np.diff(profile,axis=0)).mean(1)
        color=profile.max(1)-profile.min(1)
        f=np.r_[np.quantile(contrast,[.25,.5,.75]),np.quantile(texture,[.5,.85]),np.quantile(color,[.25,.5,.75]),
                np.std(profile,axis=0).mean()]
        strips.append((profile,f))
    left,right=strips
    difference=abs(left[0]-right[0]).mean(1)
    features=np.r_[np.minimum(left[1],right[1]),np.maximum(left[1],right[1]),np.quantile(difference,[.2,.5,.8,1.])]
    score=lambda part: part[1][1]+1.2*part[1][4]+.24*part[1][6]
    reflected=score(left)>score(right)
    return features,reflected


def repairs(image,rect,flipped):
    a,b,r,t=rect
    w,h=r-a,t-b
    im=image[:,::-1] if flipped else image
    if flipped:
        a,r=im.shape[1]-r,im.shape[1]-a
    yy=np.arange(b,t)[:,None]
    xx=np.arange(w)[None,:]
    row=np.arange(h)
    source_columns=np.clip(r+np.arange(max(8,4*w))[None,:],0,im.shape[1]-1)
    bgcols=np.clip(a-1-np.arange(min(6,w))[None,:],0,im.shape[1]-1)
    bg=im[yy,bgcols].mean(1,keepdims=True)
    scan=im[yy,source_columns].astype('f4')
    dist=abs(scan-bg).mean(2)
    initial=np.median(dist[:,:min(5,w)],axis=1)
    close=dist<np.maximum(14.,.45*initial[:,None])
    smooth=cv2.blur(close.astype('f4'),(7,5))>.7
    right=np.where(smooth.any(1),smooth.argmax(1),np.minimum(scan.shape[1]-1,np.full(h,round(1.9*w))))
    right=cv2.medianBlur(np.float32(right)[:,None],5)[:,0]
    # Start with a background texture copied from the other side, then complete the distinct exposed silhouette.
    background=im[yy,np.clip(a-1-xx[:,::-1],0,im.shape[1]-1)].copy()
    mirrored=im[yy,np.clip(r+w-1-xx,0,im.shape[1]-1)]
    u=(row+.5)/h
    extent=np.sqrt(np.maximum(0.,1-(2*u-1)**2))
    reach=w*(1-.94*extent)
    object_like=(initial>16)&(right>=3)
    inside=object_like[:,None]&(xx>=reach[:,None])
    axiscols=np.rint(r+right[:,None]-(xx-reach[:,None])).astype(int)
    reflected=im[yy,np.clip(axiscols,r,im.shape[1]-1)]
    ellipse=np.where(inside[:,:,None],reflected,background)
    # Conventional texture diffusion gives a control without an explicit shape.
    region_w=max(12,w//2)
    y0=max(0,b-region_w)
    y1=min(im.shape[0],t+region_w)
    x0=max(0,a-region_w)
    x1=min(im.shape[1],r+region_w)
    roi=np.ascontiguousarray(im[y0:y1,x0:x1])
    ratio=min(1.,230/max(roi.shape[:2]))
    small=cv2.resize(roi,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    mask=np.zeros(roi.shape[:2],'u1')
    mask[b-y0:t-y0,a-x0:r-x0]=1
    smallmask=cv2.resize(mask,(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)
    smallmask=cv2.dilate(smallmask,np.ones((3,3),'u1'))
    smoothed=cv2.inpaint(small,smallmask,3,cv2.INPAINT_TELEA)
    diffusion=cv2.resize(smoothed,(roi.shape[1],roi.shape[0]))[b-y0:t-y0,a-x0:r-x0]
    blend=np.rint(.5*ellipse+.5*diffusion).astype('u1')
    options=[im[b:t,a:r],mirrored,ellipse,diffusion,blend]
    return [v[:,::-1] if flipped else v for v in options]


def classifier():
    return ExtraTreesClassifier(n_estimators=90,max_features=.8,min_samples_leaf=4,random_state=249,n_jobs=2)


def train():
    gallery,_,images,_=oc.crop.source.load()
    rng=np.random.default_rng(2004)
    x,y,error,groups=[],[],[],[]
    used=set()
    for row in gallery:
        if row['id'] in used:
            continue
        used.add(row['id'])
        im=cv2.imdecode(np.frombuffer(images[row['path']],'u1'),cv2.IMREAD_COLOR)
        x0,y0,x1,y1=row['food']
        for fraction in (.20,.40):
            food,bg,_=oc.place(row['food'],[row['coin']],im.shape[:2],fraction)
            width=food[2]-food[0]
            if rng.random()<.5:
                food=[x1-width,y0,x1,y1]
            for target,box in ((True,food),(False,bg)):
                a,b,r,t=box
                photo=im.copy()
                photo[b:t,a:r]=rng.integers(35,226,size=(1,1,3))
                detected=flat_rectangle(photo)
                if detected is None:
                    continue
                desc,flipped=sides(photo,detected)
                a,b,r,t=detected
                truth=im[b:t,a:r].astype('f4')
                options=repairs(photo,detected,flipped)
                x.append(desc)
                y.append(target)
                groups.append(row['id'])
                error.append([abs(candidate.astype('f4')-truth).mean() for candidate in options])
    x,y,error,groups=np.array(x),np.array(y),np.array(error),np.array(groups)
    oof=np.zeros(len(y))
    for f,h in GroupKFold(5).split(x,y,groups):
        model=classifier().fit(x[f],y[f])
        oof[h]=model.predict_proba(x[h])[:,1]
    thresholds=(.35,.5,.65,.8)
    rates=[np.mean(oof[y]<v)+1.5*np.mean(oof[~y]>=v) for v in thresholds]
    cut=thresholds[int(np.argmin(rates))]
    candidate_error=error[y].mean(0)
    winner=int(np.argmin(candidate_error))
    report={'inputs':'features measured only on the outside of the automatically detected rectangle','food_specimens':len(used),
       'successfully_detected_examples':len(y),'seen_training_photos':len(used),'eligible_train_ids':sorted(used),
       'pixel_mae_food':dict(zip(METHODS,candidate_error.astype(float))),'choice':METHODS[winner],'gate':cut,
       'held_train_food_rate':float(np.mean(oof[y]>=cut)),'held_train_background_rate':float(np.mean(oof[~y]>=cut)),
       'training_color_generation':'independent random RGB for each rectangle, each channel 35 through 225'}
    return classifier().fit(x,y),cut,winner,report


def evaluate_images(group,source_rows,source_images,model,cut,winner):
    interventions,pixels,plan=oc.treatments(source_rows,source_images)
    lookup={r['path']:r for r in source_rows}
    unique={}
    encoded={}
    variants=[]
    aliases=[]
    for row in interventions:
        if group=='repeat' and row['condition'].endswith('20'):
            continue
        original=row['path']
        bgr=cv2.imdecode(np.frombuffer(pixels[original],'u1'),cv2.IMREAD_COLOR)
        rect=flat_rectangle(bgr)
        prob=0.
        options=None
        if rect is not None:
            descriptors,direction=sides(bgr,rect)
            prob=float(model.predict_proba(descriptors[None,:])[0,1])
            options=repairs(bgr,rect,direction)
        # Reuse features only for exactly identical decoded pixels from the same physical dish.
        for method in (('untreated','selected','ellipse','always') if group=='first' else ('untreated','selected')):
            apply=options is not None and method!='untreated' and (prob>=cut or method=='always')
            if apply:
                a,b,r,t=rect
                picture=bgr.copy()
                index=2 if method=='ellipse' else winner
                picture[b:t,a:r]=options[index]
                ok,raw=cv2.imencode('.png',picture,[cv2.IMWRITE_PNG_COMPRESSION,1])
                assert ok
                payload=raw.tobytes()
            else:
                payload=pixels[original]
            digest=oc.crop.source.release.git_hash(payload)
            key=(row['id'],digest)
            if key not in unique:
                name=method+'/'+original
                unique[key]=name
                encoded[name]=payload
                variants.append({'id':row['id'],'path':name,'food':[0,0,1,1],'coin':[0,0,1,1]})
            truth=lookup[row['photo']]['items']
            aliases.append({'id':row['id'],'photo':row['photo'],'angle':row['angle'],'condition':row['condition'],
                   'repair':method,'rectangle_detected':rect is not None,'food_probability':prob,'repair_applied':apply,
                   'actual_ml':sum(i['volume_ml'] for i in truth),'actual_g':sum(i['mass_g'] for i in truth),
                   'expected':'|'.join(i['label'] for i in truth),'key':unique[key]})
    print(group,'RGB inputs',len(variants),flush=True)
    forecasts=replay.predict(variants,encoded,OUTPUT/group)
    for row in aliases:
        row.update(forecasts[row.pop('key')])
    return aliases


def metrics(rows):
    ids=np.array([r['id'] for r in rows])
    actual=np.array([[r['actual_ml'],r['actual_g']] for r in rows])
    pred=np.array([[r['prediction_ml'],r['prediction_g']] for r in rows])
    error=100*abs(pred-actual)/actual
    macro=np.stack([error[ids==k].mean(0) for k in sorted(set(ids))])
    return macro,{'photos':len(rows),'dishes':len(macro),'mape_ml_g':macro.mean(0).tolist(),
            'within20':(error<=20).sum(0).tolist(),'correct_count':sum(r['guessed'].count('|')==1 for r in rows),
            'both_names':sum(Counter(r['guessed'].split('|'))==Counter(r['expected'].split('|')) for r in rows),
            'repair_applied':sum(r['repair_applied'] for r in rows),'paper_found':sum(r['rectangle_detected'] for r in rows)}


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    model,cut,winner,training=train()
    training.update(source=sha256(__file__),portion_model=sha256(oc.size.OUTPUT/'training-lock.json'),replay=sha256(replay.__file__))
    atomic_json(OUTPUT/'training-lock.json',training)
    print('Locked',training['choice'],cut,training['pixel_mae_food'],flush=True)
    _,first,pixels,_=oc.crop.source.load(fold_pool=True)
    other,more,_=oc.crop.repeat.extra(first)
    results={}
    for phase,rows,source in [('first',first,pixels),('repeat',other,more)]:
        ledger=evaluate_images(phase,rows,source,model,cut,winner)
        path=OUTPUT/(phase+'-predictions.csv')
        save_csv(path,ledger)
        info={}
        for arm in sorted({r['condition'] for r in ledger}):
            part=[r for r in ledger if r['condition']==arm]
            ref,_=metrics([r for r in part if r['repair']=='untreated'])
            info[arm]={}
            for method in sorted({r['repair'] for r in part}):
                scores,values=metrics([r for r in part if r['repair']==method])
                diff=scores-ref
                draws=np.random.default_rng(845).integers(len(diff),size=(25000,len(diff)))
                values['paired_delta_mape']=diff.mean(0).tolist()
                values['delta_ci95']=np.quantile(diff[draws].mean(1),[.025,.975],axis=0).T.tolist()
                info[arm][method]=values
            print(phase,arm,info[arm]['untreated']['mape_ml_g'],info[arm]['selected']['mape_ml_g'],flush=True)
        results[phase]={'ledger':sha256(path),'scores':info}
        atomic_json(OUTPUT/'results.json',{'lock':sha256(OUTPUT/'training-lock.json'),'phases':results})


if __name__=='__main__':
    run()
