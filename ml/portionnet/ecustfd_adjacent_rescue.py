"""Use single-image evidence beside an opaque rectangle to recover a missed food instance."""

from collections import Counter
import csv
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_occlusion_completion as completion
from . import ecustfd_controlled_occlusion as oc
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv

crop,size=oc.crop,oc.size
OUT=Path('research/portionnet/ecustfd-adjacent-rescue-v1')
GRID=crop.GRID


def rows(path):
    with path.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))


def native(train,first,pixels):
    x,boxes=crop.load_features(crop.parts.OUTPUT,train+first)
    stats=crop.parts.training_stats(x[:len(train)],boxes[:len(train)])
    masks=crop.mask_bank(crop.objects.OUTPUT,train+first,pixels)
    trainroi=[crop.training_mask(boxes[i,0],masks[i]) for i in range(len(train))]
    keys={}
    for i,roi in enumerate(trainroi):
        # Train negative prototypes on true nonfood regions, including the small scale marker.
        neg=[crop.parts.core(boxes[i,1])]
        for mask,q in sorted(masks[i],key=lambda p:-p[1]):
            if (mask&roi).sum()>max(1,.025*mask.sum()) or mask.sum()<6: continue
            if all((mask&o).sum()<.6*min(mask.sum(),o.sum()) for o in neg):
                neg.append(mask)
            if len(neg)>=3: break
        # Ensure a background prototype even in a perfectly clean frame.
        if len(neg)==1:
            area=np.zeros((GRID,GRID),bool);area[:5,:5]=True
            if not (area.ravel()&roi).any(): neg.append(area.ravel())
        for z,m in enumerate(neg):
            keys[f'{i}/{z}']=(i,m)
    folder=OUT/'nonfood'
    folder.mkdir(exist_ok=True)
    with patch.object(crop,'OUTPUT',folder):
        negatives=crop.encode(keys,train,pixels)
    neg_ids=np.array([j for j,m in keys.values()])
    path=crop.OUTPUT/'crop-features.npz'
    assert sha256(path)==read_json(path.with_name('crop-features.json'))['sha256']
    with np.load(path) as z:
        np.testing.assert_array_equal(z['keys'][:len(train)],[crop.packed(i,m) for i,m in enumerate(trainroi)])
        pos=z['features'][:len(train)].astype('f4')
    return stats,trainroi,pos,negative_bank(negatives,neg_ids),x


def negative_bank(neg,ids):
    return neg,ids


def similarities(query,reference):
    return np.stack([query[:,s]@reference[:,s].T for s in (0,1)],axis=1)


def cutoff(fit,train,pos,neg,neg_ids):
    if not len(neg): raise ValueError('No non-food references')
    ix=np.flatnonzero(np.isin(neg_ids,fit))
    positive=similarities(neg[ix],pos[fit]).mean(1)
    negative=similarities(neg[ix],neg[ix]).mean(1)
    owners=np.array([r['id'] for r in train])
    signs=[]
    for i,n in enumerate(ix):
        owner=owners[neg_ids[n]]
        signs.append(positive[i,owners[fit]!=owner].max()-negative[i,owners[neg_ids[ix]]!=owner].max())
    return float(max(0,np.quantile(signs,.975)))


def compose_baseline(variants,folder,prefix):
    with np.load(folder/'features'/'patches.npz') as f:
        ix={p:i for i,p in enumerate(f['paths'])}
        keys=[prefix+r['path'] for r in variants]
        positions=[ix[k] for k in keys]
        x=crop.parts.unit(f['patches'][positions].astype('f4'))
    bank=read_json(folder/'rgb-proposals.json')
    assert [bank['plan']['names'][i] for i in positions]==keys
    return x,[crop.objects.unpack(bank['masks'][i]) for i in positions]


def contact_candidates(img,rect,bank,kept,heat):
    if not kept: return []
    h,w=img.shape[:2]
    a,b,r,t=rect
    full=np.zeros((h,w),'u1');full[b:t,a:r]=1
    paper=cv2.resize(full.astype('f4'),(GRID,GRID),interpolation=cv2.INTER_AREA)
    width=max(3,round(.20*(r-a)))
    side=np.zeros_like(full);side[b:t,max(0,a-width):a]=1;side[b:t,r:min(w,r+width)]=1
    ring=cv2.resize(side.astype('f4'),(GRID,GRID),interpolation=cv2.INTER_AREA)>.06
    near=cv2.dilate(ring.astype('u1'),np.ones((3,3),'u1'))>0
    kept_mask=np.logical_or.reduce([m for _,m in kept]).reshape(GRID,GRID)
    grain=cv2.resize(img.astype('f4'),(GRID,GRID),interpolation=cv2.INTER_AREA)
    # At each exposed vertical edge take pixels that look unlike the paper's outside corner background.
    edges=[]
    for col in (max(0,a-1),min(w-1,r)):
        sides=img[b:t,col].astype('f4')
        ends=img[np.clip([b-3,t+3],0,h-1),col].astype('f4')
        contrast=np.abs(sides-np.linspace(ends[0],ends[1],len(sides))).mean(1)
        if len(sides)<3: continue
        stripe=range(0,len(sides),max(1,len(sides)//5))
        for y in stripe:
            j=min(GRID-1,(y+b)*GRID//h);i=min(GRID-1,col*GRID//w)
            if contrast[y]<13 or kept_mask[j,i]: continue
            target=sides[y]
            distance=np.abs(grain-target).mean(2)
            mask=(distance<36)&(~kept_mask)&(paper<.45)
            count,labels=cv2.connectedComponents(mask.astype('u1'),connectivity=8)
            sl=labels[max(0,j-1):min(GRID,j+2),max(0,i-1):min(GRID,i+2)]
            for z in np.unique(sl[sl>0]):
                edges.append((labels==z,.72,'color-edge'))
    # A connected foreground heat response provides an alternative when full masks were suppressed by the paper.
    food=heat[:,2:].max(1)-heat[:,:2].max(1)
    area=(food.reshape(GRID,GRID)>0)&(~kept_mask)&(paper<.45)
    _,components=cv2.connectedComponents(area.astype('u1'),connectivity=8)
    edges.extend((components==g,.76,'food-patches') for g in np.unique(components[near&area]))
    parts=[(mask.reshape(GRID,GRID),q,'SAM') for mask,q in bank]+edges
    options={}
    kept_ring=cv2.dilate(kept_mask.astype('u1'),np.ones((3,3),'u1'))>0
    for m,quality,source in parts:
        mask=m&(paper<.50)
        n=int(mask.sum())
        if not 5<=n<=.36*GRID**2 or (kept_ring&mask).sum()>.23*n: continue
        if (near&mask).sum()<2 or (ring&mask).sum()==0: continue
        if (m & (paper>=.5)).sum()>.55*m.sum(): continue
        purity=float((food[mask.ravel()]>0).mean())
        if purity<.10: continue
        cx,cy=np.argwhere(mask).mean(0)
        if abs(cx-(b+t)*GRID/(2*h))>max(3,(t-b)*GRID/h): continue
        rank=quality*np.sqrt(n)*(.3+purity)
        flat=mask.ravel()
        key=np.packbits(flat).tobytes()
        if key not in options or rank>options[key][0]:
            options[key]=rank,flat,source
    final=[]
    for rank,mask,s in sorted(options.values(),key=lambda q:-q[0]):
        if all((mask&m).sum() < .77*min(mask.sum(),m.sum()) for _,m,_ in final):
            final.append((rank,mask,s))
        if len(final)==3: break
    return final


def scores(records,phase):
    methods=('baseline','rescued')
    output={}
    for cond in sorted({r['condition'] for r in records}):
        part=[r for r in records if r['condition']==cond]
        ids=np.array([r['id'] for r in part]);truth=np.array([[r['actual_ml'],r['actual_g']] for r in part])
        vals={}
        for method in methods:
            v=np.array([[r[method+'_ml'],r[method+'_g']] for r in part])
            e=100*abs(v-truth)/truth
            vals[method]=np.stack([e[ids==k].mean(0) for k in sorted(set(ids))])
            labels=[a[method].split('|') for a in part]
            output.setdefault(cond,{})[method]={'per_dish_mape_ml_g':vals[method].mean(0).tolist(),
               'correct_count':sum(len(j)==len(a['expected'].split('|')) for j,a in zip(labels,part)),
               'both_names':sum(Counter(j)==Counter(a['expected'].split('|')) for j,a in zip(labels,part)),
               'within20':(e<=20).sum(0).tolist()}
        d=vals['rescued']-vals['baseline']
        draws=np.random.default_rng(1784).integers(len(d),size=(12000,len(d)))
        output[cond].update(photos=len(part),additions=sum(bool(a['extra']) for a in part),
           added_to_missing=sum(bool(a['extra']) and len(a['baseline'].split('|'))<len(a['expected'].split('|')) for a in part),
           paired_mape_ci95=np.quantile(d[draws].mean(1),[.025,.975],axis=0).T.tolist())
    return output


def run():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    train,first,pixels,_=crop.source.load(fold_pool=True)
    rest,more,_=crop.repeat.extra(first)
    stats,training,pos,(neg,neg_ids),_=native(train,first,pixels)
    model,gate,_,_=completion.train()
    partslock=read_json(crop.parts.OUTPUT/'results.json')['setups']['per-dish-exclusion']['protocols']
    masklock=read_json(crop.objects.OUTPUT/'results.json')['setups']['per-dish-exclusion']['locks']
    sizelock=read_json(size.OUTPUT/'training-lock.json')['choices']['per-dish-exclusion']
    fits={}
    rules={}
    for pr,ma,si in zip(partslock,masklock,sizelock,strict=True):
        fit=np.array(crop.objects.eligible(train,set(pr['fit_ids'])))
        threshold=cutoff(fit,train,pos,neg,neg_ids)
        for scene in pr['scenes']:
            fits[scene]=fit,crop.parts.fit_detector(stats,train,fit),ma['rule'],si,threshold
            rules[scene]=threshold
    lock=OUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'global_contact_gate':gate,'fold_crop_thresholds':rules,
            'masks':'untouched native segmentation plus rejected SAM, color-connected and food-patch regions adjacent to paper',
            'training_calibration':'97.5 percentile of nonfood crop margins over background/coin examples from different single training objects',
            'held_quantities_referenced_for_rules':0,'crop_margin_floor':0,'max_addition_per_image':1})
    results={}
    for phase,held,source,folder,prefix in [('first',first,pixels,oc.OUTPUT,''),('repeat',rest,more,completion.OUTPUT/'repeat','untreated/')]:
        variants,images,_=oc.treatments(held,source)
        if phase=='repeat': variants=[r for r in variants if not r['condition'].endswith('20')]
        baselines={(r['photo'],r['condition']):r for r in rows(completion.OUTPUT/(phase+'-predictions.csv')) if r['repair']=='untreated'}
        x,masks=compose_baseline(variants,folder,prefix)
        keymap={}; bank=[]
        for j,row in enumerate(variants):
            fit,detector,rule,_,_=fits[row['id']]
            img=cv2.imdecode(np.frombuffer(images[row['path']],'u1'),cv2.IMREAD_COLOR)
            rect=completion.flat_rectangle(img)
            opts=[]
            if rect is not None:
                f,_=completion.sides(img,rect)
                if model.predict_proba(f[None,:])[0,1]>=gate:
                    heat=crop.parts.score_map(x[j],detector)
                    kept=crop.objects.choose(crop.objects.candidates(masks[j],heat,detector[0]),rule)
                    for rank,mask,source_name in contact_candidates(img,rect,masks[j],kept,heat):
                        k=crop.packed(j,mask)
                        keymap[k]=(j,mask)
                        opts.append((k,source_name))
            bank.append(opts)
        print(phase,'distinct candidate crops',len(keymap),flush=True)
        dest=OUT/phase;dest.mkdir(exist_ok=True)
        with patch.object(crop,'OUTPUT',dest):
            features=crop.encode(keymap,variants,images) if keymap else np.zeros((0,*pos.shape[1:]),'f4')
        p_sim=similarities(features,pos); n_sim=similarities(features,neg).mean(1)
        keyidx={k:i for i,k in enumerate(keymap)}
        train_shape=np.stack([size.geometry(m) for m in training])
        query_shape=np.array([size.geometry(m) for _,m in keymap.values()])
        app=(1-p_sim.mean(1)).clip(0)/.12
        geom=abs(query_shape.reshape(-1,1,3)-train_shape).mean(2)/.18
        dist=app,geom,.5*(app+geom)
        records=[]
        for j,row in enumerate(variants):
            base=baselines[(row['photo'],row['condition'])]
            fit,detector,rule,locked,threshold=fits[row['id']]
            opts=bank[j]; add='';origin='';q=np.array([float(base['prediction_ml']),float(base['prediction_g'])]);inc=np.zeros(2)
            margins=[]
            for k,s in opts:
                i=keyidx[k]
                cats,v=crop.vote(p_sim,train,fit,[i]);means=v.mean(1)[0]
                margin=p_sim[i].mean(0)[fit].max()-n_sim[i,np.isin(neg_ids,fit)].max()
                margins.append((margin,means.max(),i,str(cats[means.argmax()]),s))
            if margins:
                margin,_,i,c,s=max(margins)
                if margin>threshold:
                    add,origin=c,s
                    amounts=size.alternatives(i,c,size.gallery(train,fit),dist)
                    for t,(branch,weight) in enumerate(locked['size_rule_ml_g']):
                        v=amounts['baseline'][t]
                        inc[t]=v+weight*(amounts[branch][t]-v)
            records.append({'id':row['id'],'photo':row['photo'],'condition':row['condition'],'view':row['angle'],
                 'expected':base['expected'],'actual_ml':float(base['actual_ml']),'actual_g':float(base['actual_g']),
                 'baseline':base['guessed'],'rescued':base['guessed']+('|'+add if add else ''),'extra':add,'source':origin,
                 'scored_proposals':len(opts),'best_margin':max((v[0] for v in margins),default=None),
                 'baseline_ml':q[0],'baseline_g':q[1],'rescued_ml':q[0]+inc[0],'rescued_g':q[1]+inc[1]})
        file=OUT/(phase+'-predictions.csv');save_csv(file,records)
        results[phase]={'ledger':sha256(file),'scores':scores(records,phase)}
        atomic_json(OUT/'results.json',{'lock':sha256(lock),'phases':results})
        print(phase,{k:(d['additions'],d['rescued']['correct_count'],d['rescued']['per_dish_mape_ml_g'][0]) for k,d in results[phase]['scores'].items()},flush=True)


if __name__=='__main__':
    run()
