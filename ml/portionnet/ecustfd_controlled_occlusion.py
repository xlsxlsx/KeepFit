"""Apply controlled opaque rectangles to mixed-food photographs and replay the locked complete RGB model."""

from collections import Counter
import csv
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_intact_crop_recognition as crop
from . import ecustfd_intact_item_size as size
from . import ecustfd_semantic_ruler as patches
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv

OUTPUT=Path('research/portionnet/ecustfd-controlled-occlusion-v1')
ARMS=('original','background20','food20','background40','food40')
PAPER=184


def rect_area(box):
    x,y,r,b=box
    return (r-x)*(b-y)


def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def place(box,others,shape,level):
    x,y,right,bottom=box
    w=max(1,round((right-x)*level))
    h=bottom-y
    edges=[[x,y,x+w,bottom],[right-w,y,right,bottom]]
    strip=min(edges,key=lambda b:sum(overlap(b,o) for o in others))
    occupied=np.zeros(shape,'u1')
    for a,c,b,d in [box,*others]:
        occupied[c:d,a:b]=1
    integ=cv2.integral(occupied)
    hits=integ[h:,w:]-integ[h:,:-w]-integ[:-h,w:]+integ[:-h,:-w]
    yy,xx=np.where(hits==hits.min())
    # Match the background paper to the translated food paper as closely as the clear background permits.
    choice=np.argmin((xx-strip[0])**2+(yy-strip[1])**2)
    bx,by=int(xx[choice]),int(yy[choice])
    bg=[bx,by,bx+w,by+h]
    return strip,bg,int(hits[by,bx])


def treatments(held,pixels):
    _,files,_=crop.source.dataset.package()
    byarm={key:[] for key in ARMS}
    out,plan={},[]
    for row in held:
        name=row['path']
        bgr=cv2.imdecode(np.frombuffer(pixels[name],'u1'),cv2.IMREAD_COLOR)
        xml='Annotations/'+Path(name).stem+'.xml'
        w,h,bounds=crop.source.release.boxes(files[xml])
        assert (h,w)==bgr.shape[:2]
        food=sorted((b for b in bounds if b['name'] not in crop.source.release.COINS),key=lambda b:rect_area(b['bbox_xyxy']))
        coins=[b['bbox_xyxy'] for b in bounds if b['name'] in crop.source.release.COINS]
        assert len(food)==2
        target=food[0]['bbox_xyxy']
        other=food[1]['bbox_xyxy']
        for arm in ARMS:
            img=bgr.copy()
            rect=None
            contamination=None
            if arm!='original':
                level=int(arm[-2:])/100
                strip,bg,contamination=place(target,[other,*coins],img.shape[:2],level)
                rect=strip if arm.startswith('food') else bg
                a,c,b,d=rect
                img[c:d,a:b]=PAPER
            key=arm+'/'+name
            ok,payload=cv2.imencode('.png',img,[cv2.IMWRITE_PNG_COMPRESSION,1])
            assert ok
            out[key]=payload.tobytes()
            plan.append({'photo':name,'condition':arm,'target_name':food[0]['name'],'target_box':target,'rect':rect,
                'paper_fraction_target_box':overlap(rect,target)/rect_area(target) if rect is not None else 0.,
                'other_food_pixels':overlap(rect,other) if rect is not None else 0,
                'coin_pixels':sum(overlap(rect,s) for s in coins) if rect is not None else 0,
                'missing_coin_box':not bool(coins),'image_sha':crop.source.release.git_hash(out[key])})
            byarm[arm].append({'id':row['id'],'path':key,'condition':arm,'photo':name,'angle':row['angle'],
                    'food':[0,0,1,1],'coin':[0,0,1,1]})
    return [r for arm in ARMS for r in byarm[arm]],out,plan


def summary(rows):
    out={}
    ids=sorted({r['id'] for r in rows})
    draws=np.random.default_rng(816).integers(len(ids),size=(25000,len(ids)))
    errors={}
    counts={}
    labels={}
    for arm in ARMS:
        part=sorted((r for r in rows if r['condition']==arm),key=lambda r:(r['id'],r['angle']))
        y=np.array([[r['volume_ml'],r['mass_g']] for r in part])
        p=np.array([[r['prediction_ml'],r['prediction_g']] for r in part])
        e=abs(p-y)
        pct=100*e/y
        flags=np.array([Counter(r['expected'].split('|'))==Counter(r['guessed'].split('|')) for r in part])
        count=np.array([r['guessed'].count('|')==1 for r in part])
        countraw=np.array([r['guessed'].count('|')+1 for r in part])
        errors[arm]=pct.reshape(len(ids),2,2).mean(1)
        counts[arm]=count.reshape(len(ids),2).mean(1)
        labels[arm]=flags.reshape(len(ids),2).mean(1)
        out[arm]={'photos':len(part),'correct_count':int(count.sum()),'higher_count':int((countraw>2).sum()),
            'lower_count':int((countraw<2).sum()),'both_names':int(flags.sum()),
            'target_recognized':sum(r['target'] in r['guessed'].split('|') for r in part),
            'mae_ml_g':e.mean(0).tolist(),'mape':pct.mean(0).tolist(),'within_20':(pct<=20).sum(0).tolist(),
            'top_side_mape':{v:pct[[r['angle']==v for r in part]].mean(0).tolist() for v in ('top','side')},
            'mape_ci95':np.quantile(errors[arm][draws].mean(1),[.025,.975],axis=0).T.tolist()}
    for arm in ARMS[1:]:
        for ref in set(['original','background'+arm[-2:]]):
            d=errors[arm]-errors[ref]
            rates={}
            for name,bank in [('both_names',labels),('correct_count',counts)]:
                v=bank[arm]-bank[ref]
                rates[name]={'difference_points':float(100*v.mean()),'ci95':(100*np.quantile(v[draws].mean(1),[.025,.975])).tolist()}
            out[arm]['vs_'+ref]={'mape_change':d.mean(0).tolist(),'paired_ci':np.quantile(d[draws].mean(1),[.025,.975],axis=0).T.tolist(),
                    'rate_change':rates}
    return out


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    train,held,pixels,_=crop.source.load(fold_pool=True)
    variants,images,plan=treatments(held,pixels)
    atomic_json(OUTPUT/'intervention.json',{'source':sha256(__file__),'input':sha256(size.OUTPUT/'results.json'),
             'paper_rgb':[PAPER]*3,'areas':'smaller annotated food box; move 20%/40% of width onto it, full height',
             'background':'same shape, nearest clear translated rectangle','inference_annotations':0,'photo_plan':plan})
    feat=OUTPUT/'features'
    feat.mkdir(exist_ok=True)
    with patch.object(patches,'OUTPUT',feat):
        x,_,_=patches.encode(variants,images)
    x=crop.parts.unit(x)
    with patch.object(crop.objects,'OUTPUT',OUTPUT):
        proposals=crop.objects.bank(variants,images)
    training_x,boxes=crop.load_features(crop.parts.OUTPUT,train+held)
    stats=crop.parts.training_stats(training_x[:len(train)],boxes[:len(train)])
    orig_masks=crop.mask_bank(crop.objects.OUTPUT,train+held,pixels)
    training=[crop.training_mask(boxes[i,0],orig_masks[i]) for i in range(len(train))]
    partlock=read_json(crop.parts.OUTPUT/'results.json')['setups']['per-dish-exclusion']['protocols']
    maskspec=read_json(crop.objects.OUTPUT/'results.json')['setups']['per-dish-exclusion']['locks']
    fitted=read_json(size.OUTPUT/'training-lock.json')['choices']['per-dish-exclusion']
    slots,keys=[],{}
    for cfg,masks,prev in zip(partlock,maskspec,fitted,strict=True):
        assert cfg['scenes']==masks['scenes']==prev['scenes']
        fit=crop.objects.eligible(train,set(cfg['fit_ids']))
        model=crop.parts.fit_detector(stats,train,fit)
        queries=[]
        for j,row in enumerate(variants):
            if row['id'] not in cfg['scenes']:
                continue
            heat=crop.parts.score_map(x[j],model)
            found=crop.objects.choose(crop.objects.candidates(proposals[j],heat,model[0]),masks['rule'])
            if found:
                items=[]
                for name,mask in found:
                    key=crop.packed(j,mask)
                    keys[key]=(j,mask)
                    items.append((name,key))
            else:
                items=[(crop.parts.regions(heat,model[0],cfg['rule'])[0][1],None)]
            queries.append((j,items))
        slots.append((fit,prev,queries))
    folder=OUTPUT/'crops'
    folder.mkdir(exist_ok=True)
    with patch.object(crop,'OUTPUT',folder):
        descriptors=crop.encode(keys,variants,images)
    previous=crop.OUTPUT/'crop-features.npz'
    assert sha256(previous)==read_json(crop.OUTPUT/'crop-features.json')['sha256']
    with np.load(previous) as db:
        np.testing.assert_array_equal(db['keys'][:len(train)],[crop.packed(i,m) for i,m in enumerate(training)])
        old=db['features'][:len(train)].astype('f4')
    sim=np.stack([descriptors[:,k] @ old[:,k].T for k in (0,1)],axis=1)
    app=(1-sim.mean(1)).clip(0)/.12
    shape=np.stack([size.geometry(mask) for j,mask in keys.values()])
    native=np.stack([size.geometry(mask) for mask in training])
    geom=abs(shape[:,None,:]-native[None,:,:]).mean(2)/.18
    dist=(app,geom,.5*(app+geom))
    index={k:j for j,k in enumerate(keys)}
    labels={r['path']:r['items'] for r in held}
    target={e['photo']:e['target_name'] for e in plan}
    result=[]
    for fit,lock,queries in slots:
        store=size.gallery(train,fit)
        for j,items in queries:
            r=variants[j]
            y=np.sum([[a['volume_ml'],a['mass_g']] for a in labels[r['photo']]],axis=0)
            names=[c for c,_ in items]
            ok=[i for i,(_,k) in enumerate(items) if k is not None]
            if ok:
                q=[index[items[i][1]] for i in ok]
                cats,v=crop.vote(sim,train,fit,q)
                rec=crop.named(cats,v,[names[i] for i in ok])[lock['recognition']]
                for i,c in zip(ok,rec,strict=True):
                    names[i]=str(c)
            possible=[size.alternatives(index[k] if k is not None else None,c,store,dist)
                      for c,(_,k) in zip(names,items,strict=True)]
            outcome=[]
            for t,(branch,fraction) in enumerate(lock['size_rule_ml_g']):
                center=sum(v['baseline'][t] for v in possible)
                outcome.append(center+fraction*(sum(v[branch][t] for v in possible)-center))
            result.append({'photo':r['photo'],'id':r['id'],'angle':r['angle'],'condition':r['condition'],
                'target':target[r['photo']],'expected':'|'.join(a['label'] for a in labels[r['photo']]),'guessed':'|'.join(names),
                'volume_ml':y[0],'mass_g':y[1],'prediction_ml':outcome[0],'prediction_g':outcome[1]})
    original_file=size.OUTPUT/'per-dish-exclusion-predictions.csv'
    assert sha256(original_file)==read_json(size.OUTPUT/'results.json')['setups']['per-dish-exclusion']['ledger']
    with original_file.open(encoding='utf8',newline='') as f:
        baseline={r['photo']:r for r in csv.DictReader(f)}
    diff=[]
    for r in result:
        if r['condition']=='original':
            b=baseline[r['photo']]
            assert r['guessed']==b['selected_labels']
            diff.append(np.abs([r['prediction_ml']-float(b['selected_ml']),r['prediction_g']-float(b['selected_g'])]))
    assert len(diff)==28 and np.max(diff)<.1
    ledger=OUTPUT/'predictions.csv'
    save_csv(ledger,result)
    scores=summary(result)
    atomic_json(OUTPUT/'results.json',{'intervention':sha256(OUTPUT/'intervention.json'),'ledger':sha256(ledger),
                    'source':sha256(__file__),'original_max_abs_replay_ml_g':np.max(diff,axis=0).tolist(),'scores':scores})
    print({k:(v['correct_count'],v['both_names'],v['mape']) for k,v in scores.items()},flush=True)


if __name__=='__main__':
    run()
