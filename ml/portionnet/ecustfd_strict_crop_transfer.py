"""Replay crop recognition and same-kind size estimation in original mixed-count blind folds."""

from collections import Counter
import csv
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_count_single_control as blind
from . import ecustfd_intact_crop_recognition as crop
from . import ecustfd_intact_item_size as size
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .ecustfd_crop_score import summarize

OUT=Path('research/portionnet/ecustfd-strict-crop-transfer-v1')
METHODS=('baseline','crop','crop-size')


def read_rows(file):
    with file.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def prepare():
    train,first,pixels,info=crop.source.load(fold_pool=True)
    repeat,extra,_=crop.repeat.extra(first)
    pixels.update(extra)
    rows=train+first+repeat
    old=read_json(blind.OUTPUT/'results.json')['setups']['blinded-counts']
    oldfile=blind.OUTPUT/'blinded-counts-predictions.csv'
    assert old['sha256']==sha256(oldfile)
    ledger={r['path']:r for r in read_rows(oldfile)}
    xa,boxes=crop.load_features(crop.parts.OUTPUT,train+first)
    xb,_=crop.load_features(crop.repeat.OUTPUT,repeat)
    x=np.concatenate((xa,xb))
    n=len(train)
    stats=crop.parts.training_stats(x[:n],boxes[:n])
    bank=crop.mask_bank(crop.objects.OUTPUT,train+first,pixels)+crop.mask_bank(crop.repeat.OUTPUT,repeat,pixels)
    training=[crop.training_mask(boxes[i,0],bank[i]) for i in range(n)]
    keys={crop.packed(i,m):(i,m) for i,m in enumerate(training)}
    folds=[]
    for entry in old['folds']:
        allowed=set(entry['train'])
        held=set(entry['val'])
        assert not allowed.intersection(held) and not allowed.intersection(info['excluded_singletons_global'])
        fit=crop.objects.eligible(train,allowed)
        assert {train[i]['id'] for i in fit}==allowed
        model=crop.parts.fit_detector(stats,train,fit)
        slots=[]
        for j,r in enumerate(rows):
            if r['id'] not in held:
                continue
            heat=crop.parts.score_map(x[j],model)
            found=crop.objects.choose(crop.objects.candidates(bank[j],heat,model[0]),entry['mask_rule'])
            if found:
                items=[]
                for name,mask in found:
                    key=crop.packed(j,mask)
                    keys[key]=(j,mask)
                    items.append((name,key))
            else:
                items=[(crop.parts.regions(heat,model[0],entry['patch_rule'])[0][1],None)]
            if j<n+len(first):
                orig=ledger[r['path']]
                assert orig['fold']==str(entry['fold'])
                assert len(found)==int(orig['raw_mask_count'])
                assert orig['intact_guess']=='|'.join(k for k,_ in items)
                np.testing.assert_allclose(sum(model[-1][k] for k,_ in items),[float(orig['intact_ml']),float(orig['intact_g'])])
            slots.append((j,items))
        folds.append((fit,slots,model))
    return rows,n,len(first),pixels,x,stats,training,keys,folds


def encode(keys,rows,pixels):
    checkpoint=crop.OUTPUT/'crop-features.npz'
    evidence=read_json(crop.OUTPUT/'crop-features.json')
    assert sha256(checkpoint)==evidence['sha256'] and sha256(crop.__file__)==evidence['source']
    with np.load(checkpoint) as data:
        lookup=dict(zip(data['keys'].tolist(),data['features'],strict=True))
    missing={key:v for key,v in keys.items() if key not in lookup}
    if missing:
        directory=OUT/'extra-crops'
        directory.mkdir(exist_ok=True)
        with patch.object(crop,'OUTPUT',directory):
            fresh=crop.encode(missing,rows,pixels)
        lookup.update(zip(missing,fresh,strict=True))
    return np.stack([lookup[k] for k in keys]).astype('f4'),len(missing)


def large_breakdown(records):
    summary={}
    for group in ('one','two','repeat'):
        selected=[r for r in records if r['sample']==group]
        total={r['id']:r['actual_ml'] for r in selected}
        cutoff=float(np.quantile(list(total.values()),.75))
        large=[r for r in selected if r['actual_ml']>=cutoff]
        scores=summarize(large,METHODS)
        summary[group]={'threshold_ml':cutoff,'models':{k:v['all']['all'] for k,v in scores.items()}}
    return summary


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows,n,first,pixels,x,stats,training,keys,folds=prepare()
    features,fresh=encode(keys,rows,pixels)
    print('Crops:',len(keys),'new',fresh,flush=True)
    index={k:j for j,k in enumerate(keys)}
    assert [index[crop.packed(i,m)] for i,m in enumerate(training)]==list(range(n))
    sim=np.stack([features[:,i] @ features[:n,i].T for i in (0,1)],axis=1)
    shape=np.array([size.geometry(m) for _,m in keys.values()])
    app=(1-sim.mean(1)).clip(0)/.12
    area=abs(shape[:,None,:]-shape[None,:n,:]).mean(2)/.18
    dist=(app,area,.5*(app+area))
    locks=[]
    for fit,_,_ in folds:
        recognize,scores=crop.select(sim,rows,fit,training,x,stats)
        rule,evidence=size.train_choice(rows,fit,training,x,stats,sim,dist,recognize)
        locks.append({'fit':sorted({rows[i]['id'] for i in fit}),'crop':recognize,'recognition_cv':scores,
                    'size':rule,'size_cv':evidence})
    lock=OUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'parents':[sha256(m.__file__) for m in (crop,size)],
        'parent_folds':sha256(blind.OUTPUT/'results.json'),'extra_crops':fresh,'reused_crops':len(keys)-fresh,
        'evaluation_labels_in_choice':0,'folds':locks})
    records=[]
    for idx,((fit,slots,model),cfg) in enumerate(zip(folds,locks,strict=True)):
        store=size.gallery(rows,fit)
        for j,items in slots:
            r=rows[j]
            names=[c for c,_ in items]
            recnames=names.copy()
            valid=[i for i,(_,k) in enumerate(items) if k is not None]
            if valid:
                queries=[index[items[i][1]] for i in valid]
                cats,scores=crop.vote(sim,rows,fit,queries)
                predicted=crop.named(cats,scores,[names[i] for i in valid])[cfg['crop']]
                for i,label in zip(valid,predicted,strict=True):
                    recnames[i]=str(label)
            amounts=[size.alternatives(index[k] if k is not None else None,name,store,dist)
                     for name,(_,k) in zip(recnames,items,strict=True)]
            before=sum(model[-1][c] for c in names)
            center=sum(a['baseline'] for a in amounts)
            final=[center[t]+fraction*(sum(a[method][t] for a in amounts)-center[t])
                            for t,(method,fraction) in enumerate(cfg['size'])]
            answer=r['items'] if 'items' in r else [r]
            labels=[a['label'] for a in answer]
            y=np.array([[a['volume_ml'],a['mass_g']] for a in answer]).sum(0)
            sample='one' if j<n else ('two' if j<n+first else 'repeat')
            record={'id':r['id'],'photo':r['path'],'view':r['angle'],'cohort':'first','sample':sample,'fold':idx,
                 'expected':'|'.join(labels),'both_known':all(k in store for k in labels),'actual_ml':y[0],'actual_g':y[1]}
            for tag,labels,p in zip(METHODS,(names,recnames,recnames),(before,center,final),strict=True):
                record.update({tag+'_labels':'|'.join(labels),tag+'_ml':float(p[0]),tag+'_g':float(p[1])})
            records.append(record)
    assert len(records)==len(rows)==len({r['photo'] for r in records})
    file=OUT/'predictions.csv'
    save_csv(file,records)
    result={}
    for group in ('one','two','repeat'):
        subset=[r for r in records if r['sample']==group]
        s=summarize(subset,METHODS)
        result[group]={k:v['all'] for k,v in s.items()}
        print(group,{m:(v['all']['mape_pct_equal_photo'],v['all']['mape_pct_equal_dish'],v['all']['all_names_correct']) for m,v in result[group].items()},flush=True)
    atomic_json(OUT/'results.json',{'lock':sha256(lock),'ledger':sha256(file),'groups':result,'large_volume':large_breakdown(records)})


if __name__=='__main__':
    run()
