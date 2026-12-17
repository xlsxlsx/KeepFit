"""Check the adjacent-instance rescue on singly measured foods held out of its whole training gallery."""

from collections import Counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_adjacent_rescue as study
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv

crop,oc=study.crop,study.oc
OUT=study.OUT/'single'


def run():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    train,first,pixels,_=crop.source.load(fold_pool=True)
    data=read_json(crop.parts.OUTPUT/'results.json')['setups']['global-exclusion']['protocols'][0]
    train_ids=set(data['fit_ids'])
    fit=np.array([i for i,r in enumerate(train) if r['id'] in train_ids])
    unused={}
    for row in train:
        if row['id'] not in train_ids: unused.setdefault(row['id'],row)
    assert len(unused)==40 and len(train_ids)==94 and not set(unused)&train_ids
    gate_model,gate,_,gate_info=study.completion.train()
    assert set(gate_info['eligible_train_ids'])==train_ids
    stats,training,pos,(neg,neg_ids),_=study.native(train,first,pixels)
    detector=crop.parts.fit_detector(stats,train,fit)
    threshold=study.cutoff(fit,train,pos,neg,neg_ids)
    rule=read_json(crop.objects.OUTPUT/'results.json')['setups']['global-exclusion']['locks'][0]['rule']
    variants=[];images={}
    for row in unused.values():
        original=cv2.imdecode(np.frombuffer(pixels[row['path']],'u1'),cv2.IMREAD_COLOR)
        strip,back,_=oc.place(row['food'],[row['coin']],original.shape[:2],.40)
        for label,rect in [('original',None),('food40',strip),('background40',back)]:
            im=original.copy()
            if rect is not None:
                a,b,r,t=rect
                im[b:t,a:r]=oc.PAPER
            path=label+'/'+row['path']
            images[path]=cv2.imencode('.png',im,[cv2.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()
            variants.append({'id':row['id'],'label':row['label'],'path':path,'condition':label,'food':[0,0,1,1],'coin':[0,0,1,1]})
    features=OUT/'features';features.mkdir(exist_ok=True)
    with patch.object(oc.patches,'OUTPUT',features):
        raw,_,_=oc.patches.encode(variants,images)
    x=crop.parts.unit(raw)
    with patch.object(crop.objects,'OUTPUT',OUT):
        masks=crop.objects.bank(variants,images)
    keys={};records=[]
    for j,row in enumerate(variants):
        im=cv2.imdecode(np.frombuffer(images[row['path']],'u1'),cv2.IMREAD_COLOR)
        rect=study.completion.flat_rectangle(im)
        heat=crop.parts.score_map(x[j],detector)
        initial=crop.objects.choose(crop.objects.candidates(masks[j],heat,detector[0]),rule)
        options=[]
        if rect is not None and gate_model.predict_proba(study.completion.sides(im,rect)[0][None,:])[0,1]>=gate:
            for _,mask,name in study.contact_candidates(im,rect,masks[j],initial,heat):
                key=crop.packed(j,mask)
                keys[key]=(j,mask);options.append(key)
        records.append({'id':row['id'],'condition':row['condition'],'photo':row['path'],'baseline_count':max(1,len(initial)),'options':options})
    folder=OUT/'crops';folder.mkdir(exist_ok=True)
    with patch.object(crop,'OUTPUT',folder):
        descriptors=crop.encode(keys,variants,images) if keys else np.zeros((0,*pos.shape[1:]),'f4')
    photo=study.similarities(descriptors,pos).mean(1)
    background=study.similarities(descriptors,neg).mean(1)
    ix={k:i for i,k in enumerate(keys)}
    for r in records:
        candidates=[ix[k] for k in r.pop('options')]
        margin=max((photo[i,fit].max()-background[i,np.isin(neg_ids,fit)].max() for i in candidates),default=None)
        r['candidate_count']=len(candidates)
        r['add']=int(margin is not None and margin>threshold)
        r['after_count']=r['baseline_count']+r['add']
    path=OUT/'predictions.csv';save_csv(path,records)
    summary={}
    for cond in ('original','food40','background40'):
        samples=[r for r in records if r['condition']==cond]
        summary[cond]={'n':len(samples),'added':sum(r['add'] for r in samples),'count_correct_old':sum(r['baseline_count']==1 for r in samples),
                       'count_correct_new':sum(r['after_count']==1 for r in samples),'any_candidate':sum(r['candidate_count']>0 for r in samples)}
    atomic_json(OUT/'results.json',{'ledger':sha256(path),'source':sha256(__file__),'locked_rescue':sha256(study.OUT/'training-lock.json'),
          'held_ids':sorted(unused),'training_ids':sorted(train_ids),'held_classes':dict(Counter(r['label'] for r in unused.values())),
          'crop_threshold':threshold,'gate':gate,'scores':summary})
    print('Independent single plate negatives',summary,flush=True)


if __name__=='__main__':
    run()
