"""Confirm the frozen symmetric single-image viewpoint correction on real frame number two."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from scipy.special import expit

from . import ecustfd_opposite_view_readout as previous
from . import ecustfd_single_view_pose_calibration as pose
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


joint, ext = previous.joint, previous.ext
OUT=joint.ROOT/'ecustfd-second-frame-confirmation-v1'
RAW=previous.RAW.parent/'second-single-views'


def lock():
    commit, members=ext.release.author_release(ext.release.AUDIT)
    first=read_json(previous.OUT/'protocol.json')
    assert commit==first['commit']
    plan=[]
    previous_blobs={r['jpeg_git_blob'] for r in first['views']}
    for r in first['views']:
        stem=r['id']+r['view']+'(2)'
        img='JPEGImages/'+stem+'.JPG'
        xml='Annotations/'+stem+'.xml'
        digest=members[img]['sha']
        assert digest not in previous_blobs
        plan.append(dict(id=r['id'],view=r['view'],path=img,xml=xml,jpeg_git_blob=digest,
                         xml_git_blob=members[xml]['sha'],which='second'))
    assert len({r['jpeg_git_blob'] for r in plan})==len(plan)==22
    assert len({r['id'] for r in plan})==11
    original=read_json(pose.OUT/'training-lock.json')
    assert original['choice']['paired-full']==['paired',1.]
    assert original['coefficients']['paired_training_sets']==82
    rules={'joint':['raw',0.],'symmetric':original['choice']['paired-full'],'supervised':original['choice']['confirmed']}
    recipe={'commit':commit,'views':plan,'design':'Only replace frame 1 with real frame 2 of exactly the same food and view. No replacements, optional markers, exclusions, or test-time view fusion.',
            'primary':'symmetric, equally weighted by specimen. Prespecified secondary: top and side, and supervised prior rule.',
            'models':rules,'edge_gate':first['edge_gate'],'selected':first['selected'],
            'previous_view_plan':sha256(previous.OUT/'protocol.json'),'joint_lock':first['joint_lock'],
            'pose_lock':sha256(pose.OUT/'training-lock.json'),'pose_source':sha256(pose.__file__),
            'parent_inference':sha256(previous.__file__),'source':sha256(__file__)}
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        assert recipe==read_json(OUT/'protocol.json')
    else:
        atomic_json(OUT/'protocol.json',recipe)
    return recipe,members


def training_classifier():
    outline=read_json(joint.FOOD/'training-lock.json')
    edge=read_json(joint.COIN/'training-lock.json')
    gate=read_json(joint.COIN/'readout-lock.json')['selected']
    rule=read_json(joint.OUT/'training-lock.json')['selected']
    old=joint.align(joint.load(joint.FOOD/'training-oof.csv',outline['training-oof']),
                    joint.load(joint.COIN/'training-oof.csv',edge['ledger']),*gate)
    rows=[dict(id=r['id'],photo=r['photo'],p=p,y=r['ml']) for r,p in zip(old,joint.joined(old,rule),strict=True)]
    data=pose.arrays(rows,pose.image_features(pose.OLD))
    model,coeff=pose.fit(data)
    assert len(set(data[0]))==94
    original=read_json(pose.OUT/'training-lock.json')
    for k in ('raw','paired','by-view','global'):
        np.testing.assert_allclose(coeff[k],original['coefficients'][k],atol=1e-12)
    scale,regression=model.steps[0][1],model.steps[1][1]
    frozen={'mean':scale.mean_,'scale':scale.scale_,'coef':regression.coef_[0],'bias':regression.intercept_}
    proof=OUT/'pose-classifier.npz'
    if proof.exists():
        with np.load(proof) as saved:
            for k,v in frozen.items():
                np.testing.assert_allclose(v,saved[k],atol=1e-8,rtol=1e-8)
    else:
        np.savez(proof,**frozen)
    return coeff,proof


def execute(plan):
    coeff,proof=training_classifier()
    with patch.object(previous,'OUT',OUT),patch.object(ext,'IMAGES',RAW):
        raw=previous.predict(plan)
    feat=pose.image_features(OUT)
    x=np.stack([feat[r['photo']] for r in raw])
    with np.load(proof) as frozen:
        confidence=expit(((x-frozen['mean'])/frozen['scale'])@frozen['coef']+frozen['bias'])
    source={r['photo']:r for r in raw}
    blind=[]
    for r,prob in zip(raw,confidence,strict=True):
        rec={'id':r['id'],'photo':r['photo'],'p_top':float(prob)}
        for name,(which,w) in plan['models'].items():
            a,b=coeff[which]
            rec[name+'_ml']=float(r['joint']*np.exp(w*((1-prob)*a+prob*b)))
        blind.append(rec)
    assert all(rec['joint_ml']==source[rec['photo']]['joint'] for rec in blind)
    save_csv(OUT/'blind-predictions.csv',blind)
    truths=ext.release.labels((ext.release.AUDIT/'ecustfd-density.xls').read_bytes())
    scored=[]
    for r,s in zip(blind,plan['views'],strict=True):
        assert r['id']==s['id'] and r['photo']==s['path']
        xml=(RAW/s['xml']).read_bytes()
        assert ext.release.git_hash(xml)==s['xml_git_blob']
        _,_,items=ext.release.boxes(xml)
        food,=[v for v in items if v['name'] not in ext.release.COINS]
        measured,=truths[r['id']]
        assert food['name']==measured['food_class']
        scored.append({**r,'view':s['view'],'food':food['name'],'actual_ml':measured['volume_ml']})
    save_csv(OUT/'predictions.csv',scored)
    return scored,proof


def metrics(rows):
    ids=sorted({r['id'] for r in rows})
    m={}
    picked=np.random.default_rng(512289).integers(len(ids),size=(30000,len(ids)))
    for a in ('joint','symmetric','supervised'):
        errors=np.array([np.mean([100*abs(r[a+'_ml']/r['actual_ml']-1) for r in rows if r['id']==d]) for d in ids])
        if a=='joint':
            base=errors
        gain=base-errors
        m[a]={'mape':float(errors.mean()),'ci95':np.quantile(errors[picked].mean(1),[.025,.975]).tolist(),
              'gain_points':float(gain.mean()),'gain_ci95':np.quantile(gain[picked].mean(1),[.025,.975]).tolist(),
              'within20':sum(abs(r[a+'_ml']/r['actual_ml']-1)<=.2 for r in rows),
              'win_tie_loss':[int((gain>1e-6).sum()),int((abs(gain)<=1e-6).sum()),int((gain< -1e-6).sum())]}
    return {'foods':len(ids),'photos':len(rows),'arms':m}


def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fetch',action='store_true')
    ap.add_argument('--lock-only',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    plan,members=lock()
    if args.lock_only:
        return
    if args.fetch:
        with patch.object(ext,'IMAGES',RAW):
            ext.fetch(plan['views'],plan['commit'],members)
    scored,proof=execute(plan)
    groups={'all':scored}
    for field in ('food','view'):
        for v in sorted({r[field] for r in scored}):
            groups[v]=[r for r in scored if r[field]==v]
    scores={k:metrics(v) for k,v in groups.items()}
    atomic_json(OUT/'results.json',{'protocol':sha256(OUT/'protocol.json'),'classifier':sha256(proof),
        'blind_ledger':sha256(OUT/'blind-predictions.csv'),'ledger':sha256(OUT/'predictions.csv'),
        'correct_camera':sum((r['p_top']>=.5)==(r['view']=='T') for r in scored),'scores':scores})
    print({k:[round(v['arms'][a]['mape'],3) for a in ('joint','symmetric','supervised')] for k,v in scores.items()},flush=True)


if __name__=='__main__':
    run()
