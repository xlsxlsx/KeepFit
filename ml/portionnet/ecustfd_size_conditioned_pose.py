"""Test if a single-photo pose correction should depend on the estimated portion size."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import ecustfd_single_view_pose_calibration as pose
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


JOINT = pose.joint
OUT = JOINT.ROOT/'ecustfd-size-conditioned-pose-v1'
SERIES = JOINT.ROOT/'ecustfd-remaining-single-views-v1'
RULES = ('fixed', 'half-size', 'full-size')


def paired_curve(ids, estimate, view):
    pairs = []
    for d in np.unique(ids):
        rows = ids==d
        if np.unique(view[rows]).size==2:
            top = np.log(estimate[rows & view]).mean()
            side = np.log(estimate[rows & ~view]).mean()
            pairs.append(((top+side)/2,(top-side)/2))
    center, gap = np.asarray(pairs).T
    order = np.argsort(center)
    # Each bin describes a different observed size range with the same number of distinct foods.
    groups = np.array_split(order, 3)
    x = np.array([np.median(center[g]) for g in groups])
    y = np.array([np.median(gap[g]) for g in groups])
    fixed = float(np.clip(np.median(gap), -np.log(1.5), np.log(1.5)))
    return x, np.clip(y,-np.log(1.5),np.log(1.5)), fixed


def apply(curve, guess, p_top, rule):
    x, y, fixed = curve
    sign = 1-2*p_top
    neutral = np.log(guess)+sign*fixed
    alpha = {'fixed':0.,'half-size':.5,'full-size':1.}[rule]
    adjustment = fixed+alpha*(np.interp(neutral,x,y)-fixed)
    return guess*np.exp(sign*adjustment)


def evaluate(rows, curves):
    ids=np.array([r['id'] for r in rows])
    truth=np.array([float(r['y']) for r in rows])
    base=np.array([float(r['raw_ml']) for r in rows])
    prob=np.array([float(r['p_top']) for r in rows])
    values={arm:apply(curves,base,prob,arm) for arm in RULES}
    frozen=np.array([float(r['paired-full_ml']) for r in rows])
    np.testing.assert_allclose(values['fixed'],frozen,atol=1.e-5,rtol=0)
    return {a:pose.metrics(ids,values['fixed'],truth,p) for a,p in values.items()}, values


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    folds=read_json(JOINT.OUT/'training-lock.json')['folds']
    frozen=read_json(pose.OUT/'training-lock.json')
    atomic_json(OUT/'protocol.json',{'source':sha256(__file__),'parent':sha256(pose.OUT/'training-lock.json'),
        'options':RULES,'learning':'three equal-count bins of mean log predicted volume of matched training views, median signed log difference per bin',
        'estimation':'start with original fixed pose correction, estimate a size-dependent correction by interpolation in log space and clip to the endpoints',
        'selection':'first three old folds choose an improvement over fixed with at least two fold wins. Last old fold must independently improve. No external data for decisions.'})
    coin=read_json(JOINT.COIN/'training-lock.json')
    food=read_json(JOINT.FOOD/'training-lock.json')
    gate=read_json(JOINT.COIN/'readout-lock.json')['selected']
    rule=read_json(JOINT.OUT/'training-lock.json')['selected']
    old=JOINT.align(JOINT.load(JOINT.FOOD/'training-oof.csv',food['training-oof']),
                    JOINT.load(JOINT.COIN/'training-oof.csv',coin['ledger']),*gate)
    training=[dict(id=r['id'],photo=r['photo'],p=p,y=r['ml']) for r,p in zip(old,JOINT.joined(old,rule),strict=True)]
    data=pose.arrays(training,pose.image_features(pose.OLD))
    ids, guess, truth, view, features=data
    predictions={rule:np.full(len(ids),np.nan) for rule in RULES}
    for fold in folds:
        hold=np.isin(ids,fold)
        fit=~(hold|np.isin(ids,folds[-1]))
        classifier,_=pose.fit(pose.subset(data,fit))
        curve=paired_curve(ids[fit],guess[fit],view[fit])
        prob=classifier.predict_proba(features[hold])[:,1]
        for label in RULES:
            predictions[label][hold]=apply(curve,guess[hold],prob,label)
    fixed=predictions['fixed']
    evaluated={}
    pool=~np.isin(ids,folds[-1])
    for label,p in predictions.items():
        evaluated[label]={'cv':pose.metrics(ids[pool],fixed[pool],truth[pool],p[pool]),
            'folds':[pose.metrics(ids[m],fixed[m],truth[m],p[m]) for f in folds if (m:=np.isin(ids,f)).any()]}
    candidates=[l for l in RULES[1:] if evaluated[l]['cv']['gain_pp']>0
                and sum(f['gain_pp']>0 for f in evaluated[l]['folds'][:3])>=2]
    candidate=min(candidates,key=lambda a:evaluated[a]['cv']['mape'],default='fixed')
    selected=candidate if evaluated[candidate]['folds'][-1]['gain_pp']>0 else 'fixed'
    curve=paired_curve(ids,guess,view)
    np.testing.assert_allclose(curve[2],frozen['coefficients']['paired'][0],rtol=1.e-12)
    lock=OUT/'training-lock.json'
    atomic_json(lock,{'protocol':sha256(OUT/'protocol.json'),'chosen':selected,'pre_confirmation':candidate,
                      'log_center':curve[0].tolist(),'log_half_difference':curve[1].tolist(),'fixed':curve[2],
                      'scores':evaluated})
    prev=read_json(pose.OUT/'results.json')['scores']
    old40=JOINT.load(pose.OUT/'old40.csv',prev['old40']['ledger'])
    first=JOINT.load(pose.OUT/'both.csv',prev['both']['ledger'])
    new=JOINT.load(SERIES/'predictions.csv',read_json(SERIES/'results.json')['ledger'])
    def canonical(r):
        return {**r,'y':r['actual_ml'],'raw_ml':r['joint_ml'],'paired-full_ml':r['symmetric_ml']}
    last=[canonical(r) for r in new]
    table={}
    for group,rows in [('old40',old40),('first22',first),('last312',last),
                       ('last312_top',[r for r in last if r['view']=='T']),
                       ('last312_side',[r for r in last if r['view']=='S']),
                       ('last312_mooncake',[r for r in last if r['food']=='mooncake'])]:
        scores,values=evaluate(rows,curve)
        path=OUT/(group+'.csv')
        save_csv(path,[{'id':r['id'],'photo':r['photo'],'actual_ml':r['y'],
            **{arm:float(p[i]) for arm,p in values.items()}} for i,r in enumerate(rows)])
        table[group]={'ledger':sha256(path),'scores':scores}
    atomic_json(OUT/'results.json',{'training_lock':sha256(lock),'selected':selected,'external':table})
    print('Selected:',selected,'with half gaps',curve[1],flush=True)
    print([(g,{m:round(v['mape'],3) for m,v in val['scores'].items()}) for g,val in table.items()],flush=True)


if __name__=='__main__':
    run()
