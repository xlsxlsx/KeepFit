"""Pick a single acquisition direction on training specimens, then evaluate both views as paired alternatives."""

import csv
from collections import defaultdict
from pathlib import Path
import re
import numpy as np

from . import ecustfd_joint_outline_readout as joint
from .common import atomic_json, read_json, sha256


ROOT=joint.ROOT
OUT=ROOT/'ecustfd-one-view-protocol-v1'
ANGLE=re.compile(r'([st])\(\d+\)$',re.I)


def split(rows, photo_key, target_key, pred_key):
    objects=defaultdict(lambda:defaultdict(list))
    for r in rows:
        view=ANGLE.search(Path(r[photo_key]).stem)[1].upper()
        y,p=float(r[target_key]),float(r[pred_key])
        objects[r['id']][view].append((100*abs(p/y-1),p,y))
    return objects


def measure(objects):
    specimens=sorted(d for d,v in objects.items() if set(v)=={'T','S'})
    assert len(specimens)>=2
    for d in specimens:
        assert len({e[2] for v in objects[d].values() for e in v})==1
    both=np.stack([[np.mean(objects[d][v],axis=0) for v in ('T','S')] for d in specimens])
    errors=both[:,:,0]
    delta=errors[:,1]-errors[:,0]
    samples=np.random.default_rng(51284).integers(len(specimens),size=(30000,len(specimens)))
    result={'paired':len(specimens),'ids':specimens,'total_objects':len(objects),
            'excluded_missing_a_view':sorted(set(objects)-set(specimens)),
            'top_side_mape':errors.mean(0).tolist(),'ci95_mape':np.quantile(errors[samples].mean(1),[.025,.975],axis=0).T.tolist(),
            'balanced_single_view_mape':float(errors.mean()),'side_minus_top':float(delta.mean()),
            'side_minus_top_ci95':np.quantile(delta[samples].mean(1),[.025,.975]).tolist(),
            'top_wins_ties_side_wins':[int((delta>1.e-7).sum()),int((abs(delta)<=1.e-7).sum()),int((delta< -1.e-7).sum())],
            'median_top_side_prediction_gap_ml':float(np.median(abs(both[:,0,1]-both[:,1,1])))}
    return result


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    rule=read_json(joint.OUT/'training-lock.json')
    coin=read_json(joint.COIN/'training-lock.json')
    food=read_json(joint.FOOD/'training-lock.json')
    gate=read_json(joint.COIN/'readout-lock.json')['selected']
    train=joint.align(joint.load(joint.FOOD/'training-oof.csv',food['training-oof']),
                     joint.load(joint.COIN/'training-oof.csv',coin['ledger']),*gate)
    for r,v in zip(train,joint.joined(train,rule['selected']),strict=True):
        r['final']=v
    train_pairs=split(train,'photo','ml','final')
    by_fold=[]
    for held in coin['folds']:
        by_fold.append(measure({i:train_pairs[i] for i in held}))
    train_result=measure(train_pairs)
    scores=train_result['top_side_mape']
    top_better=sum(v['side_minus_top']>0 for v in by_fold)
    if scores[0]<scores[1] and top_better>=3:
        choice='T'
    elif scores[1]<scores[0] and top_better<=1:
        choice='S'
    else:
        choice=None
    lock=OUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'model':sha256(joint.OUT/'training-lock.json'),
                      'selection':'one fixed direction must improve over the other on average and in >=3/4 training folds, using only subjects with both real images',
                      'choice':choice,'training':train_result,'folds':by_fold})
    old=joint.load(joint.OUT/'old40-predictions.csv',read_json(joint.OUT/'results.json')['scores']['old40']['ledger'])
    paired_dir=ROOT/'ecustfd-opposite-view-readout-v1'
    confirmed=read_json(paired_dir/'results.json')
    new=joint.load(paired_dir/'predictions.csv',confirmed['ledger'])
    old_score=measure(split(old,'photo','ml','locked_prediction_ml'))
    new_score=measure(split(new,'photo','true_ml','joint'))
    np.testing.assert_allclose(new_score['top_side_mape'],[confirmed['scores'][v]['methods']['joint']['mape'] for v in ('T','S')])
    result={'training-lock':sha256(lock),'old40_paired':old_score,'new11_paired':new_score}
    atomic_json(OUT/'results.json',result)
    for group,stats in [('training',train_result),('old-held',old_score),('new-held',new_score)]:
        print(group,stats['paired'], stats['top_side_mape'],stats['side_minus_top_ci95'],stats['top_wins_ties_side_wins'],flush=True)
    print('Selection', choice,top_better,'training folds prefer top')


if __name__=='__main__':
    run()
