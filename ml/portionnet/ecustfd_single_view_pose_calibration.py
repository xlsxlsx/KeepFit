"""Calibrate an existing single-photo volume estimator using an image-only view probability."""
import re
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import ecustfd_joint_outline_readout as joint
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUT=joint.ROOT/'ecustfd-single-view-pose-calibration-v1'
OLD=joint.ROOT/'ecustfd-two-food-sum-v1'
NEW=joint.ROOT/'ecustfd-opposite-view-readout-v1'
RULES=[('raw',0.)]+list(product(('global','by-view','paired'),(.25,.5,1.)))


def image_features(folder):
    path=folder/'features'/'patches.npz'
    lock=read_json(path.with_name('features.json'))
    assert lock['sha256']==sha256(path)
    with np.load(path) as data:
        p=data['patches'].astype('f4')
        n=len(p)
        z=p.reshape(n,2,12,2,12,-1).mean((2,4)).reshape(n,-1)
        return dict(zip(data['paths'].tolist(),z,strict=True))


def top(photo):
    return re.search(r'([ST])\([0-9]+\)\.jpg$',photo,flags=re.I).group(1).upper()=='T'


def arrays(rows, features):
    return (np.array([r['id'] for r in rows]),np.array([r['p'] for r in rows]),
            np.array([r['y'] for r in rows]),np.array([top(r['photo']) for r in rows]),
            np.stack([features[r['photo']] for r in rows]))


def subset(data, i):
    return tuple(v[i] for v in data)


def median_factor(ids, p, y):
    # Minimize specimen-balanced MAPE for one multiplicative change.
    _, index, counts=np.unique(ids,return_inverse=True,return_counts=True)
    weights=p/y/counts[index]
    log_ratio=np.log(y/p)
    ordered=np.argsort(log_ratio)
    loc=np.searchsorted(weights[ordered].cumsum(),.5*weights.sum())
    return float(np.clip(log_ratio[ordered[loc]],-np.log(1.5),np.log(1.5)))


def fit(data):
    ids,p,y,v,x=data
    _,index,counts=np.unique(ids,return_inverse=True,return_counts=True)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
    model.fit(x,v,logisticregression__sample_weight=1/counts[index])
    paired=[]
    for uid in np.unique(ids):
        a,b=np.log(p[(ids==uid)&v]),np.log(p[(ids==uid)&~v])
        if len(a) and len(b):
            paired.append(a.mean()-b.mean())
    shift=float(np.clip(np.median(paired)/2,-np.log(1.5),np.log(1.5)))
    return model,{'raw':[0.,0.],'global':[median_factor(ids,p,y)]*2,
                  'by-view':[median_factor(ids[v==label],p[v==label],y[v==label]) for label in (False,True)],
                  'paired':[shift,-shift],'paired_training_sets':len(paired)}


def infer(fitted, p, x, which, known_view=None):
    model,coeff=fitted
    probability=model.predict_proba(x)[:,1] if known_view is None else known_view.astype(float)
    key,weight=which
    a,b=coeff[key]
    return p*np.exp(weight*((1-probability)*a+probability*b)),probability


def metrics(ids,p,y,pred):
    by=np.stack([np.stack([100*abs(p[ids==d]/y[ids==d]-1),100*abs(pred[ids==d]/y[ids==d]-1)]).mean(1) for d in np.unique(ids)])
    diff=by[:,0]-by[:,1]
    picks=np.random.default_rng(51261).integers(len(by),size=(20000,len(by)))
    return {'foods':len(by),'photos':len(ids),'mape':float(by[:,1].mean()),'gain_pp':float(diff.mean()),
            'gain_ci':np.quantile(diff[picks].mean(1),[.025,.975]).tolist(),
            'win_tie_loss':[int((diff>1e-7).sum()),int((abs(diff)<=1e-7).sum()),int((diff< -1e-7).sum())]}


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    edge=read_json(joint.COIN/'training-lock.json')
    gate=read_json(joint.COIN/'readout-lock.json')['selected']
    outline=read_json(joint.FOOD/'training-lock.json')
    lock=read_json(joint.OUT/'training-lock.json')
    folds=lock['folds']
    assert folds==edge['folds'] and len(folds)==4
    atomic_json(OUT/'protocol.json',{'source':sha256(__file__),'base_rule':sha256(joint.OUT/'training-lock.json'),
        'choices':RULES,'split':'compare candidates by 3 fold specimen CV within first 3 original folds; keep fourth for confirmation; refit on 94 only after confirmation',
        'confirmation':'best pose rule from first 3 out-of-sample folds must beat raw in 2/3 and on the 4th; global comparator chosen separately',
        'pose':'fixed 2x2 average DINO patch features from single RGB; standardized linear logistic regression, C=.1; camera names only supervise training or evaluate accuracy',
        'paired':'subtract half the median top minus side log prediction gap estimated on matching training foods; preserves geometric average of two ideal opposite reads',
        'multipliers':'cap each full per-view factor at [2/3,1.5]; raw score, global or within-view MAPE-optimal constant and paired options'})
    rec=joint.align(joint.load(joint.FOOD/'training-oof.csv',outline['training-oof']),
                    joint.load(joint.COIN/'training-oof.csv',edge['ledger']),*gate)
    train_rows=[{'id':r['id'],'photo':r['photo'],'p':pr,'y':r['ml']} for r,pr in zip(rec,joint.joined(rec,lock['selected']),strict=True)]
    feat=image_features(OLD)
    data=arrays(train_rows,feat)
    ids,p,y,view,x=data
    t=~np.isin(ids,folds[-1])
    choices={k:np.zeros(len(ids)) for k in RULES}
    val_probability=np.zeros(len(ids))
    for i,group in enumerate(folds):
        q=np.isin(ids,group)
        f=t&~q
        fitted=fit(subset(data,f))
        for k in RULES:
            choices[k][q],val_probability[q]=infer(fitted,p[q],x[q],k)
    stats={}
    for k,pr in choices.items():
        ag=metrics(ids[t],p[t],y[t],pr[t])
        ag['fold_gain']=[metrics(ids[q],p[q],y[q],pr[q])['gain_pp'] for group in folds for q in [np.isin(ids,group)]]
        stats[k]=ag
    def choose(allowed):
        eligible=[k for k in allowed if stats[k]['gain_pp']>0 and sum(s>0 for s in stats[k]['fold_gain'][:3])>=2]
        return min(eligible,key=lambda k:stats[k]['mape'],default=('raw',0.))
    cand=choose([k for k in RULES if k[0] in ('by-view','paired')])
    glob=choose([k for k in RULES if k[0]=='global'])
    selected=cand if stats[cand]['fold_gain'][-1]>0 else ('raw',0.)
    fitted=fit(data)
    model_options={'raw':('raw',0.),'global':glob,'pose-candidate':cand,'confirmed':selected,
                   'paired-full':('paired',1.),'true-view-diagnostic':cand}
    train_lock=OUT/'training-lock.json'
    atomic_json(train_lock,{'protocol':sha256(OUT/'protocol.json'),'fit_objects':sorted(set(ids)),
            'selection_cv_objects':int(len(set(ids[t]))),'confirmation_objects':int(len(set(ids[~t]))),
            'choice':model_options,'coefficients':fitted[1],
            'pose_accuracy_train_cv':float(np.mean((val_probability>=.5)==view)),
            'cv':[{'rule':k,'stats':v} for k,v in stats.items()]})
    external=read_json(joint.OUT/'results.json')['scores']['old40']
    files=joint.load(joint.OUT/'old40-predictions.csv',external['ledger'])
    old_rows=[{'id':r['id'],'photo':r['photo'],'p':float(r['locked_prediction_ml']),'y':float(r['ml'])} for r in files]
    new_results=read_json(NEW/'results.json')
    fresh=joint.load(NEW/'predictions.csv',new_results['ledger'])
    new_rows=[{'id':r['id'],'photo':r['photo'],'p':float(r['joint']),'y':float(r['true_ml']),'which':r['which']} for r in fresh]
    features_external=image_features(NEW)
    grouped={'old40':(old_rows,feat),'initial':([r for r in new_rows if r['which']=='initial'],features_external),
             'opposite':([r for r in new_rows if r['which']=='opposite'],features_external),'both':(new_rows,features_external)}
    scores={}
    for name,(rows,features) in grouped.items():
        i,b,truth,v,f=arrays(rows,features)
        assert not set(i)&set(ids)
        out=[r.copy() for r in rows]
        scores[name]={}
        for m,k in model_options.items():
            pr,prob=infer(fitted,b,f,k,v if m=='true-view-diagnostic' else None)
            score=metrics(i,b,truth,pr)
            scores[name][m]=score
            for row,pred,probability in zip(out,pr,prob,strict=True):
                row[m+'_ml']=pred
                if m=='confirmed':
                    row['p_top']=probability
        scores[name]['correct_view']=sum(bool(r['p_top']>=.5)==bool(vj) for r,vj in zip(out,v,strict=True))
        path=OUT/(name+'.csv')
        save_csv(path,out)
        scores[name]['ledger']=sha256(path)
    atomic_json(OUT/'results.json',{'lock':sha256(train_lock),'scores':scores})
    print(model_options,'fit',fitted[1],[(g,s['correct_view'], {k:round(s[k]['mape'],3) for k in model_options}) for g,s in scores.items()])


if __name__=='__main__':
    run()
