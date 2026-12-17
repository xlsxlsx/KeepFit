"""Detect new food types in a single unlabelled query and switch away from a same-class size prior."""

import csv
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor,cho_solve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


ROOT=Path('research/portionnet')
DATA=ROOT/'ecustfd-real-angle-portions-v1'
KNOWN=ROOT/'ecustfd-semantic-ruler-v1'
OUTPUT=ROOT/'ecustfd-open-set-portions-v1'
VIEWS=6


def read_data():
    checks=read_json(DATA/'results.json')
    verify=read_json(KNOWN/'results.json')
    assert sha256(DATA/'protocol.json')==checks['protocol']==verify['parent_protocol']
    assert sha256(DATA/'predictions.csv')==checks['ledger']==verify['original_ledger_verified']
    assert sha256(KNOWN/'held-predictions.csv')==verify['ledger']
    assert sha256(DATA/'rgb-features.npz')==read_json(DATA/'features.json')['sha256']
    with (KNOWN/'held-predictions.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    with np.load(DATA/'rgb-features.npz') as cache:
        np.testing.assert_array_equal([r['photo'] for r in rows],cache['names'])
        x=cache['visual'].astype(float)
    y=np.asarray([[float(r['true_ml']),float(r['true_g'])] for r in rows])
    groups=np.asarray([r['label'] for r in rows]).reshape(-1,VIEWS)
    names=np.asarray([r['specimen'] for r in rows]).reshape(-1,VIEWS)
    assert (names==names[:,:1]).all() and len(np.unique(names))==len(names)
    assert (groups==groups[:,:1]).all() and np.all(y.reshape(-1,VIEWS,2)==y[::VIEWS,None])
    return x,y,groups[:,0],names[:,0],rows


def split_gallery(ids,labels,seed):
    """Every object appears as an unseen and as a familiar query once in different fold galleries."""
    cats=np.unique(labels[ids])
    assigned=np.full(len(labels),'',dtype=labels.dtype)
    rng=np.random.default_rng(seed)
    for k in cats:
        members=rng.permutation(ids[labels[ids]==k])
        allowed=rng.permutation(cats[cats!=k])
        assigned[members]=np.resize(allowed,len(members))
    for k in cats:
        unseen=labels[ids]==k
        known=assigned[ids]==k
        assert not np.any(unseen&known)
        train=ids[~(unseen|known)]
        held=ids[unseen|known]
        assert k not in labels[train] and set(labels[train])==set(cats)-{k}
        yield k,train,held,labels[held]==k


def photos(ids):
    return (ids[:,None]*VIEWS+np.arange(VIEWS)).ravel()


def raw_confidence(sim,labels,train,query):
    """One reference vote per training specimen, with a training-only scale per class."""
    cats=np.unique(labels[train])
    fit_ph=photos(train)
    # A division by 2 averages the two normalized RGB descriptor blocks.
    def by_exemplar(ph):
        return sim[np.ix_(ph,fit_ph)].reshape(len(ph),len(train),VIEWS).max(2)
    self_sim=by_exemplar(fit_ph)
    self_sim[np.arange(len(fit_ph)),np.repeat(np.arange(len(train)),VIEWS)]=-np.inf
    hold_sim=by_exemplar(query)
    centered,distances=[],[]
    for k in cats:
        idx=np.flatnonzero(labels[train]==k)
        # Use the same number of different objects in training and at inference.
        count=max(1,min(3,len(idx)-1))
        a=np.sort(hold_sim[:,idx],axis=1)[:,-count:].mean(1)
        src=np.sort(self_sim[np.ix_(np.flatnonzero(labels[fit_ph//VIEWS]==k),idx)],axis=1)[:,-count:].mean(1)
        assert np.isfinite(src).all()
        centered.append((a-np.median(src))/max(.015,np.percentile(src,75)-np.percentile(src,25)))
        distances.append(a)
    scores=np.stack(distances,axis=1)
    best=scores.argmax(1)
    chosen=scores[np.arange(len(query)),best]
    margin=chosen-np.sort(scores,axis=1)[:,-2]
    density=np.stack(centered,axis=1)[np.arange(len(query)),best]
    confidence=np.column_stack((chosen,margin,density))
    return cats[best],confidence


def amounts(sim,y,labels,train,query,winners):
    fit=photos(train)
    known=sim[np.ix_(fit,fit)]*2.
    cross=sim[np.ix_(query,fit)]*2.
    cols=known.mean(0)
    k=known-cols[:,None]-cols[None,:]+cols.mean()
    q=cross-cols[None,:]-cross.mean(1,keepdims=True)+cols.mean()
    scale=np.diag(k).mean()
    k/=scale
    q/=scale
    k.flat[::len(k)+1]+=2.7
    classes=labels[train]
    medians={c:np.median(y[6*train[classes==c]],axis=0) for c in np.unique(classes)}
    prior=np.stack([medians[c] for c in winners])
    fit_medians=np.stack([medians[c] for c in np.repeat(classes,VIEWS)])
    target=np.column_stack((np.sqrt(y[fit]),np.log(y[fit]/fit_medians)))
    mean=target.mean(0)
    p=mean+q@cho_solve(cho_factor(k,check_finite=False),target-mean,check_finite=False)
    direct=p[:,:2].clip(min=0.)**2
    semantic=prior*np.exp(p[:,2:].clip(-.55,.55))
    return direct,semantic


def statistics(y,p,reference,groups,draw):
    err=abs(y-p)
    delta=err-abs(y-reference)
    unique=np.unique(groups)
    objects=np.stack([delta[groups==k].mean(0) for k in unique])
    # Use class clusters with specimen weighting; each specimen has six views per tested condition.
    total=np.stack([delta[groups==k].sum(0) for k in unique])
    sizes=np.array([(groups==k).sum() for k in unique])
    d=total[draw].sum(1)/sizes[draw].sum(1)[:,None]
    return {'mae_ml_g':err.mean(0).tolist(),'mape_pct':(100*err/y).mean(0).tolist(),
            'wape_pct':(100*err.sum(0)/y.sum(0)).tolist(),'within20_volume':int((err[:,0]/y[:,0]<=.20).sum()),
            'change_vs_forced_prior_ml_g':delta.mean(0).tolist(),'change_vs_prior_class_ci95':np.quantile(d,[.025,.975],axis=0).tolist(),
            'improved_classes_ml_g':(objects<0).sum(0).tolist()}


def run():
    x,y,classes,ids,rows=read_data()
    sim=x@x.T/2.
    outer=list(split_gallery(np.arange(len(ids)),classes,6127))
    OUTPUT.mkdir(exist_ok=True,parents=True)
    design=OUTPUT/'protocol.json'
    atomic_json(design,{'source':sha256(__file__),'features':sha256(DATA/'rgb-features.npz'),
        'parent_ledger':sha256(KNOWN/'held-predictions.csv'),'folds':[{'missing':k,'train':ids[f].tolist(),'queries':ids[h].tolist()}
        for k,f,h,_ in outer],'inference':'one current RGB; no query type or scale read',
        'inner':'within each outer training gallery, hide one type plus known specimens; equal class/status weights',
        'detector':'logistic regression C=0.3 on top similarity, margin and class-standardized similarity',
        'decision':'unseen probability >= 0.5 selects direct RGB, otherwise class-residual amounts'})
    data=[]
    for split,(unseen,train,hold,unknown) in enumerate(outer):
        bank=[]
        for wrong,fit,val,truth in split_gallery(train,classes,7491+split):
            prediction,features=raw_confidence(sim,classes,fit,photos(val))
            bank.extend(zip(features,np.repeat(truth,VIEWS),np.repeat(classes[val],VIEWS)))
        feats=np.stack([r[0] for r in bank])
        target=np.asarray([r[1] for r in bank],int)
        strata=np.asarray([str(t)+'/'+str(k) for _,t,k in bank])
        _,inv,counts=np.unique(strata,return_inverse=True,return_counts=True)
        w=1./counts[inv]
        w*=len(w)/w.sum()
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=400)).fit(feats,target,logisticregression__sample_weight=w)
        q=photos(hold)
        winners,confidence=raw_confidence(sim,classes,train,q)
        novelty=clf.predict_proba(confidence)[:,1]
        direct,semantic=amounts(sim,y,classes,train,q,winners)
        for j,k in enumerate(q):
            data.append({'index':k,'new':bool(unknown[j//VIEWS]),'gallery':str(unseen),'winner':str(winners[j]),
                    'p':float(novelty[j]),'direct':direct[j],'semantic':semantic[j]})
    indices=np.asarray([r['index'] for r in data])
    missing=np.asarray([r['new'] for r in data])
    assert len(indices)==2*len(y)
    for subset in (missing,~missing):
        np.testing.assert_array_equal(np.sort(indices[subset]),np.arange(len(y)))
    direct=np.stack([r['direct'] for r in data])
    semantic=np.stack([r['semantic'] for r in data])
    probability=np.asarray([r['p'] for r in data])
    flagged=probability>=.5
    routed=np.where(flagged[:,None],direct,semantic)
    pred={'always-class':semantic,'always-direct':direct,'hard-route':routed,
          'soft-blend':probability[:,None]*direct+(1-probability[:,None])*semantic,
          'true-status-diagnostic':np.where(missing[:,None],direct,semantic)}
    ledger=OUTPUT/'single-photo-predictions.csv'
    save_csv(ledger,[{'food':ids[k//VIEWS],'image':rows[k]['photo'],'held_type':r['gallery'],'actual_unknown':r['new'],
        'nearest_type':r['winner'],'p_unknown':r['p'],'flagged':bool(flagged[i]),'true_ml':y[k,0],'true_g':y[k,1],
        **{tag+'_'+unit:float(p[i,t]) for tag,p in pred.items() for t,unit in enumerate(('ml','g'))}}
        for i,(r,k) in enumerate(zip(data,indices))])
    groups=classes[indices//VIEWS]
    rng=np.random.default_rng(882)
    draw=rng.integers(len(np.unique(groups)),size=(16000,len(np.unique(groups))))
    outcomes={}
    for name,sel in [('mixed',np.ones(len(indices),bool)),('familiar',~missing),('novel',missing)]:
        outcomes[name]={tag:statistics(y[indices[sel]],p[sel],semantic[sel],groups[sel],draw) for tag,p in pred.items()}
    prior_change=outcomes['familiar']['hard-route']['change_vs_forced_prior_ml_g'][0]
    un_change=outcomes['novel']['hard-route']['change_vs_forced_prior_ml_g'][0]
    by_class={k:{'known_flag':float(flagged[(groups==k)&~missing].mean()),'novel_flag':float(flagged[(groups==k)&missing].mean()),
              'novel_ml':float(abs(y[indices[(groups==k)&missing],0]-routed[(groups==k)&missing,0]).mean())} for k in sorted(set(groups))}
    atomic_json(OUTPUT/'results.json',{'source':sha256(__file__),'design':sha256(design),'ledger':sha256(ledger),'photos':len(y),
        'specimens':len(ids),'galleries':len(outer),'unknown_recall':float(flagged[missing].mean()),'false_alert':float(flagged[~missing].mean()),
        'auc':float(roc_auc_score(missing,probability)),'detected_unknown':int(flagged[missing].sum()),'flagged_known':int(flagged[~missing].sum()),
        'known_class_accuracy':float(np.mean([r['winner']==classes[r['index']//VIEWS] for r in data if not r['new']])),
        'outcomes':outcomes,'per_category':by_class,
        'projected_change_vs_forced_prior_ml':{str(f):float((1-f)*prior_change+f*un_change) for f in (0,.1,.25,.5,1)}})
    print('Photos per condition',len(y),'flags',flagged[missing].sum(),flagged[~missing].sum(),flush=True)
    print({g:{k:round(v['mae_ml_g'][0],2) for k,v in a.items()} for g,a in outcomes.items()},flush=True)


if __name__=='__main__':
    run()
