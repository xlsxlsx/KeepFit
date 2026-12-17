"""Set stricter switch thresholds on familiar training specimens before mixed known/unseen scoring."""

import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import ecustfd_open_set_portions as study
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


def fit_classifier(x,y,source):
    strata=np.asarray([str(t)+'/'+str(k) for t,k in zip(y,source,strict=True)])
    _,inv,counts=np.unique(strata,return_inverse=True,return_counts=True)
    weight=1./counts[inv]
    weight*=len(weight)/weight.sum()
    return make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=400)).fit(x,y,logisticregression__sample_weight=weight)


def run():
    x,y,classes,ids,_=study.read_data()
    sim=x@x.T/2.
    out=study.OUTPUT
    original=read_json(out/'results.json')
    assert sha256(out/'single-photo-predictions.csv')==original['ledger']
    with (out/'single-photo-predictions.csv').open(encoding='utf-8',newline='') as f:
        table=list(csv.DictReader(f))
    levels=(.95,.99,1.)
    protocol=out/'protected-protocol.json'
    atomic_json(protocol,{'source':sha256(__file__),'gallery':sha256(out/'protocol.json'),
        'thresholds':'max(0.5, quantile of each familiar specimen maximum); detector calibration probabilities obtained with its true food class excluded from that classifier fit',
        'tested_familiar_quantiles':levels,'primary_rule':'maximum observed familiar training score, set before outer scoring'})
    entries=[]
    thresholds={}
    for split,(missing,train,held,is_new) in enumerate(study.split_gallery(np.arange(len(ids)),classes,6127)):
        data=[]
        for _,fit,q,state in study.split_gallery(train,classes,7491+split):
            ph=study.photos(q)
            _,features=study.raw_confidence(sim,classes,fit,ph)
            data.extend(zip(ph,features,np.repeat(state,study.VIEWS)))
        ph=np.asarray([r[0] for r in data])
        design=np.stack([r[1] for r in data])
        source=classes[ph//study.VIEWS]
        labels=np.asarray([r[2] for r in data],int)
        scores=np.full(len(data),np.nan)
        for k in np.unique(source):
            a=source==k
            scores[a]=fit_classifier(design[~a],labels[~a],source[~a]).predict_proba(design[a])[:,1]
        known=~labels.astype(bool)
        maxima=[scores[known&(ph//study.VIEWS==i)].max() for i in train]
        cutoffs={str(level):float(max(.5,np.quantile(maxima,level,method='higher'))) for level in levels}
        thresholds[missing]=cutoffs
        selected=[r for r in table if r['held_type']==missing]
        p=np.array([float(r['p_unknown']) for r in selected])
        detector=fit_classifier(design,labels,source)
        q=study.photos(held)
        _,features=study.raw_confidence(sim,classes,train,q)
        np.testing.assert_allclose(p,detector.predict_proba(features)[:,1],atol=1.e-9)
        for r,v in zip(selected,p,strict=True):
            entries.append({'food':r['food'],'image':r['image'],'gallery':missing,'unknown':r['actual_unknown'],
                    'p_unknown':v,**{'threshold_'+k:val for k,val in cutoffs.items()},
                    **{k:r[k] for k in ('true_ml','true_g','always-class_ml','always-class_g',
                                         'always-direct_ml','always-direct_g','hard-route_ml','hard-route_g')}})
    path=out/'protected-predictions.csv'
    save_csv(path,entries)
    actual=np.array([[float(r['true_ml']),float(r['true_g'])] for r in entries])
    prior=np.array([[float(r['always-class_ml']),float(r['always-class_g'])] for r in entries])
    direct=np.array([[float(r['always-direct_ml']),float(r['always-direct_g'])] for r in entries])
    novel=np.array([r['unknown']=='True' for r in entries])
    source=np.array([classes[np.flatnonzero(ids==r['food'])[0]] for r in entries])
    prob=np.array([r['p_unknown'] for r in entries])
    draw=np.random.default_rng(882).integers(len(np.unique(source)),size=(16000,len(np.unique(source))))
    final={}
    for level in levels:
        selected=prob>=np.array([r['threshold_'+str(level)] for r in entries])
        p=np.where(selected[:,None],direct,prior)
        metrics={k:study.statistics(actual[m],p[m],prior[m],source[m],draw) for k,m in [('known',~novel),('novel',novel),('mixed',np.ones(len(novel),bool))]}
        final[str(level)]={'unknown_detected':int(selected[novel].sum()),'known_flagged':int(selected[~novel].sum()),
                'known_foods_flagged':len({r['food'] for m,r in zip(selected&~novel,entries,strict=True) if m}),
                'total_per_status':int(novel.sum()),'metrics':metrics}
    atomic_json(out/'protected-results.json',{'source':sha256(__file__),'design':sha256(protocol),'ledger':sha256(path),'thresholds':thresholds,'protection':final})
    print({k:(v['unknown_detected'],v['known_flagged'],v['metrics']['known']['mae_ml_g'],v['metrics']['novel']['mae_ml_g']) for k,v in final.items()},flush=True)


if __name__=='__main__':
    run()
