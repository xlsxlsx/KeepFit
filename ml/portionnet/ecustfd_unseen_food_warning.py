"""Calibrate an unfamiliar-category warning in a gallery with one entire category withheld."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from . import ecustfd_unseen_food_ruler as exp
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


def votes(sim,foods,images,classes):
    nearest=sim[np.ix_(images,foods)]
    types=np.unique(classes[foods])
    return np.stack([np.sort(nearest[:,classes[foods]==c],axis=1)[:,-min(3,(classes[foods]==c).sum()):].mean(1)
                     for c in types],axis=1),types


def confidence(s):
    hi=np.sort(s,axis=1)[:,::-1]
    return np.column_stack((hi[:,0],hi[:,0]-hi[:,1],hi[:,0]-hi[:,2],hi[:,0]-np.median(hi,axis=1)))


def detector(sim,fit,classes,round_id):
    evidence,binary=[],[]
    for a,b in StratifiedKFold(3,shuffle=True,random_state=290+round_id).split(fit,classes[fit]):
        base,held=fit[a],fit[b]
        images=(6*held[:,None]+np.arange(6)).ravel()
        s,types=votes(sim,base,images,classes)
        evidence.append(confidence(s))
        binary.extend([False]*len(images))
        for c in np.unique(classes[held]):
            match=np.repeat(classes[held]==c,6)
            evidence.append(confidence(s[match][:,types!=c]))
            binary.extend([True]*int(match.sum()))
    # Identical specimen makes one known and one artificially unfamiliar example in each inner fold.
    x,y=np.vstack(evidence),np.asarray(binary)
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.20,max_iter=500)).fit(x,y)
    cutoff=float(np.quantile(clf.predict_proba(x[~y])[:,1],.95))
    return clf,cutoff


def run():
    src=exp.known.dataset.OUTPUT
    protocol=read_json(src/'protocol.json')
    with np.load(src/'rgb-features.npz') as a:
        np.testing.assert_array_equal(a['names'],protocol['frames'])
        assert sha256(src/'rgb-features.npz')==read_json(src/'features.json')['sha256']
        x=a['visual'].astype(float)
    import csv
    with (exp.OUTPUT/'held-category-predictions.csv').open(encoding='utf-8',newline='') as stream:
        prior=list(csv.DictReader(stream))
    np.testing.assert_array_equal([r['image'] for r in prior],protocol['frames'])
    labels=np.asarray([r['true_type'] for r in prior])[::6]
    sim=(x@x.T/2).reshape(len(x),len(labels),6).max(2)
    observations=[]
    for fold,(train,held) in enumerate(protocol['folds']):
        train,held=np.asarray(train),np.asarray(held)
        q=(6*held[:,None]+np.arange(6)).ravel()
        query_categories=labels[q//6]
        for cat in np.unique(labels):
            fit=train[labels[train]!=cat]
            assert not set(fit)&set(held) and not (labels[fit]==cat).any()
            clf,cut=detector(sim,fit,labels,fold)
            s,types=votes(sim,fit,q,labels)
            p=clf.predict_proba(confidence(s))[:,1]
            chosen=types[s.argmax(1)]
            for i,row in enumerate(q):
                observations.append({'photo':protocol['frames'][row],'true_type':query_categories[i],'withheld_type':cat,
                    'new_type':bool(query_categories[i]==cat),'closest_type':chosen[i],'flag':bool(p[i]>=cut),
                    'warning_score':float(p[i]),'training_cutoff':cut})
    held=np.asarray([r['new_type'] for r in observations])
    flag=np.asarray([r['flag'] for r in observations])
    labels_out=np.array([r['true_type'] for r in observations])
    path=exp.OUTPUT/'unknown-type-decisions.csv'
    save_csv(path,observations)
    stats={'true_unfamiliar_examples':int(held.sum()),'unfamiliar_flagged':int(flag[held].sum()),
        'known_examples_repeated_across_galleries':int((~held).sum()),'known_flagged':int(flag[~held].sum()),
        'valid_photos':len(x),'roc_auc':float(roc_auc_score(held,[r['warning_score'] for r in observations])),
        'per_unseen_class':{c:[int(flag[held&(labels_out==c)].sum()),int((held&(labels_out==c)).sum())] for c in np.unique(labels)}}
    atomic_json(exp.OUTPUT/'unknown-type-warning.json',{'source':sha256(__file__),'ledger':sha256(path),
              'train_pool':'known-day metadata unavailable; exclude entire ninth category and all photos of outer held specimens',
              'threshold':'95th percentile of known inner validation photos','results':stats})
    print(stats)


if __name__=='__main__':
    run()
