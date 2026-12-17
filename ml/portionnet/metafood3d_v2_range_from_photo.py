"""Estimate from one RGB whether a food falls inside measured same-recipe training ranges."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score

from . import metafood3d_v2_within_recipe_appearance as model
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


OUTPUT = model.OUTPUT.parent/'portionnet-range-from-photo-v1'


def in_range(target,code,gallery_values,gallery_codes):
    labels = []
    for item,recipe in zip(target,code,strict=True):
        v = gallery_values[gallery_codes==recipe]
        labels.append(len(v)>=2 and np.all(item>=v.min(0)) and np.all(item<=v.max(0)))
    return np.asarray(labels)


def scan(data,bank,sim,fit,held,base):
    _,_,winners,conf,rows = model.gallery.nearest(data,bank,sim,fit,held,'none')
    ix = np.searchsorted(data.train,fit)
    codes = bank['fit_codes'][ix]
    values = np.log(data.targets[fit].astype(float))
    amount = np.log(base)
    features = np.zeros((len(rows),9))
    for code in np.unique(winners):
        donors = np.flatnonzero(codes==code)
        q = np.flatnonzero(winners==code)
        same = values[donors]
        low,high = same.min(0),same.max(0)
        features[q,0] = np.log1p(len(donors))
        features[q,1:3] = high-low
        features[q,3:5] = np.minimum(amount[q]-low,high-amount[q])
        features[q,5] = sim[np.ix_(rows[q],ix[donors])].max(1)
        features[q,6] = conf[q]
        features[q,7:] = amount[q]
    rule = np.where(features[:,0]>np.log(2),conf,0.)*np.exp(features[:,3:5].min(1).clip(-8,0))
    return rows,features,rule


def fold_records(data,bank,sim,members,seed):
    # Inner partitions are by food, including every view of a food in the same fold.
    x_all,truth_all = [],[]
    for bins in np.array_split(np.random.default_rng(seed).permutation(members),4):
        held = np.sort(bins)
        fit = np.setdiff1d(members,held)
        positions = np.searchsorted(data.train,held)
        base = bank['ref'][positions].reshape(-1,2)
        _,features,_ = scan(data,bank,sim,fit,held,base)
        labels = in_range(data.targets[held],bank['fit_codes'][positions],data.targets[fit],
                          bank['fit_codes'][np.searchsorted(data.train,fit)])
        x_all.append(features)
        truth_all.append(labels.repeat(bank['ref'].shape[1]))
    return np.concatenate(x_all),np.concatenate(truth_all)


def fit_classifier(data,bank,sim,fit,seed):
    x,y = fold_records(data,bank,sim,fit,seed)
    return make_pipeline(StandardScaler(),LogisticRegression(C=.10,max_iter=800)).fit(x,y)


def scores(features,raw,clf,base,denom):
    return {'range-likelihood':clf.predict_proba(features)[:,1],'vote-and-range':raw,
            'smaller-predicted-portion':-(base/denom).mean(1)}


def run():
    data = model.Development.load(model.PREPARED)
    bank = model.gallery.gallery.inputs(data)
    sim = model.gallery.image_scores(data,bank)['three-views']
    base = bank['ref'].reshape(-1,2)
    ids = bank['ids'][:len(base)]
    denom = data.targets[data.train].astype(float).mean(0)
    cutoffs,validation = {},{}
    families = ('range-likelihood','vote-and-range','smaller-predicted-portion')
    for seed in (7,53):
        pred = {k:np.empty(len(base)) for k in families}
        actual = np.empty(len(base),bool)
        for fit,held in data.folds(seed):
            loc = np.flatnonzero(np.isin(ids,held))
            rows,x,r = scan(data,bank,sim,fit,held,base[loc])
            np.testing.assert_array_equal(rows,loc)
            clf = fit_classifier(data,bank,sim,fit,seed+19)
            foldscores = scores(x,r,clf,base[rows],denom)
            for k in families:
                pred[k][rows] = foldscores[k]
            actual[rows] = in_range(data.targets[held],bank['fit_codes'][np.searchsorted(data.train,held)],
                         data.targets[fit],bank['fit_codes'][np.searchsorted(data.train,fit)]).repeat(3)
        for k in families:
            validation.setdefault(k,[]).append({'auc':float(roc_auc_score(actual,pred[k])),
                                          'ap':float(average_precision_score(actual,pred[k]))})
            for frac in (1/3,.5):
                cutoffs.setdefault((k,frac),[]).append(float(np.quantile(pred[k],1-frac)))
    thresholds = {k:float(np.mean(v)) for k,v in cutoffs.items()}
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'input':bank['proof'],'cv':validation,
                'thresholds':[{'method':k[0],'requested_training_fraction':k[1],'threshold':v} for k,v in thresholds.items()]})
    src = model.gallery.gallery.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    assert sha256(src)==read_json(src.with_name('results.json'))['results']['locked']['ledger_sha256']
    parent = model.open_ledger(src,data)
    base = parent.reshape(-1,2)
    _,x,r = scan(data,bank,sim,data.train,data.val,base)
    a = [scores(x,r,fit_classifier(data,bank,sim,data.train,s),base,denom) for s in (26,72)]
    pred = {k:(a[0][k]+a[1][k])/2 for k in families}
    path = OUTPUT/'photo-range-scores.csv'
    save_csv(path,[{'food':data.objects[obj]['object_id'],'image':data.objects[obj]['views'][view],
                    **{k:pred[k][i*model.VIEWS+view] for k in families}}
                    for i,obj in enumerate(data.val) for view in range(model.VIEWS)])
    _,train_codes,_ = model.gallery.gallery.prior.prior.workbook(data,data.train)
    _,val_codes,_ = model.gallery.gallery.prior.prior.workbook(data,data.val)
    inside = in_range(data.targets[data.val],val_codes,data.targets[data.train],train_codes)
    y = data.targets[data.val].repeat(model.VIEWS,0)
    actual = inside.repeat(model.VIEWS)
    loss = (abs(base-y)/denom).mean(1)*100
    intervals = {}
    draw = np.random.default_rng(902).integers(len(inside),size=(15000,len(inside)))
    for (k,frac),level in thresholds.items():
        select = pred[k]>=level
        hits = int((select&actual).sum())
        counts = select.reshape(-1,model.VIEWS).sum(1)
        totals = (select*loss).reshape(-1,model.VIEWS).sum(1)
        n = counts[draw].sum(1)
        ci = np.quantile(totals[draw].sum(1)[n>0]/n[n>0],[.025,.975])
        intervals[k+'/'+str(round(100*frac))] = {'accepted_photos':int(select.sum()),'foods_touched':int((counts>0).sum()),
             'truly_in_range_photos':hits,'precision':float(hits/select.sum()),'recall':float(hits/actual.sum()),
             'retained_score_pct':float(loss[select].mean()),'retained_score_ci95':ci.tolist(),
             'remainder_score_pct':float(loss[~select].mean())}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'scores':sha256(path),'methods':intervals,'objects':len(inside),
        'truly_in_range_foods':int(inside.sum()),'all_pct':float(loss.mean()),
        'dev_ap':{k:float(average_precision_score(actual,p)) for k,p in pred.items()},'historical_test_evaluations':0})
    print(intervals,flush=True)


if __name__=='__main__':
    run()
