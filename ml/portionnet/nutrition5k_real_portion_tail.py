"""Estimate tail corrections from nested, out-of-date predictions of the frozen single-RGB meal heads."""

import csv
from itertools import product
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.isotonic import IsotonicRegression

from . import nutrition5k_real_mass_density as parent
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUTPUT = parent.OUTPUT.parent/'real-portion-tail-v1'
LEVELS = (.25,.5,.75,.9)
STRENGTHS = (.25,.5,1.)
ARMS = ('isotonic','percentile-match','kcal-bins','gram-bins','kcal-and-grams','high-probability')


def base_readout(grams_by_block, labels, fit, query, config):
    def predict(spec,axis):
        panel, form, penalty = spec.split('/')
        gram_train, gram_query = [],[]
        for branch in parent.plate.PANELS[panel]:
            matrix = grams_by_block[branch]
            k = matrix[np.ix_(fit,fit)]
            u = matrix[np.ix_(query,fit)]
            center = k.mean(0)
            grand = center.mean()
            k = k-center[:,None]-center[None,:]+grand
            u = u-u.mean(1,keepdims=True)-center[None,:]+grand
            scale = np.diag(k).mean().clip(1e-9)
            gram_train.append(k/scale)
            gram_query.append(u/scale)
        train = np.mean(gram_train,axis=0)
        test = np.mean(gram_query,axis=0)
        target = labels[fit,axis]
        if form=='root':
            target = np.sqrt(target)
        mean = target.mean()
        pred = (mean+test@np.linalg.solve(train+float(penalty)*np.eye(len(fit)),target-mean)).clip(0.)
        return pred**2 if form=='root' else pred
    spec = config['code_choices']
    mass = predict(spec['grams'],0)
    density = predict(spec['density'],1)
    direct = predict(spec['direct'],2)
    secondary = predict(config['second_density'],1)
    updated = parent.edit(direct,mass,density,secondary,config['correction']['rule'])
    return np.column_stack((updated,mass,density,direct))


def residual_bins(values,q,residual):
    cut = np.quantile(values,[.20,.45,.65,.82])
    g = np.searchsorted(cut,values)
    held = np.searchsorted(cut,q)
    delta = np.array([np.median(residual[g==j]) if (g==j).any() else 0. for j in range(5)])
    return delta[held]


def tail_probes(oof,truth,q):
    base,grams,density = oof[:,:3].T
    now,qg,qd = q[:,:3].T
    def inputs(p,m,d):
        return np.column_stack((np.log1p(p),np.log1p(m),np.log1p(d)))
    fit = inputs(base,grams,density)
    center,scale = fit.mean(0),fit.std(0).clip(.05)
    x = (fit-center)/scale
    test = (inputs(now,qg,qd)-center)/scale
    out = {}
    bounds = np.quantile(truth,[.25,.75])
    for tag,target in [('high',truth>=bounds[1]),('low',truth<=bounds[0])]:
        model = LogisticRegression(C=.3,solver='lbfgs').fit(x,target)
        out[tag] = (model.predict_proba(x)[:,1],model.predict_proba(test)[:,1])
    return out


def suggestions(oof,y,q):
    b,m = oof[:,0],oof[:,1]
    p,g = q[:,0],q[:,1]
    residual = y-b
    probs = tail_probes(oof,y,q)
    new = {}
    isotonic = IsotonicRegression(out_of_bounds='clip').fit(b,y)
    corrections = {'isotonic':isotonic.predict(p)-p,
                   'percentile-match':np.interp(p,np.quantile(b,np.linspace(0,1,11)),
                               np.quantile(y,np.linspace(0,1,11)))-p,
                   'kcal-bins':residual_bins(b,p,residual),
                   'gram-bins':residual_bins(m,g,residual)}
    left,right = corrections['kcal-bins'],corrections['gram-bins']
    corrections['kcal-and-grams'] = np.where(left*right>0,np.sign(left)*np.minimum(abs(left),abs(right)),0.)
    scores = probs['high'][0]-probs['low'][0]
    new_scores = probs['high'][1]-probs['low'][1]
    corrections['high-probability'] = residual_bins(scores,new_scores,residual)
    low,high = np.quantile(b,[.25,.75])
    gram_low,gram_high = np.quantile(m,[.25,.75])
    for arm,c in corrections.items():
        # Let the image activate the gate; percentile cutoffs only use training-date forecasts.
        if arm=='gram-bins':
            lo,hi = g<=gram_low,g>=gram_high
        elif arm=='kcal-and-grams':
            lo,hi = (g<=gram_low)&(p<=low),(g>=gram_high)&(p>=high)
        elif arm=='high-probability':
            lo,hi = new_scores<=np.quantile(scores,.25),new_scores>=np.quantile(scores,.75)
        else:
            lo,hi = p<=low,p>=high
        for gate in ('all','high','low','both'):
            use = {'all':True,'high':hi,'low':lo,'both':lo|hi}[gate]
            for strength in STRENGTHS:
                # The clamp limits the effect of weakly populated bins at the ends.
                new[f'{arm}/{gate}/{strength}'] = np.maximum(0.,p+strength*np.where(use,c.clip(-100.,100.),0.))
    return new,{k:v[1] for k,v in probs.items()}


def grouped_metrics(ref,proposals,y,dates,thresholds):
    err = abs(ref-y)
    scores = {}
    for k,v in proposals.items():
        change = abs(v-y)-err
        unique = np.unique(dates)
        daily = np.array([change[dates==d].sum() for d in unique])
        best = unique[daily.argmin()]
        high = float(change[y>=thresholds[1]].mean())
        low = float(change[y<=thresholds[0]].mean())
        after = float(change[dates!=best].mean())
        improved = int((daily< -1.e-9).sum())
        eligible = bool(change.mean()<0 and high<=0 and after<0 and improved>len(daily)/2)
        scores[k] = {'eligible':eligible,'kcal_change':float(change.mean()),'high_change':high,'low_change':low,
                     'days_improved':improved,'drop_best_day':after}
    return scores


def run():
    plate = parent.plate
    real = plate.real
    cfg_path = parent.OUTPUT/'training-lock.json'
    cfg = read_json(cfg_path)
    src = parent.OUTPUT/'real-three-estimates.csv'
    prev = read_json(parent.OUTPUT/'results.json')
    assert sha256(src)==prev['ledger_sha256'] and sha256(cfg_path)==prev['lock_hash']
    proto = read_json(real.OUTPUT/'training-lock.json')
    train_ids = proto['input_sets']['expanded']['train_ids']
    held_ids = proto['eval_ids']
    all_ids = train_ids+held_ids
    dates = np.array([real.frame_date(k) for k in train_ids])
    held_dates = np.array([real.frame_date(k) for k in held_ids])
    if len(set(all_ids))!=len(all_ids) or set(dates)&set(held_dates):
        raise ValueError('Training and evaluation are not separated.')
    cache = plate.OUTPUT/'features.npz'
    assert sha256(cache)==read_json(plate.OUTPUT/'training-lock.json')['features']
    with np.load(cache) as f:
        pos = {k:i for i,k in enumerate(f['ids'])}
        reordered = [pos[k] for k in all_ids]
        gram = {}
        for field in ('global','food-mean','quantity','geometry'):
            x = f[field][reordered].astype(float)
            gram[field] = x@x.T
    train_label,invalid = real.food_records(set(train_ids))
    assert not invalid
    y = parent.targets(train_ids,train_label)
    tr = np.arange(len(train_ids))
    test = len(tr)+np.arange(len(held_ids))
    unique = np.unique(dates)
    once,twice = {},{}
    for i,date in enumerate(unique):
        ix,ho = tr[dates!=date],tr[dates==date]
        once[date] = base_readout(gram,y,ix,ho,cfg)
        for second in unique[i+1:]:
            mask = (dates==date)|(dates==second)
            ids = tr[mask]
            twice[date,second] = (ids,base_readout(gram,y,tr[~mask],ids,cfg))
    oof = np.zeros((len(tr),4))
    candidates = {}
    flags = {k:np.zeros(len(tr)) for k in ('high','low')}
    for date in unique:
        fit,hold = dates!=date,dates==date
        inner = np.full(oof.shape,np.nan)
        for d in unique:
            if d!=date:
                ids,p = twice[tuple(sorted((d,date)))]
                m = dates[ids]==d
                inner[ids[m]] = p[m]
        assert np.isfinite(inner[fit]).all()
        oof[hold] = once[date]
        proposals,p = suggestions(inner[fit],y[fit,2],oof[hold])
        for name,value in proposals.items():
            candidates.setdefault(name,np.full(len(tr),np.nan))[hold] = value
        for key in p:
            flags[key][hold] = p[key]
    thresholds = np.quantile(y[:,2],[.25,.75])
    scores = grouped_metrics(oof[:,0],candidates,y[:,2],dates,thresholds)
    improved = [k for k,v in scores.items() if v['eligible']]
    extra = [k for k in improved if scores[k]['low_change']<=0]
    best = lambda keys: min(keys,key=lambda k:scores[k]['kcal_change'],default=None)
    choices = {'locked':best(improved),'both-tails-supported':best(extra),'training-best':best(scores)}
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'parent_lock':sha256(cfg_path),'parent_ledger':sha256(src),
                'date_folds':len(unique),'inner_blocked_base_fits':len(twice),'choices':choices,'trials':scores,
                'pulse_kcal_bounds':thresholds.tolist(),'baseline_oof_mae':float(abs(oof[:,0]-y[:,2]).mean()),
                'eligibility':'Average MAE improves; upper true quarter does not worsen; more than half of 27 dates improve; removing the best date still improves.'})
    ref = base_readout(gram,y,tr,test,cfg)
    with src.open(encoding='utf-8',newline='') as stream:
        lookup = {r['dish_id']:float(r['locked']) for r in csv.DictReader(stream)}
    np.testing.assert_allclose(ref[:,0],[lookup[k] for k in held_ids],rtol=1.e-9,atol=1.e-8)
    pred,p = suggestions(oof,y[:,2],ref)
    result = {'baseline':ref[:,0]}|{k:pred[name] if name else ref[:,0] for k,name in choices.items()}
    truth,invalid = real.food_records(set(held_ids))
    assert not invalid
    gold = parent.targets(held_ids,truth)[:,2]
    _,pools,_,_,_ = real.cohorts()
    groups = {'all':np.ones(len(test),bool),'external':np.array([bool(pools[k].intersection(real.EXTERNAL)) for k in held_ids]),
              'true-low':gold<=thresholds[0],'true-high':gold>=thresholds[1]}
    stats = {}
    for scope,mask in groups.items():
        records = {}
        yq,p0,d = gold[mask],result['baseline'][mask],held_dates[mask]
        for k,v in result.items():
            curr = v[mask]
            delta = abs(curr-yq)-abs(p0-yq)
            records[k] = {**real.score(curr,yq),'change_vs_parent_kcal':float(delta.mean()),
                          'paired_date_ci95':real.by_date_ci(delta,d),'improved_tied_worse':[
                              int((delta< -1.e-8).sum()),int((abs(delta)<=1.e-8).sum()),int((delta>1.e-8).sum())]}
        stats[scope] = {'n':int(mask.sum()),'dates':len(set(d)),'results':records}
    tail_quality = {}
    for key,gtruth in [('high',gold>=thresholds[1]),('low',gold<=thresholds[0])]:
        marker = p[key]
        declared = marker>=.5
        threshold_train = y[:,2]>=thresholds[1] if key=='high' else y[:,2]<=thresholds[0]
        tail_quality[key] = {'AUC_eval':float(roc_auc_score(gtruth,marker)),
                             'AUC_oof':float(roc_auc_score(threshold_train,flags[key])),
                             'threshold':.5,'called_positive':int(declared.sum()),'actual_positive':int(gtruth.sum()),
                             'true_positives':int((declared&gtruth).sum())}
    ledger = OUTPUT/'real-tail-predictions.csv'
    save_csv(ledger,[{'dish_id':k,'date':held_dates[i],'true_kcal':gold[i],'predicted_g':ref[i,1],
                      'high_probability':p['high'][i],'low_probability':p['low'][i],
                      **{name:values[i] for name,values in result.items()}} for i,k in enumerate(held_ids)])
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'ledger_sha256':sha256(ledger),'metrics':stats,
                                      'can_recognize_extremes':tail_quality,'eval_used_in_tuning':False})
    print('Choices',[(k,r,scores.get(r)) for k,r in choices.items()])
    print('Scores',[(g,v['n'],v['results']['locked']) for g,v in stats.items()],tail_quality)


if __name__=='__main__':
    run()
