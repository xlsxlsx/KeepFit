"""Equal-budget acquisition of additional measured foods and transfer of learning-curve changes."""

from pathlib import Path
from itertools import product

import numpy as np
from scipy.linalg import solve

from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase4_shape import DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-portion-learning-curve-v1')
PARENT = OUTPUT.parent / 'portionnet-local-patch-gallery-guard-v1'
BASE = OUTPUT.parent / 'portionnet-selective-rgb-tail-v1'
SEEDS = (11, 29, 53, 71, 97, 149)
BUDGETS = (35, 50, 75, 100)
POLICIES = ('random', 'measured-spread', 'image-spread')


def kernels(banks, pool, held):
    rgb, outline, depth = banks
    query = np.r_[pool, held]
    a,b = common.visual_kernel(rgb, pool, query)
    for bank, w in ((outline, .4), (depth, .65)):
        k,q = common.physical_kernel(bank, pool, query)
        a += w*k
        b += w*q
    return a.astype(np.float64), b.reshape(-1, VIEWS, len(pool))


def prediction(gram, query, y, subset):
    subset = np.sort(subset)
    label = y[subset]
    coef = solve(gram[np.ix_(subset,subset)] + .4*np.eye(len(subset)), label-label.mean(0), assume_a='pos')
    return query[...,subset] @ coef + label.mean(0)


def ordering(labels, y, estimated, starter, remainder, schedule, mode):
    result = list(starter)
    known = {c: [int(i)] for c,i in zip(np.unique(labels), starter, strict=True)}
    options = {c: list(row) for c,row in remainder.items()}
    values = estimated if mode == 'image-spread' else y
    for c in schedule:
        options_c = options[c]
        ix = 0
        if mode != 'random' and len(options_c) > 1:
            spread = values[options_c,None,:] - values[known[c]][None,:,:]
            ix = int(np.square(spread).sum(2).min(1).argmax())
        food = options_c.pop(ix)
        known[c].append(food)
        result.append(food)
    if len(set(result)) != len(labels):
        raise ValueError('Acquisition duplicated or omitted a specimen.')
    return np.asarray(result)


def range_coverage(data, fit, held):
    y = data.targets[held]
    lo = np.full((len(held), 2), np.inf)
    hi = -lo.copy()
    for idx, c in enumerate(data.classes[held]):
        samples = fit[data.classes[fit] == c]
        if len(samples):
            lo[idx] = data.targets[samples].min(0)
            hi[idx] = data.targets[samples].max(0)
    return (y >= lo) & (y <= hi)


def experiment(data, bank, pool, held):
    if np.intersect1d(pool, held).size or not np.isin(pool, data.train).all():
        raise ValueError('Training candidates overlap held specimens.')
    gram, cross = kernels(bank, pool, held)
    y = np.log1p(data.targets[pool].astype(np.float64))
    classes = data.classes[pool]
    snapshots, counts, evidence = {}, {}, []
    for budget in BUDGETS:
        counts[budget] = max(len(np.unique(classes)), int(np.round(len(pool)*budget/100)))
    full = prediction(gram, cross[len(pool):], y, np.arange(len(pool)))
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        groups = {c: rng.permutation(np.flatnonzero(classes == c)) for c in np.unique(classes)}
        start = np.array([ids[0] for ids in groups.values()])
        left = {c:ids[1:] for c,ids in groups.items()}
        schedule = rng.permutation(np.concatenate([np.repeat(c,len(ids)) for c,ids in left.items()]))
        single_view = rng.integers(VIEWS,size=len(pool))
        prior = prediction(gram, cross[np.arange(len(pool)),single_view], y, start)
        hist = {}
        for method in POLICIES:
            order = ordering(classes,y,prior,start,left,schedule,method)
            for budget, n in counts.items():
                selected = order[:n]
                labels = np.bincount(classes[selected],minlength=len(data.labels))
                if budget in hist:
                    np.testing.assert_array_equal(labels, hist[budget])
                else:
                    hist[budget] = labels
                logs = full if n == len(pool) else prediction(gram, cross[len(pool):], y, selected)
                coverage = range_coverage(data,pool[selected],held)
                # Coverage is a post-hoc diagnostic. It is never fed to acquisition or prediction.
                snapshots.setdefault((method,budget),[]).append(logs)
                evidence.append({'policy':method,'seed':seed,'budget':budget,
                                 'within_class_range':coverage.mean(0).tolist(),
                                 'selected_original_indices':pool[selected].tolist()})
    return {k:np.stack(v) for k,v in snapshots.items()}, counts, evidence


def physical(z):
    return np.expm1(z.clip(0.,9.4))


def summarize(data, logs, held):
    scale = data.targets[data.train].astype(np.float64).mean(0)
    y = data.targets[held,None].astype(np.float64)
    draws = np.random.default_rng(630).integers(len(held),size=(10000,len(held)))
    out = {}
    for (mode,budget),p in logs.items():
        err = abs(physical(p)-y).mean(2)
        ctr = abs(physical(logs['random',budget])-y).mean(2)
        delta = ((err-ctr)/scale).mean(-1)*100
        score = (err/scale).mean((1,2))*100
        out[f'{mode}-{budget}'] = {
            'mean_mae_ml_kcal':err.mean((0,1)).tolist(),'mean_score':float(score.mean()),
            'score_per_collection':score.tolist(),'collection_minmax':[float(score.min()),float(score.max())],
            'mean_delta_vs_random':float(delta.mean()),
            'food_bootstrap_ci95_pp':np.quantile(delta.mean(0)[draws].mean(1), [.025,.975]).tolist()}
    return out


def correction(raw, config):
    p,budget,factor = config
    full = raw['random',100].mean(0)
    short = raw[p,budget].mean(0)
    return factor * np.clip(full-short,-.45,.45)


def adjust(base, delta):
    return np.expm1((np.log1p(base) + delta).clip(0.,10.))


def run():
    data = Development.load(PREPARED)
    visual,outline,vision_sha = common.rgb_inputs(data)
    depth,stamp = common.checked_moge(DENSE,data,WEIGHT_SHA256)
    bank = visual, outline, depth
    env = read_json(PARENT/'training-lock.json')
    if env['training_oof_sha256'] != sha256(PARENT/'training-oof.npz'):
        raise ValueError('Protected OOF baseline changed.')
    with np.load(PARENT/'training-oof.npz') as source:
        np.testing.assert_array_equal(data.train,source['ids'])
        slots,base = source['slots'],source['base']
    grids = list(product(POLICIES,(50,75),(.25,.5,1.)))
    held_logs = {k:np.empty((len(data.train),VIEWS,2)) for k in grids}
    all_curve = {}
    folds = []
    fit_counts = []
    for known,hold in data.folds(7):
        idx = np.searchsorted(data.train,hold)
        curves,counts,_ = experiment(data,bank,known,hold)
        folds.append(idx)
        fit_counts.append(counts)
        for cfg in grids:
            held_logs[cfg][idx] = correction(curves,cfg)
        for key,log in curves.items():
            if key not in all_curve:
                all_curve[key] = np.empty((len(SEEDS),len(data.train),VIEWS,2))
            all_curve[key][:,idx] = log
        print('Completed learning-curve fold',len(folds),flush=True)
    selected = []
    trials = []
    for t in (0,1):
        opt = []
        observed = data.targets[data.train,t,None]
        ref_err = abs(base[...,t] - observed)
        for config,delta in held_logs.items():
            z = delta[np.arange(len(data.train))[:,None],slots,t]
            error = abs(adjust(base[...,t],z)-observed)-ref_err
            rates = [float(error[h].mean()) for h in folds]
            entry = {'config':list(config),'mean_delta':float(error.mean()),'fold_delta':rates}
            if error.mean() < 0 and sum(v < 0 for v in rates) >= 4:
                opt.append(entry)
            trials.append({'endpoint':t,**entry})
        selected.append(min(opt,key=lambda row:row['mean_delta'],default=None))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock_file = OUTPUT / 'training-lock.json'
    atomic_json(lock_file,{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'rgb_sha256':vision_sha,
                'depth_sha256':stamp['features_sha256'],'seeds':SEEDS,'pool_counts':fit_counts,'choices':selected,
                'trials':trials,'training_curves':summarize(data,all_curve,data.train),
                'test_evaluations':0})
    curves,counts,evidence = experiment(data,bank,data.train,data.val)
    original = open_ledger(BASE/'locked-predictions.csv',data)
    corrected = original.copy()
    for t,choice in enumerate(selected):
        if choice:
            corrected[...,t] = adjust(original[...,t],correction(curves,choice['config'])[...,t])
    path = OUTPUT/'locked-predictions.csv'
    save_predictions(path,data,corrected,data.val)
    np.testing.assert_allclose(open_ledger(path,data),corrected,rtol=0,atol=0)
    storage = OUTPUT/'development-learning-curves.npz'
    np.savez_compressed(storage,ids=data.val,scale=data.targets[data.train].astype(np.float64).mean(0),
                        **{f'{p}-{n}':physical(val).astype(np.float32) for (p,n),val in curves.items()})
    results = {'counts':counts,'development_curves':summarize(data,curves,data.val),'selections':evidence,
               'strong_baseline':metrics(data,original,data.val),'strong_transfer':metrics(data,corrected,data.val),
               'paired_vs_baseline':paired(data,original,corrected),'training_lock_sha256':sha256(lock_file),
               'ledger_sha256':sha256(path),'curves_sha256':sha256(storage),'test_evaluations':0}
    atomic_json(OUTPUT/'results.json',results)
    print('Curve results',counts,{k:round(v['mean_score'],3) for k,v in results['development_curves'].items()},
          'locked',selected,results['strong_transfer'],flush=True)


if __name__ == '__main__':
    run()
