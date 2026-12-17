"""Trade additional angles for genuinely different measured portions at equal image count."""

import numpy as np
from scipy.linalg import solve

from . import metafood3d_v2_portion_learning_curve as curve
from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


RECIPES = ((2, 12), (3, 8), (6, 4), (2, 6), (3, 4), (6, 2))


def fit_single(data, banks, train, angles, held):
    if np.intersect1d(train, held).size or not np.isin(train,data.train).all():
        raise ValueError('Query foods have entered the fitting set.')
    a, b = 0., 0.
    rgb, outline, depth = banks
    for bank, w, physical in ((*[(x,w,False) for x,w in zip(rgb,(.5,.25,.25),strict=True)],
                               (outline,.4,True),(depth,.65,True))):
        x = bank[train[:,None],angles]
        h = bank[held].reshape(-1, bank.shape[-1])
        if physical:
            lo,center,hi = np.quantile(x.reshape(-1,x.shape[-1]), (.05,.50,.95), axis=0).astype(np.float32)
            scale = ((hi-lo)/3.2897).clip(.025)
            ref = np.median(((x-center)/scale).clip(-5.,5.),axis=1)
            view = ((h-center)/scale).clip(-5.,5.)
            def similarity(p):
                dot = p @ ref.T / ref.shape[1]
                d = (np.square(p).mean(1,keepdims=True)+np.square(ref).mean(1)-2*dot).clip(0.)
                return .25*dot + np.exp(-.65*d)
        else:
            center = x.mean((0,1))
            ref = curve.common.unit(x.mean(1)-center)
            view = curve.common.unit(h-center)
            def similarity(p):
                dot = p @ ref.T
                return dot + np.exp(3. * (dot-1.))
        a = a + w*similarity(ref)
        b = b + w*similarity(view)
    y = np.log1p(data.targets[train].astype(np.float64))
    coef = solve(a.astype(np.float64)+.4*np.eye(len(train)),y-y.mean(0),assume_a='pos')
    return curve.physical((b @ coef + y.mean(0)).reshape(len(held),VIEWS,2))


def simulate(data,bank,pool,held):
    response, log = {}, []
    chunk = len(pool)//6
    for seed in curve.SEEDS:
        rng = np.random.default_rng(seed)
        groups = [rng.permutation(pool[data.classes[pool] == c]) for c in np.unique(data.classes[pool])]
        order = np.r_[[g[0] for g in groups],rng.permutation(np.concatenate([g[1:] for g in groups]))]
        if 2*chunk < len(groups):
            raise ValueError('Budget too small to cover each available category.')
        offsets = rng.integers(VIEWS,size=len(pool))
        for count, nviews in RECIPES:
            n = count*chunk
            ids = order[:n]
            angle = (offsets[:n,None]+np.floor(np.arange(nviews)*VIEWS/nviews).astype(int)[None,:])%VIEWS
            if any(len(np.unique(row)) != nviews for row in angle):
                raise ValueError('A training photograph was counted twice.')
            pred = fit_single(data,bank,ids,angle,held)
            key = f'{count}x{nviews}'
            response.setdefault(key,[]).append(pred)
            log.append({'seed':seed,'recipe':key,'n_images':int(n*nviews),'n_foods':int(n),'angles':nviews,
                        'food_indices':ids.tolist(),'start_slots':offsets[:n].tolist()})
    return {k:np.stack(v) for k,v in response.items()},log


def summaries(data,values,held):
    scale = data.targets[data.train].astype(np.float64).mean(0)
    true = data.targets[held,None].astype(np.float64)
    draw = np.random.default_rng(630).integers(len(held),size=(10000,len(held)))
    results = {}
    for (n,v) in RECIPES:
        key = f'{n}x{v}'
        err = abs(values[key]-true).mean(2)
        ctrl = '2x12' if n*v == 24 else '2x6'
        comp = abs(values[ctrl]-true).mean(2)
        delta = ((err-comp)/scale).mean(-1)*100
        differences = (err-comp).mean(0)
        tail = data.targets[held] >= np.quantile(data.targets[data.train],.75,axis=0)
        results[key] = {'mean_score':float((err/scale).mean()*100.),'mae_ml_kcal':err.mean((0,1)).tolist(),
                        'collection_scores':((err/scale).mean((1,2))*100).tolist(),
                        'change_pp':float(delta.mean()),'better_foods':int((delta.mean(0)<0.).sum()),
                        'change_pp_ci':np.quantile(delta.mean(0)[draw].mean(1),(.025,.975)).tolist(),
                        'tail_size':tail.sum(0).tolist(),
                        'large_units_delta':[float(differences[tail[:,t],t].mean()) for t in (0,1)]}
    return results


def run():
    data = Development.load(PREPARED)
    visual,outline,vision_sha = curve.common.rgb_inputs(data)
    depth,stamp = curve.common.checked_moge(curve.DENSE,data,curve.WEIGHT_SHA256)
    bank = visual,outline,depth
    protocol = curve.OUTPUT / 'fixed-images-plan.json'
    atomic_json(protocol,{'source_sha256':sha256(__file__),'dataset':data.fingerprint,'seeds':curve.SEEDS,
                'recipes':RECIPES,'rgb_sha256':vision_sha,'depth_sha256':stamp['features_sha256'],
                'fitting_policy':'all means, quantiles, labels and object prototypes use only the budgeted views',
                'deploy_photos':1,'historical_test_evaluations':0})
    train = {}
    for i,(pool,held) in enumerate(data.folds(7)):
        result,_ = simulate(data,bank,pool,held)
        for k,value in result.items():
            if k not in train:
                train[k] = np.empty((len(curve.SEEDS),len(data.train),VIEWS,2))
            train[k][:,np.searchsorted(data.train,held)] = value
        print('Fixed-photo fold',i+1,flush=True)
    dev, logs = simulate(data,bank,data.train,data.val)
    archive = curve.OUTPUT/'fixed-images-per-photo.npz'
    np.savez_compressed(archive,held=data.val,**{k:v.astype(np.float32) for k,v in dev.items()})
    result = {'plan_sha256':sha256(protocol),'train':summaries(data,train,data.train),
              'dev':summaries(data,dev,data.val),'source_selection':logs,'ledger_sha256':sha256(archive)}
    atomic_json(curve.OUTPUT/'fixed-images-results.json',result)
    print('Fixed image budget',[(k,round(row['mean_score'],3),row['change_pp_ci']) for k,row in result['dev'].items()],
          flush=True)


if __name__ == '__main__':
    run()
