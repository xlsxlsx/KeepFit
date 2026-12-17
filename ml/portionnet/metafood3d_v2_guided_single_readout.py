"""Train a specialist for one training-selected capture angle and score one photo per held food."""

from itertools import product

import numpy as np

from . import metafood3d_v2_single_capture_angle as capture
from . import metafood3d_v2_seed7_moge_capacity as kernels
from . import metafood3d_v2_virtual_scale_readout as sources
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_under30 import PREPARED, VIEWS, Development


OUTPUT = capture.OUTPUT.parent / 'portionnet-guided-single-readout-v1'
MODES = ('all-angles', 'guided', 'equal-count')
ENDPOINTS = ('volume', 'energy')


def kernel(anchor, query, weight):
    a, b = sources.kernel(anchor, query)
    return weight*a, weight*b


def readouts(data, features, fit, held, chosen_angles):
    if np.intersect1d(fit,held).size or not np.isin(fit,data.train).all():
        raise ValueError('All angles of a held food must remain outside fitting.')
    r, shape, depth = features
    features = ((r[0],.65,False),(r[1],.25,False),(shape,.38,True),(depth,.55,True))
    norms = []
    for x, weight, spatial in features:
        if spatial:
            center = np.median(x[fit], axis=(0,1))
            spread = x[fit].std((0,1)).clip(.025)
            x = ((x-center)/spread).clip(-5.,5.)
        norms.append((x,weight,spatial))
    labels = np.log1p(data.targets[fit].astype(np.float64))
    output = {}
    # Everyone uses the same fitting foods and the same current query image.
    for name, indices in zip(MODES, (np.arange(VIEWS),chosen_angles,(chosen_angles+10)%VIEWS),strict=True):
        components = []
        for x, weight, spatial in norms:
            a = x[fit[:,None],indices].mean(1)
            b = x[held].reshape(len(held)*VIEWS,-1)
            if spatial:
                # Overall physical features were standardized before selecting an angle.
                def physical(rows):
                    d = (rows @ a.T)/a.shape[1]
                    distance = (np.square(rows).mean(1,keepdims=True)+np.square(a).mean(1)-2*d).clip(0.)
                    return weight*(.2*d+np.exp(-.55*distance))
                components.append((physical(a),physical(b)))
            else:
                components.append(kernel(a,b,weight))
        left, right = [sum(c[i] for c in components) for i in (0,1)]
        out = kernels.readout(left,right,labels)[0]
        output[name] = np.expm1(out.clip(0.,9.5)).reshape(len(held),VIEWS,2)
    return output


def score(y, prediction, scale):
    residual = abs(prediction-y)
    return {'score':float(100.*(residual/scale).mean()),
            'mae_ml_kcal':residual.mean(tuple(range(residual.ndim-1))).tolist()}


def run():
    data = Development.load(PREPARED)
    original, _, track = capture.combined.training(data)
    with np.load(capture.combined.folder('gallery')/'training-oof.npz') as p:
        slots = p['slots']
    preparation = capture.OUTPUT/'training-lock.json'
    prior = read_json(preparation)
    chosen = prior['choices']['1'][0]['center']
    considered = capture.window(chosen,1)
    photos, borders, dino_hash = kernels.rgb_inputs(data)
    geometry, cue_info = kernels.checked_moge(sources.DENSE,data,sources.WEIGHT_SHA256)
    features = photos,borders,geometry
    labeled = data.targets[data.train,None].astype(np.float64)
    oof = {k:np.empty_like(original) for k in MODES}
    grouped = []
    for fit, held in data.folds(7):
        find = np.searchsorted(data.train,held)
        r = readouts(data,features,fit,held,considered)
        for name in MODES:
            oof[name][find] = r[name][np.arange(len(find))[:,None],slots[find]]
        grouped.append(find)
    selection = []
    for j, endpoint in enumerate(ENDPOINTS):
        scores = []
        valid = np.isin(slots,considered)
        for control, factor in product(('all-angles','equal-count'), (0.,.125,.25,.5,1.)):
            raw = kernels.transfer(original[...,j],oof[control][...,j],oof['guided'][...,j],factor)
            err = abs(raw-labeled[...,j])-abs(original[...,j]-labeled[...,j])
            d = [float(err[ids][valid[ids]].mean()) for ids in grouped]
            value = float(err[valid].mean())
            scores.append({'endpoint':endpoint,'control':control,'factor':factor,'folds':d,'train_change':value,
                           'allowed':bool(factor==0. or (value<0. and sum(x<0. for x in d)>=4))})
        selection.append({'locked': min((r for r in scores if r['allowed']),key=lambda x:x['train_change']),
                          'best-nonzero':min((r for r in scores if r['factor']),key=lambda x:x['train_change']),
                          'trials':scores})
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock, {'dataset':data.fingerprint,'source_sha256':sha256(__file__),'angle_lock_sha256':sha256(preparation),
                       'source_rgb':dino_hash,'source_depth':cue_info['features_sha256'],'upstream':track,
                       'selection':selection,'photos_per_prediction':1,'historical_test_evaluations':0})
    frozen = capture.current.OUTPUT/'locked-predictions.csv'
    ref = open_ledger(frozen,data)
    fitted = readouts(data,features,data.train,data.val,considered)
    gold = data.targets[data.val,None].astype(np.float64)
    scale = labeled.mean((0,1))
    protected = {'parent':ref}
    for mode in ('locked','best-nonzero'):
        output = ref.copy()
        for endpoint, r in enumerate(selection):
            args = r[mode]
            output[...,endpoint] = kernels.transfer(ref[...,endpoint],fitted[args['control']][...,endpoint],
                                                       fitted['guided'][...,endpoint],args['factor'])
        protected[mode] = output
    regions = {'preferred-single-view':[chosen],'nearby-single-view':considered,
               'one-photo-uniform':np.arange(VIEWS)}
    result = {name:{r:score(gold,v[:,ids],scale) for r,ids in regions.items()} for name,v in (protected|fitted).items()}
    out = OUTPUT/'predictions.npz'
    np.savez_compressed(out, objects=data.val, selected=np.array([chosen]), **(protected|fitted))
    atomic_json(OUTPUT/'results.json', {'lock_sha256':sha256(lock),'image_rows_sha256':sha256(out),'recipes':result,
                                      'development_subjects':len(data.val),'historical_test_evaluations':0})
    print('Guided specialty',result['parent'],result['locked'],result['best-nonzero'],flush=True)


if __name__ == '__main__':
    run()
