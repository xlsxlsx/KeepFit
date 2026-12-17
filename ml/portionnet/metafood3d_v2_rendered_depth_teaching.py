"""Use the original aligned Blender depth images as training answers, then predict from one RGB."""

from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import metafood3d_v2_single_consensus_gain as gain
from . import metafood3d_v2_triposr_readout as support
from . import metafood3d_v2_under25_depth as depth_teacher
from . import metafood3d_v2_virtual_scale_readout as visible
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = support.ensemble.ROOT / 'portionnet-rendered-depth-teaching-v1'
METHODS = ('ordinary', 'median', 'relief', 'not-aligned', 'wrong-food')
REGIONS = 4


def profile(d, coverage):
    center = np.sum(d*coverage, axis=(-1, -2)) / coverage.sum((-1,-2)).clip(1.e-5)
    surface = d-center[..., None, None]
    def spatial_mean(x):
        shape = (*x.shape[:-2], REGIONS, 7, REGIONS, 7)
        return x.reshape(shape).sum((-1,-3)).reshape(*x.shape[:-2], REGIONS**2)
    local = spatial_mean(surface*coverage) / spatial_mean(coverage).clip(.65)
    radius = np.sqrt((np.square(surface)*coverage).sum((-1,-2))/coverage.sum((-1,-2)).clip(1.e-5))
    return np.concatenate((center[..., None], radius[..., None], local.clip(-.5,.5)), -1)


def checked_training_depth(data):
    file = depth_teacher.SCRATCH / 'train-depth-maps.npz'
    with np.load(file, allow_pickle=False) as store:
        if store['fingerprint'].item() != data.fingerprint or store['source'].item() != sha256(depth_teacher.__file__):
            raise ValueError('Original render teacher has changed.')
        shape = (len(data.train), VIEWS, 28, 28)
        return profile(store['depth'].reshape(shape).astype(np.float64),
                       store['support'].reshape(shape).astype(np.float64)/255.), sha256(file)


def features(data):
    ids, cues, proxy, _, sig = visible.inputs(data)
    return ids, cues[:3], proxy, sig


def readout(data, cues, proxies, ids, teacher, f, h):
    fit, held = [np.flatnonzero(np.isin(ids, fold)) for fold in (f,h)]
    if np.intersect1d(f,h).size or not np.isin(f,data.train).all():
        raise ValueError('Learning uses only held-out food groups.')
    image = visible.kernel(cues[0][fit], cues[0][held])
    outline, depth = [support.standardized_kernel(block, fit, held) for block in cues[1:]]
    kfit, ktest = [image[i] + .40*outline[i] + .60*depth[i] for i in (0,1)]
    matrix = kfit.astype(np.float64)
    matrix.flat[::len(matrix)+1] += 1.3
    decomposition = cho_factor(matrix, check_finite=False)
    labels = np.log(data.targets[ids[fit], 0].astype(np.float64))
    front = proxies[fit]
    ordinary = np.exp((ktest @ cho_solve(decomposition, labels-labels.mean()) + labels.mean()).clip(-3.,9.2))
    target = {'ordinary': ordinary}
    diagnostics = {}
    correct, displaced = [teacher[key][fit] for key in ('aligned', 'opposite-view')]
    misplaced = correct[visible.shuffled_group_rows(data, ids[fit])]
    for name, values in (('median',correct[:,:1]),('relief',correct),('not-aligned',displaced),('wrong-food',misplaced)):
        center = values.mean(0)
        density = values.std(0).clip(.003)
        standardized = (values-center)/density
        prediction = center + (ktest @ cho_solve(decomposition, standardized)) * density
        if name in ('relief','not-aligned','wrong-food'):
            diagnostics[name] = prediction
        # Fit the relationship between renderer-derived labels and residual portion size.
        proxy_mean = np.median(front)
        z = np.column_stack((np.ones(len(fit)), front-proxy_mean, standardized))
        fit_reg = np.linalg.solve(z.T@z + np.diag(np.r_[.001, 25., np.full(values.shape[1], 90.)]), z.T@labels)
        raw_offset = z@fit_reg
        query_offset = (np.column_stack((np.ones(len(held)), proxies[held]-proxy_mean, (prediction-center)/density)) @ fit_reg)
        residual = labels-raw_offset
        fitted = query_offset + ktest @ cho_solve(decomposition, residual-residual.mean()) + residual.mean()
        target[name] = np.exp(fitted.clip(-3.,9.2))
    return held, target, diagnostics


def run():
    data = Development.load(PREPARED)
    ids, cues, proxies, inputs_hash = features(data)
    bank, teacher_hash = checked_training_depth(data)
    anchor, parent_provenance = support.training_base(data)
    with np.load(support.ensemble.folder('gallery')/'training-oof.npz') as fit:
        slots = fit['slots']
    answers = {'aligned': bank[np.arange(len(bank))[:,None],slots].reshape(len(anchor),-1),
               'opposite-view': bank[np.arange(len(bank))[:,None],(slots+10)%VIEWS].reshape(len(anchor),-1)}
    truth = data.targets[ids[:len(anchor)],0]
    train_prediction = {k: np.full(len(anchor), np.nan) for k in METHODS}
    teacher_prediction = {k: np.full_like(answers['aligned'],np.nan) for k in METHODS[2:]}
    folds = []
    for fit, held in data.folds(7):
        h, prediction, diagnostic = readout(data, cues, proxies, ids, answers, fit, held)
        folds.append(h)
        for k, p in prediction.items():
            train_prediction[k][h] = p
        for k, p in diagnostic.items():
            teacher_prediction[k][h] = p
    trials = []
    for mode, weight in product(METHODS[1:], (.125,.375,.75,1.)):
        new = visible.visual.transfer(anchor,train_prediction['ordinary'],train_prediction[mode],weight)
        delta = abs(new-truth)-abs(anchor-truth)
        folds_ml = [float(delta[h].mean()) for h in folds]
        large_ml = float(delta[truth>=np.quantile(truth,.75)].mean())
        trials.append({'method':mode, 'weight': weight, 'delta_ml':float(delta.mean()), 'folds':folds_ml, 'large':large_ml,
                       'eligible':bool(mode in ('median','relief') and sum(v<0. for v in folds_ml)>=4 and
                                       delta.mean()<0. and large_ml<=0.)})
    best = sorted((r for r in trials if r['method'] in ('median','relief')),key=lambda r:r['delta_ml'])
    decisions = {'locked':next((r for r in best if r['eligible']),None),'training-best':best[0]}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock, {'dataset':data.fingerprint,'source_sha256':sha256(__file__),'teacher_sha256':teacher_hash,
                       'image_features_sha256':inputs_hash,'parents':parent_provenance,'decisions':decisions,
                       'trials':trials,'historical_test_evaluations':0})
    h, prediction, _ = readout(data,cues,proxies,ids,answers,data.train,data.val)
    ref = open_ledger(gain.OUTPUT/'unit-cap-predictions.csv',data)
    runs = {}
    for name,rule in decisions.items():
        out = ref.copy()
        if rule:
            shape = ref.shape[:2]
            out[...,0] = visible.visual.transfer(ref[...,0],prediction['ordinary'].reshape(shape),
                                                prediction[rule['method']].reshape(shape),rule['weight'])
        path = OUTPUT/(name+'-predictions.csv')
        save_predictions(path,data,out,data.val)
        np.testing.assert_array_equal(out,open_ledger(path,data))
        runs[name] = {'metrics':metrics(data,out,data.val),'paired':paired(data,ref,out),'ledger_sha256':sha256(path)}
    target = answers['aligned']
    observed = {k:{'median_greyscale_units':float(255.*abs(p[:,0]-target[:,0]).mean()),
                   'local_greyscale_units':float(255.*abs(p[:,2:]-target[:,2:]).mean())}
                for k,p in teacher_prediction.items()}
    atomic_json(OUTPUT/'results.json', {'lock_sha256':sha256(lock), 'physical_teacher_oof':observed,
                                       'matched_original_dev_ml':{k:float(abs(p-data.targets[ids[h],0]).mean())
                                                                  for k,p in prediction.items()},
                                       'development':runs,'historical_test_evaluations':0})
    print('Depth label transfer', observed, {k:r['metrics']['selection_score'] for k,r in runs.items()}, flush=True)


if __name__ == '__main__':
    run()
