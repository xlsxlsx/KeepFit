"""Learn to calibrate the thickness and fill of a predicted object using real training scans."""

from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import metafood3d_v2_triposr_readout as tripo
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = tripo.OUTPUT.parent / 'portionnet-triposr-calibration-v1'
MODES = ('original', 'learned-shape', 'with-reconstruction', 'mismatched-train-shape', 'size-only')
COEFFICIENTS = np.array([1., -.5, 1.])


def label_geometry(data, specimens):
    archive = data.root/'geometry.npz'
    if sha256(archive) != read_json(data.root/'dataset.json')['cache_sha256'][archive.name]:
        raise ValueError('The original scan data changed.')
    with np.load(archive, allow_pickle=False) as store:
        xyz = store['points'][data.view_indices[specimens,0]//VIEWS].astype(np.float64)
    xyz -= xyz.mean(1,keepdims=True)
    _, axes = np.linalg.eigh(xyz.transpose(0,2,1)@xyz)
    length = np.sort(np.ptp(xyz@axes,axis=1),axis=1)
    fit, _ = tripo.teachers(data,specimens)
    ratios = np.log(length[:,:2]/length[:,2:])
    return np.column_stack((ratios,fit[:,1]))


def selection_matrices(data, ids, fit, held, features):
    f,h = (np.flatnonzero(np.isin(ids,group)) for group in (fit,held))
    if np.intersect1d(fit,held).size or not np.isin(fit,data.train).all():
        raise ValueError('A held food leaked into the fitted shape.')
    appear = tripo.visible.kernel(features[0][f],features[0][h])
    outline, range_depth, reconstruction = (tripo.standardized_kernel(feat,f,h) for feat in features[1:])
    simple = tuple(a+.40*b+.42*c for a,b,c in zip(appear,outline,range_depth,strict=True))
    augmented = tuple(b+.36*r for b,r in zip(simple,reconstruction,strict=True))
    return f,h,simple,augmented


def regress(gram, transmitted, truth, penalty=1.35):
    matrix = gram.astype(np.float64).copy()
    matrix.flat[::len(matrix)+1] += penalty
    center = truth.mean(0)
    coeff = cho_solve(cho_factor(matrix),truth-center)
    return center + transmitted@coeff


def forecast(data, ids, features, shapes, fit, held):
    f,h,standard,enhanced = selection_matrices(data,ids,fit,held,features)
    labels = np.log(data.targets[ids[f],0].astype(np.float64))
    descriptors = shapes[ids[f]]
    shuffled = descriptors[tripo.visible.shuffled_group_rows(data,ids[f])]
    foreground = 1.5*features[1][:,0]
    out = {'original':regress(*standard,labels)}
    diagnostics = {}
    for name, xy, target in (('learned-shape',standard,descriptors),('with-reconstruction',enhanced,descriptors),
                             ('mismatched-train-shape',enhanced,shuffled),('size-only',standard,None)):
        if target is None:
            physical = foreground[f]
            predicted = foreground[h]
        else:
            proportion = regress(*xy,target,penalty=2.0)
            physical = foreground[f] + target@COEFFICIENTS
            predicted = foreground[h] + proportion@COEFFICIENTS
            diagnostics[name] = proportion
        # Use training views to learn the global sensitivity of volume to a normalized shape.
        centered = physical-physical.mean()
        scale = np.clip((centered@(labels-labels.mean()))/(centered@centered+25.),.25,1.5)
        out[name] = scale*predicted + regress(*standard,labels-scale*physical)
    return h,{k:np.exp(v.clip(-3.,9.2)) for k,v in out.items()},diagnostics


def run():
    data = Development.load(PREPARED)
    ids, images, _, proof = tripo.shape_inputs(data,tripo.OUTPUT/'shapes.npz')
    geometry = np.full((len(data.objects),3),np.nan)
    geometry[data.train] = label_geometry(data,data.train)
    base, signature = tripo.training_base(data)
    actual = data.targets[ids[:len(base)],0]
    scores = {(a,s):[] for a,s in product(MODES[1:],tripo.STEPS)}
    loss_table = []
    for seed in tripo.SEEDS:
        oof = {m:np.empty(len(base)) for m in MODES}
        validation = []
        for fit,held in data.folds(seed):
            h,vals,_ = forecast(data,ids,images,geometry,fit,held)
            validation.append(h)
            for name in vals:
                oof[name][h] = vals[name]
        loss_table.append({name:float(abs(v-actual).mean()) for name,v in oof.items()})
        for (mode, step), table in scores.items():
            aligned = oof['learned-shape'] if mode=='with-reconstruction' else oof['original']
            v = tripo.visible.visual.transfer(base,aligned,oof[mode],step)
            err = abs(v-actual)-abs(base-actual)
            bins = [float(err[h].mean()) for h in validation]
            table.append({'mean':float(err.mean()),'folds':bins,'tail':float(err[actual>=np.quantile(actual,.75)].mean())})
    choices = []
    for (name,s), rows in scores.items():
        allowed = name != 'mismatched-train-shape' and all(r['mean']<0 and r['tail']<=0. and
                                                          sum(v<0. for v in r['folds'])>=4 for r in rows)
        choices.append({'mode':name,'step':s,'auth':allowed,
                        'delta':float(np.mean([r['mean'] for r in rows])),'splits':rows})
    options = sorted((r for r in choices if r['mode']!='mismatched-train-shape'),key=lambda r:r['delta'])
    best = {'locked':next((r for r in options if r['auth']),None),'training-best':options[0]}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'geometry':sha256(data.root/'geometry.npz'),
                      'inputs':proof,'reference':signature,'choices':best,'all_trials':choices,'oof_ml':loss_table,
                      'historical_test_evaluations':0})
    h, prediction, diag = forecast(data,ids,images,geometry,data.train,data.val)
    true = data.targets[ids[h],0]
    truth_geom = label_geometry(data,data.val)
    diag_true = np.repeat(truth_geom,VIEWS,axis=0)
    ratio = np.exp(diag_true[:,0])
    physical = {'constant':float(abs(ratio-np.median(np.exp(geometry[data.train,0]))).mean())}
    for name,val in diag.items():
        physical[name] = float(abs(np.exp(val[:,0])-ratio).mean())
    ledger = tripo.latest.OUTPUT/'locked-predictions.csv'
    ref = open_ledger(ledger,data)
    results = {}
    for name,rule in best.items():
        pred = ref.copy()
        if rule:
            mode = rule['mode']
            old = prediction['learned-shape' if mode=='with-reconstruction' else 'original']
            pred[...,0] = tripo.visible.visual.transfer(ref[...,0],old.reshape(ref.shape[:2]),
                                                       prediction[mode].reshape(ref.shape[:2]),rule['step'])
        path = OUTPUT/(name+'-predictions.csv')
        save_predictions(path,data,pred,data.val)
        np.testing.assert_array_equal(pred,open_ledger(path,data))
        results[name] = {'metrics':metrics(data,pred,data.val),'paired':paired(data,ref,pred),'ledger_sha256':sha256(path)}
    atomic_json(OUTPUT/'results.json',{'training_lock_sha256':sha256(lock),'short_axis_ratio_mae':physical,
                                      'matched_volume_ml':{k:float(abs(v-true).mean()) for k,v in prediction.items()},
                                      'fixed_development':results,'historical_test_evaluations':0})
    print('Calibrated closed shape', physical,{k: v['metrics']['selection_score'] for k,v in results.items()},flush=True)


if __name__ == '__main__':
    run()
