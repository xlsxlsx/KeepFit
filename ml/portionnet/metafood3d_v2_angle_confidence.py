"""Check whether a conservative one-photo pose probability can gate a volume correction."""

from itertools import product

import numpy as np

from . import metafood3d_v2_angle_endpoints as study
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


def correction(delta, probability, threshold, sign):
    # Uniform confidence assigns 1/4 to this one bank. Above threshold give
    # gradually more of the preselected specialty to more recognizable views.
    share = ((probability[...,0]-threshold)/(1.-threshold)).clip(0.,1.)
    step = delta[...,0]
    active = {'up':step > 0., 'down':step < 0., 'both':True}[sign]
    return share*step*active


def run():
    data = Development.load(PREPARED)
    root = study.OUTPUT
    old = root/'training-lock.json'
    cert = read_json(old)
    inputs = root/'training-oof.npz'
    if sha256(inputs) != cert['training_oof_sha256'] or cert['dataset'] != data.fingerprint:
        raise ValueError('Training rows do not match the signed one-photo forecasts.')
    trials = []
    truth = data.targets[data.train,:1].astype(np.float64)
    with np.load(inputs) as rows:
        np.testing.assert_array_equal(data.train,rows['ids'])
        slots, parent = rows['slots'], rows['parent_volume']
        for threshold,sign in product((.25,.50,.75),('both','up','down')):
            records = []
            for seed in study.SEEDS:
                drift = correction(rows[f'{seed}-move'],rows[f'{seed}-prob'],threshold,sign)
                pred = study.volume(parent,drift,.25)
                change = abs(pred-truth)-abs(parent-truth)
                fold = [np.searchsorted(data.train,h) for _,h in data.folds(seed)]
                records.append(study.grouped_changes(change,np.ones_like(slots,dtype=bool),fold))
            eligible = all(r['improved_folds']>=4 and r['without_best_gain_ml']<0 for r in records)
            trials.append({'threshold':threshold,'sign':sign,'mean_ml':np.mean([r['mean_ml'] for r in records]),
                           'runs':records,'eligible':eligible})
    allowed = [r for r in trials if r['eligible'] and r['mean_ml']<0]
    lock = root/'confidence-training-lock.json'
    selected = {'locked':min(allowed,key=lambda r:r['mean_ml']) if allowed else None,
                'training-best':min(trials,key=lambda r:r['mean_ml'])}
    atomic_json(lock,{'source_sha256':sha256(__file__),'previous_training_sha256':sha256(old),
        'choices':selected,'trials':trials,'development_labels_in_tuning':0,'other_endpoint':'unchanged kcal'})
    path,receipt = root/'predictions.npz',read_json(root/'results.json')
    if sha256(path)!=receipt['predictions_sha256']:
        raise ValueError('Changed development file.')
    gold = data.targets[data.val,None].astype(np.float64)
    norm = data.targets[data.train].astype(np.float64).mean(0)
    with np.load(path) as spec:
        np.testing.assert_array_equal(data.val,spec['ids'])
        center = spec['centers'][0]
        scope = {'fixed':[center],'nearby3':study.capture.window(center,1),'uniform':np.arange(VIEWS)}
        ref = spec['reference']
        samples = np.random.default_rng(219).integers(0,len(ref),(16000,len(ref)))
        results, predictions = {}, {}
        for role, rule in selected.items():
            out = ref.copy()
            if rule is not None:
                d = correction(spec['volume_shifts'],spec['photo_route_prob'],rule['threshold'],rule['sign'])
                out[...,0] = study.volume(ref[...,0],d,.25)
            results[role] = {k:study.summarize(ref,out,gold,norm,ix,samples) for k,ix in scope.items()}
            predictions[role] = out
        artifact = root/'confidence-predictions.npz'
        np.savez_compressed(artifact,ids=data.val,**predictions)
    atomic_json(root/'confidence-results.json',{'rows_sha256':sha256(artifact),'lock_sha256':sha256(lock),
        'results':results,'historical_test_evaluations':0})
    print({k:None if v is None else (v['threshold'],v['sign'],v['mean_ml']) for k,v in selected.items()},results,flush=True)


if __name__ == '__main__':
    run()
