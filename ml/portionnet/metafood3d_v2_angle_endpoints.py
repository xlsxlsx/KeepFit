"""Cross-fit single-photo angle specialists and route only the volume prediction."""

from itertools import product

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import metafood3d_v2_guided_single_readout as specialist
from . import metafood3d_v2_single_consensus_gain as gain
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


capture = specialist.capture
OUTPUT = capture.OUTPUT.parent / 'portionnet-angle-endpoints-v1'
SEEDS = (7, 37)
WEIGHTS = (0., .125, .25, .5, 1.)
ROUTES = ('preferred-only', 'most-likely', 'probability-mix')


def bank_labels(centers):
    offsets = abs(np.arange(VIEWS)[:, None] - centers)
    return np.minimum(offsets, VIEWS-offsets).argmin(1)


def pose(features, fit, held, centers):
    # Fit the router using original training view slots as auxiliary labels.
    # Each query row contains only that photo's outline and monocular geometry.
    x = np.concatenate((features[1], features[2]), axis=-1)
    classifier = HistGradientBoostingClassifier(max_iter=65, learning_rate=.10, max_leaf_nodes=15,
        l2_regularization=2., min_samples_leaf=36, early_stopping=False, random_state=7)
    classifier.fit(x[fit].reshape(-1, x.shape[-1]), np.tile(bank_labels(centers), len(fit)))
    return classifier.predict_proba(x[held].reshape(-1, x.shape[-1])).reshape(len(held), VIEWS, 4)


def shifts(data, features, fit, held, centers):
    corrections = [None]*4
    for i in (0, 1):
        fit_angles = capture.window(centers[i], 1)
        prediction = specialist.readouts(data, features, fit, held, fit_angles)
        base = np.log1p(prediction['all-angles'][..., 0])
        for bank, arm in ((i, 'guided'), (i+2, 'equal-count')):
            corrections[bank] = (np.log1p(prediction[arm][..., 0])-base).clip(-.5, .5)
    return np.stack(corrections, axis=-1)


def route(kind, corrections, prob):
    if kind == 'fixed-capture':
        return corrections[..., 0]
    if kind == 'preferred-only':
        return corrections[..., 0] * (prob.argmax(-1) == 0)
    if kind == 'most-likely':
        return np.take_along_axis(corrections, prob.argmax(-1)[..., None], axis=-1)[..., 0]
    return (corrections * prob).sum(-1)


def volume(prediction, correction, strength):
    if strength == 0.:
        return prediction.copy()
    return np.expm1(np.log1p(prediction) + strength*correction)


def grouped_changes(changes, inside, folds):
    n = inside.sum(1)
    represented = n > 0
    delta = (changes*inside).sum(1)/np.maximum(n, 1)
    fold = [float(delta[ix[represented[ix]]].mean()) for ix in folds]
    return {'mean_ml':float(delta[represented].mean()), 'fold_ml':fold,
            'improved_folds':sum(x < 0. for x in fold),
            'without_best_gain_ml':float(np.sort(delta[represented])[1:].mean()),
            'foods':int(represented.sum())}


def choose(parent, target, slots, centers, folds, oof, conditional):
    inside = np.isin(slots, capture.window(centers[0], 1)) if conditional else np.ones_like(slots, dtype=bool)
    names = ('fixed-capture',) if conditional else ROUTES
    candidates = []
    for method, strength in product(names, WEIGHTS):
        reports = []
        for seed in SEEDS:
            correction, prob = oof[seed]
            fitted = volume(parent, route(method, correction, prob), strength)
            change = abs(fitted-target) - abs(parent-target)
            reports.append(grouped_changes(change, inside, folds[seed]))
        allowed = strength==0. or all(r['improved_folds'] >= 4 and r['without_best_gain_ml'] < 0. for r in reports)
        candidates.append({'method':method,'strength':strength,'eligible':bool(allowed),'fold_runs':reports,
                           'mean_ml':float(np.mean([r['mean_ml'] for r in reports]))})
    return {'locked':min((k for k in candidates if k['eligible']),key=lambda k:k['mean_ml']),
            'training-best-nonzero':min((k for k in candidates if k['strength']),key=lambda k:k['mean_ml']),
            'trials':candidates}


def summarize(baseline, estimated, true, norm, at, samples):
    old = abs(baseline[:, at] - true).mean(1)
    new = abs(estimated[:, at] - true).mean(1)
    delta = ((new-old)/norm).mean(1)*100.
    return {'score':float((new/norm).mean()*100.),'mae_ml_kcal':new.mean(0).tolist(),
            'delta_pp':float(delta.mean()),'ci95_pp':np.quantile(delta[samples].mean(1),(.025,.975)).tolist(),
            'improved_equal_worse':[int((delta < -1.e-8).sum()),int((abs(delta) <= 1.e-8).sum()),int((delta > 1.e-8).sum())]}


def run():
    data = Development.load(PREPARED)
    base, donors, receipts = capture.combined.training(data)
    fusion = read_json(capture.combined.OUTPUT/'training-lock.json')['selection']['balanced'][0]
    if read_json(gain.OUTPUT/'training-lock.json')['decisions']['unit-cap'][0]['config'] is not None:
        raise ValueError('The current reference now has a further volume adjustment.')
    parent = capture.combined.candidate(base, donors, 0, fusion)
    with np.load(capture.combined.folder('gallery')/'training-oof.npz') as rows:
        slots = rows['slots']
    angle_file = capture.OUTPUT/'training-lock.json'
    center = read_json(angle_file)['choices']['1'][0]['center']
    centers = (center+np.arange(4)*5)%VIEWS
    rgb, outline, rgb_hash = specialist.kernels.rgb_inputs(data)
    geometry, source = specialist.kernels.checked_moge(specialist.sources.DENSE, data, specialist.sources.WEIGHT_SHA256)
    features = (rgb, outline, geometry)
    y = data.targets[data.train, :1].astype(np.float64)
    folds, oof = {}, {}
    for seed in SEEDS:
        folds[seed] = []
        move = np.empty((*slots.shape, 4))
        prob = np.empty_like(move)
        for fit, held in data.folds(seed):
            h = np.searchsorted(data.train, held)
            select = (np.arange(len(held))[:, None], slots[h])
            move[h] = shifts(data, features, fit, held, centers)[select]
            prob[h] = pose(features, fit, held, centers)[select]
            folds[seed].append(h)
        oof[seed] = move, prob
        print('Completed held training foods', seed, flush=True)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    training_path = OUTPUT/'training-oof.npz'
    np.savez_compressed(training_path, ids=data.train, slots=slots, parent_volume=parent,
                        **{f'{s}-{k}':v for s in SEEDS for k,v in zip(('move','prob'),oof[s],strict=True)})
    choices = {k:choose(parent,y,slots,centers,folds,oof,flag) for k,flag in [('fixed',True),('automatic',False)]}
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock, {'dataset':data.fingerprint,'source_sha256':sha256(__file__),
        'angle_lock_sha256':sha256(angle_file),'sources':receipts,'rgb_sha256':rgb_hash,
        'geometry_sha256':source['features_sha256'],'training_oof_sha256':sha256(training_path),
        'fold_seeds':SEEDS,'choices':choices,'bank_centers':centers.tolist(),'energy_model':'frozen',
        'fixed_window':[int(s) for s in capture.window(center,1)],'held_photos_in_tuning':0,
        'training_route_accuracy':{s:float((oof[s][1].argmax(-1)==bank_labels(centers)[slots]).mean()) for s in SEEDS}})
    ledger = capture.current.OUTPUT/'locked-predictions.csv'
    if sha256(ledger) != read_json(capture.current.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Changed current reference.')
    ref = specialist.open_ledger(ledger,data)
    move = shifts(data,features,data.train,data.val,centers)
    prob = pose(features,data.train,data.val,centers)
    reports = {'reference':ref}
    for name, options in choices.items():
        for role in ('locked','training-best-nonzero'):
            rule = options[role]
            pred = ref.copy()
            pred[..., 0] = volume(ref[..., 0], route(rule['method'],move,prob),rule['strength'])
            reports[f'{name}-{role}'] = pred
    prior = specialist.OUTPUT/'predictions.npz'
    if sha256(prior) != read_json(specialist.OUTPUT/'results.json')['image_rows_sha256']:
        raise ValueError('Previous joint specialty changed.')
    with np.load(prior) as archive:
        np.testing.assert_array_equal(archive['objects'],data.val)
        np.testing.assert_array_equal(archive['parent'],ref)
        reports['previous-both-endpoints'] = archive['locked']
        cross = ref.copy()
        cross[..., 0] = archive['locked'][..., 0]
        reports['post-hoc-volume-only'] = cross
    random = np.random.default_rng(219).integers(0,len(ref),(16000,len(ref)))
    norm = data.targets[data.train].astype(np.float64).mean(0)
    query_y = data.targets[data.val, None].astype(np.float64)
    scope = {'fixed':[center],'nearby3':capture.window(center,1),'nearby5':capture.window(center,2),'uniform':np.arange(VIEWS)}
    results = {name:{group:summarize(ref,pred,query_y,norm,at,random) for group,at in scope.items()} for name,pred in reports.items()}
    path = OUTPUT/'predictions.npz'
    np.savez_compressed(path, ids=data.val, centers=centers, photo_route_prob=prob, volume_shifts=move, **reports)
    atomic_json(OUTPUT/'results.json', {'lock_sha256':sha256(lock),'predictions_sha256':sha256(path),'parent_sha256':sha256(ledger),
        'panel':results,'development_foods':len(ref),'route_accuracy':float((prob.argmax(-1)==bank_labels(centers)).mean()),
        'test_evaluations':0})
    print({k:[r['score'] for r in v.values()] for k,v in results.items()},flush=True)


if __name__ == '__main__':
    run()
