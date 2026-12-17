"""Train a single-image readout with equal-label resize pairs and a consistency loss."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase8_resize as source
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase9-resize-pairs-v1')
DATA_WEIGHT = (0., .25, 1.)
CONSISTENCY = (0., .125, .5, 2., 8.)
RIDGE = (.3, 1., 3.)
LINKS = ('log', 'sqrt')
TRIALS = [(a, p, l) for a in DATA_WEIGHT for p in CONSISTENCY for l in RIDGE]
CONFIGURATIONS = [(a, p, l, mode) for a, p, l in TRIALS for mode in LINKS]


def image_design(known, query):
    # Use training specimens as Nyström landmarks. All raw and transformed
    # patches are scored against the same representation and learned regressor.
    gram, train, held = 0., 0., 0.
    channels = [('full', .5, source.visual_kernel), ('part', .5, source.visual_kernel),
                ('outline', .4, source.outline_kernel)]
    for key, weight, kernel in channels:
        originals = source.training_views(known[key], False)
        g, k = kernel(originals, known[key])
        _, q = kernel(originals, query[key])
        gram += weight * g
        train += weight * k
        held += weight * q
    eig, basis = np.linalg.eigh(gram.astype(np.float64))
    usable = eig > eig.max() * 1.e-7
    transform = (basis[:, usable] / np.sqrt(eig[usable])).astype(np.float32)
    shape = known['full'].shape[:3]
    train = (train @ transform).reshape(*shape, -1)
    held = held @ transform
    return train, held


def forecast(known, query, truth, configurations):
    train, held = image_design(known, query)
    classes = len(truth)
    fit_views = train.shape[2]
    size = train.shape[-1]
    trials = list(dict.fromkeys(config[:3] for config in configurations))
    normalize = truth.mean(0)
    fit_truth = np.concatenate((np.log1p(truth), np.sqrt(truth / normalize)), axis=1)
    fit_truth = np.repeat(fit_truth, fit_views, axis=0)
    x = train.reshape(len(source.VARIANTS), -1, size).astype(np.float64)
    del train
    n = x.shape[1]
    orig = x[0]
    perturbed = x[1:].reshape(-1, size)
    orig_ll = orig.T @ orig / n
    aug_ll = perturbed.T @ perturbed / len(perturbed)
    orig_rhs = orig.T @ fit_truth / n
    aug_rhs = x[1:].mean(0).T @ fit_truth / n
    orig_mean = orig.mean(0)
    aug_mean = perturbed.mean(0)
    target_mean = fit_truth.mean(0)
    # Pair losses eliminate the intercept. The transformed view itself still
    # contributes full ground-truth supervision under the augmentation term.
    difference = (x[1:] - orig).reshape(-1, size)
    consistency = difference.T @ difference / len(difference)
    identity = np.eye(size) / classes
    weights = {}
    biases = {}
    for data_weight, pair_weight, ridge in trials:
        fraction = data_weight / (1. + data_weight)
        center = (1. - fraction) * orig_mean + fraction * aug_mean
        covariance = (1. - fraction) * orig_ll + fraction * aug_ll - np.outer(center, center)
        rhs = (1. - fraction) * orig_rhs + fraction * aug_rhs - np.outer(center, target_mean)
        coef = np.linalg.solve(covariance + pair_weight * consistency + ridge * identity, rhs)
        weights[data_weight, pair_weight, ridge] = coef
        biases[data_weight, pair_weight, ridge] = target_mean - center @ coef
    estimates = (held @ np.column_stack(tuple(weights.values())) + np.concatenate(tuple(biases.values())))
    estimates = estimates.reshape(*query['full'].shape[:3], len(trials), 4)
    outputs = {}
    for configuration in configurations:
        i = trials.index(configuration[:3])
        if configuration[-1] == 'log':
            outputs[configuration] = np.expm1(estimates[..., i, :2].clip(0., 9.3))
        else:
            outputs[configuration] = np.square(estimates[..., i, 2:].clip(0.)) * normalize
    return outputs


def row_name(config):
    a, p, r, link = config
    return f'augmentation{a:g}-pairs{p:g}-ridge{r:g}-{link}'


def model_cards(outputs, truth, denoms):
    return {key: source.comparison(value, truth, denoms) for key, value in outputs.items()}


def oof(data, features, targets):
    oof = {config: np.full((*features['full'].shape[:3], 2), np.nan) for config in CONFIGURATIONS}
    for fold, (fit, held) in enumerate(data.folds(source.kernels.SEED), start=1):
        f, h = (np.searchsorted(data.train, x) for x in (fit, held))
        predictions = forecast({k: v[:, f] for k, v in features.items()}, {k: v[:, h] for k, v in features.items()},
                               targets[f], CONFIGURATIONS)
        for config, panel in predictions.items():
            oof[config][:, h] = panel
        print(f'Fold {fold}/5, {len(h)} held objects, {len(CONFIGURATIONS)} readout settings.', flush=True)
    if not all(np.isfinite(x).all() for x in oof.values()):
        raise ValueError('Every fit must score all held RGBs.')
    return oof


def choose(results):
    def criteria(config):
        row = results[config]
        return (row['scores']['original']['composite_pct'], row['worst_transformed_composite_pct'],
                row['average_zoom_drift_pp'])

    def best_worst(options):
        return min(options, key=lambda key: (criteria(key)[1], criteria(key)[0]), default=None)

    controls = [k for k in results if not k[1]]
    paired = [k for k in results if k[1]]
    original = min((k for k in controls if not k[0]), key=criteria)
    augmented = best_worst([k for k in controls if k[0]])
    minimax = best_worst(paired)
    eligible = [k for k in paired if all(x <= y for x, y in zip(criteria(k), criteria(original), strict=True))]
    balanced = min(paired, key=lambda key: .5 * sum(criteria(key)[:2]))
    return {'original-only': original, 'augmentation-only': augmented, 'paired-minimax': minimax,
            'paired-no-original-regression': best_worst(eligible), 'paired-balanced': balanced,
            'paired-minimax-zero-consistency': (minimax[0], 0., *minimax[2:])}


def run(stage):
    data = Development.load(PREPARED)
    original, _, info = source.cache(data, source.OUTPUT, 'train')
    targets = data.targets[data.train].astype(np.float64)
    denominators = targets.mean(0)
    lock = OUTPUT / 'training-lock.json'
    signature = {'script_sha256': sha256(__file__), 'dataset': data.fingerprint, 'training_features_sha256': info['sha256'],
                 'checkpoint_sha256': info['checkpoint_sha256'], 'test_evaluations': 0,
                 'images_per_inference': 1, 'training_objects': len(data.train), 'training_original_images': info['rows_per_variant']}
    if stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        train_results = model_cards(oof(data, original, targets), targets, denominators)
        selected = choose(train_results)
        atomic_json(lock, {**signature, 'selected': selected, 'training_only': {row_name(k): v for k, v in train_results.items()},
                           'development_evaluations': 0})
        print(f'Training choices {selected}.', flush=True)
        return

    plan = read_json(lock)
    if any(plan[k] != v for k, v in signature.items()):
        raise ValueError('The readout, training archive, or checkpoint changed.')
    query, _, query_info = source.cache(data, source.OUTPUT, 'dev')
    if query_info['source_sha256'] != info['source_sha256'] or query_info['checkpoint_sha256'] != info['checkpoint_sha256']:
        raise ValueError('The original transformation protocol changed between splits.')
    estimator_map = {name: tuple(k) for name, k in plan['selected'].items() if k}
    predictions = forecast(original, query, targets, tuple(dict.fromkeys(estimator_map.values())))
    scored = {name: predictions[key] for name, key in estimator_map.items()}
    actual = data.targets[data.val].astype(np.float64)
    results = model_cards(scored, actual, denominators)
    archive = OUTPUT / 'development-predictions.npz'
    if archive.exists():
        raise FileExistsError(archive)
    np.savez(archive, ids=data.val, frames=data.view_indices[data.val], **scored)
    digests = {}
    for name, panel in scored.items():
        for variant, array in zip(source.VARIANTS, panel, strict=True):
            path = OUTPUT / f'{name}-{variant}.csv'
            save_predictions(path, data, array, data.val)
            digests[path.name] = sha256(path)
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock), 'development_features_sha256': query_info['sha256'],
                'archive_sha256': sha256(archive), 'ledger_sha256': digests, 'development_images_per_variant': query_info['rows_per_variant'],
                'development_objects': len(data.val), 'development_evaluations': len(scored), 'test_evaluations': 0,
                'old_phase8_readout': read_json(source.OUTPUT / 'results.json')['results'][source.BASE], 'selected': plan['selected'],
                'results': results})
    for name, r in results.items():
        print(name, f"original {r['scores']['original']['composite_pct']:.5f}%, worst {r['worst_transformed_composite_pct']:.5f}%, "
                    f"zoom drift {r['average_zoom_drift_pp']:.5f} pp.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    run(p.parse_args().stage)
