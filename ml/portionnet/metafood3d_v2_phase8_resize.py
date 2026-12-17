"""Fit fixed single-view portion readouts and compare matched input-scale changes."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_moge_capacity as kernels
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_phase8_resize_features import OUTPUT, VARIANTS, index
from .metafood3d_v2_under30 import Development, PREPARED, save_predictions


RECIPES = {'full-outline': (('full',), .4, False), 'full-only': (('full',), 0., False),
           'foreground-only': (('part',), 0., False), 'combined': (('full', 'part'), .4, False),
           'augmented-full-outline': (('full',), .4, True),
           'augmented-foreground': (('part',), 0., True), 'augmented-combined': (('full', 'part'), .4, True)}
BASE = 'full-outline'
MIXES = {'resample-average': [1, 2], 'zoom-average': [3, 4]}
WEIGHTS = (.25, .5, 1.)


def cache(data, output, split):
    path = output / f'{split}-features.npz'
    info = read_json(output / f'{split}-features.json')
    if (info['dataset'] != data.fingerprint or info['sha256'] != sha256(path)
            or info['variant_order'] != list(VARIANTS) or info['test_evaluations'] != 0):
        raise ValueError('Feature source does not match the fixed resize experiment.')
    ids, slots = index(data, split)
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        np.testing.assert_array_equal(archive['slots'], slots)
        np.testing.assert_array_equal(archive['frames'], data.view_indices[ids[:, None], slots].ravel())
        banks = {key: archive[key].reshape(len(VARIANTS), *slots.shape, -1) for key in ('full', 'part', 'outline')}
        zoom = archive['zoom'].reshape(len(VARIANTS), *slots.shape)
    return banks, zoom, info


def training_views(values, augmented):
    block = values if augmented else values[:1]
    return block.transpose(1, 0, 2, 3).reshape(block.shape[1], -1, block.shape[-1])


def visual_kernel(known, query):
    center = known.mean((0, 1))
    x = kernels.unit(known.mean(1) - center)
    y = kernels.unit(query.reshape(-1, query.shape[-1]) - center)

    def similarity(a, b):
        dot = a @ b.T
        return dot + np.exp(3. * (dot - 1.))

    return similarity(x, x), similarity(y, x)


def outline_kernel(known, query):
    center = np.quantile(known.reshape(-1, known.shape[-1]), (.05, .5, .95), axis=0).astype(np.float32)
    spread = ((center[2] - center[0]) / 3.2897).clip(.025)
    normalize = lambda x: ((x - center[1]) / spread).clip(-5., 5.)
    x = np.median(normalize(known), axis=1)
    y = normalize(query.reshape(-1, query.shape[-1]))

    def similarity(a, b):
        dot = (a @ b.T) / a.shape[1]
        distance = (np.square(a).mean(1, keepdims=True) + np.square(b).mean(1) - 2 * dot).clip(0.)
        return .25 * dot + np.exp(-.65 * distance)

    return similarity(x, x), similarity(y, x)


def forecasts(known, query, target):
    combinations = {}
    ready = {}
    for name, (signals, outline, augment) in RECIPES.items():
        fit, held = 0., 0.
        for key, weight, kernel in [(key, 1 / len(signals), visual_kernel) for key in signals] + ([('outline', outline, outline_kernel)] if outline else []):
            if (key, augment) not in ready:
                ready[key, augment] = kernel(training_views(known[key], augment), query[key])
            g, h = ready[key, augment]
            fit, held = fit + weight * g, held + weight * h
        values, _ = kernels.readout(fit, held, np.log1p(target))
        combinations[name] = np.expm1(values.clip(0., 9.3)).reshape(*query['outline'].shape[:3], 2)
    return combinations


def score(p, actual, denominator):
    errors = np.abs(p - actual[:, None, :])
    mae = errors.mean((0, 1))
    return {'mae_ml_kcal': mae.tolist(), 'composite_pct': float(100 * (mae / denominator).mean())}


def drift(p, anchor, denominator):
    delta = p - anchor
    absolute = np.abs(delta)
    return {'mean_abs_ml_kcal': absolute.mean((0, 1)).tolist(), 'signed_mean_ml_kcal': delta.mean((0, 1)).tolist(),
            'median_abs_pct_of_original': (100 * np.median(absolute / anchor.clip(1.), axis=(0, 1))).tolist(),
            'normalized_mean_abs_pp': float(100 * (absolute / denominator).mean())}


def comparison(panel, actual, denominator):
    scores = {k: score(x, actual, denominator) for k, x in zip(VARIANTS, panel, strict=True)}
    deviation = {k: drift(x, panel[0], denominator) for k, x in zip(VARIANTS[1:], panel[1:], strict=True)}
    return {'scores': scores, 'drift_from_original': deviation,
            'average_zoom_drift_pp': float(np.mean([deviation[k]['normalized_mean_abs_pp'] for k in VARIANTS[3:]])),
            'worst_transformed_composite_pct': max(scores[k]['composite_pct'] for k in VARIANTS[1:])}


def oof(data, train):
    size = train['outline'].shape[:3]
    predictions = {name: np.full((*size, 2), np.nan) for name in RECIPES}
    y = data.targets[data.train].astype(np.float64)
    for fit, held in data.folds(kernels.SEED):
        a, b = (np.searchsorted(data.train, i) for i in (fit, held))
        panel = forecasts({k: v[:, a] for k, v in train.items()}, {k: v[:, b] for k, v in train.items()}, y[a])
        for name, value in panel.items():
            predictions[name][:, b] = value
    if not all(np.isfinite(x).all() for x in predictions.values()):
        raise ValueError('The predictions must cover all three aligned views for every training specimen.')
    return predictions


def blend(panel, name, amount):
    return (1. - amount) * panel[0] + amount * panel[MIXES[name]].mean(0)


def select(data, oof_predictions, scale):
    y = data.targets[data.train].astype(np.float64)
    tables = {k: comparison(v, y, scale) for k, v in oof_predictions.items()}
    baseline = tables[BASE]
    eligible = [k for k, v in tables.items() if v['scores']['original']['composite_pct'] <= baseline['scores']['original']['composite_pct']
                and v['worst_transformed_composite_pct'] <= baseline['worst_transformed_composite_pct']
                and v['average_zoom_drift_pp'] <= baseline['average_zoom_drift_pp']]
    best = min(eligible, key=lambda k: tables[k]['average_zoom_drift_pp'])
    a = baseline['scores']['original']['composite_pct']
    mixes = [{'recipe': name, 'strength': 0., 'composite_pct': a} for name in MIXES]
    for name in MIXES:
        for amount in WEIGHTS:
            result = score(blend(oof_predictions[BASE], name, amount), y, scale)
            mixes.append({'recipe': name, 'strength': amount, 'composite_pct': result['composite_pct']})
    chosen = min(mixes, key=lambda x: x['composite_pct'])
    return best, chosen, tables, mixes


def run(stage, output):
    data = Development.load(PREPARED)
    known, _, known_info = cache(data, output, 'train')
    y = data.targets[data.train].astype(np.float64)
    scale = y.mean(0)
    lock_path = output / 'training-lock.json'
    evidence = {'script_sha256': sha256(__file__), 'dataset': data.fingerprint, 'feature_sha256': known_info['sha256'],
                'checkpoint_sha256': known_info['checkpoint_sha256'], 'test_evaluations': 0,
                'train_objects': len(data.train), 'train_original_images': int(known_info['rows_per_variant'])}
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        robust, mix, tables, blends = select(data, oof(data, known), scale)
        atomic_json(lock_path, {**evidence, 'robust_choice': robust, 'mixture_choice': mix,
                                'training_only': tables, 'blends': blends, 'development_evaluations': 0})
        print(f'Training locked readout {robust}; mixture {mix}.', flush=True)
        return
    lock = read_json(lock_path)
    if any(lock[k] != v for k, v in evidence.items()):
        raise ValueError('The training protocol changed before evaluation.')
    observed, zooms, observed_info = cache(data, output, 'dev')
    if any(observed_info[k] != known_info[k] for k in ('source_sha256', 'checkpoint_sha256', 'precision', 'variant_order')):
        raise ValueError('The development extraction protocol differs from training.')
    target = data.targets[data.val].astype(np.float64)
    panels = forecasts(known, observed, y)
    results = {k: comparison(v, target, scale) for k, v in panels.items()}
    rule = lock['mixture_choice']
    tta = blend(panels[BASE], rule['recipe'], rule['strength'])
    masks = np.isclose(zooms[4], 1.25)
    report = {'development_objects': len(data.val), 'images_per_variant': observed_info['rows_per_variant'],
              'feature_sha256': observed_info['sha256'], 'training_lock_sha256': sha256(lock_path), 'test_evaluations': 0,
              'achieved_zoom': {VARIANTS[4]: {'full_1_25_images': int(masks.sum()), 'no_available_zoom_images': int((zooms[4] == 1.).sum()),
                                              'median_zoom': float(np.median(zooms[4])), 'mean_zoom': float(zooms[4].mean())}},
              'median_foreground_area_ratio': dict(zip(VARIANTS, np.median(np.exp(observed['outline'][..., 0]
                    - observed['outline'][0, ..., 0]), axis=(1, 2)).tolist(), strict=True)),
              'locked_same_image_averaging_original': {**rule, 'development': score(tta, target, scale)},
              'results': results, 'archive_sha256': '', 'ledger_sha256': {}}
    separate = output / 'development-predictions.npz'
    if separate.exists():
        raise FileExistsError(separate)
    np.savez(separate, ids=data.val, frames=data.view_indices[data.val], effective_zoom=zooms, mixture=tta, **panels)
    report['archive_sha256'] = sha256(separate)
    for name in dict.fromkeys((BASE, lock['robust_choice'])):
        for variant, prediction in zip(VARIANTS, panels[name], strict=True):
            ledger = output / f'{name}-{variant}.csv'
            save_predictions(ledger, data, prediction, data.val)
            np.testing.assert_array_equal(open_ledger(ledger, data), prediction)
            report['ledger_sha256'][ledger.name] = sha256(ledger)
    atomic_json(output / 'results.json', report)
    print(f"Readout tests {results[BASE]}; robust {lock['robust_choice']}; mixture {report['locked_same_image_averaging_original']}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
