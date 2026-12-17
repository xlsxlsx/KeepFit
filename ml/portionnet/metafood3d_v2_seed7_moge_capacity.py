"""Object-disjoint MoGe-2 Small/Base comparisons with fixed single-image readout."""

import argparse
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_moge_features import FEATURE_NAMES
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


SEED = 7
ROOT = Path('research/portionnet')
SMALL = ROOT / 'metafood3d-v2-moge-v1'
BASE = ROOT / 'metafood3d-v2-moge-base-v1'
OUTPUT = ROOT / 'metafood3d-v2-seed7-moge-capacity-v1'
ANCHOR = ROOT / 'metafood3d-v2-seed7-ecustfd-density-v1/metaf-direct.csv'
DINO = ROOT / 'metafood3d-v2-dino-large-v1/dinov2-large-features.npz'
FOREGROUND = ROOT / 'metafood3d-v2-under30-v1/foreground.npz'
SMALL_SHA = '79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc'
BASE_SHA = '16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6'
ARMS = ('rgb-outline', 'moge2-small', 'moge2-base', 'moge2-base-shuffled')
SHIFTS = {'small-over-rgb': ('rgb-outline', 'moge2-small'), 'base-over-rgb': ('rgb-outline', 'moge2-base'),
          'base-over-small': ('moge2-small', 'moge2-base')}
STRENGTHS = np.array([0., .125, .25, .5, .75, 1.])
PENALTY = .4
GEO_WEIGHT = .3


def checked_moge(path, data, expected_weights):
    features = path / 'moge-features.npy'
    stamp = read_json(path / 'feature-summary.json')
    original = read_json(data.root / 'dataset.json')
    if (stamp['dataset'] != data.fingerprint or stamp['features_sha256'] != sha256(features)
            or stamp['input_rgb_sha256'] != original['cache_sha256']['rgb.npy']
            or stamp['weight_sha256'] != expected_weights or stamp['images'] != len(data.objects) * VIEWS
            or stamp['test_images'] != 0 or stamp['inference_images_per_row'] != 1
            or stamp['features'] != list(FEATURE_NAMES)):
        raise ValueError(f'MoGe release, RGB identity, or exported quantities differ for {path}.')
    values = np.load(features, allow_pickle=False)
    if values.shape != (len(data.objects) * VIEWS, len(FEATURE_NAMES)) or not np.isfinite(values).all():
        raise ValueError(f'MoGe cache is incomplete or invalid for {path}.')
    return values.reshape(len(data.objects), VIEWS, -1), stamp


def rgb_inputs(data):
    stamp = read_json(DINO.with_suffix('.json'))
    if (stamp['inputs']['dataset'] != data.fingerprint or stamp['sha256'] != sha256(DINO)
            or stamp['inputs']['test_views'] != 0 or stamp['inputs']['inference_images_per_row'] != 1):
        raise ValueError('Frozen RGB features differ from the original single-view dataset.')
    with np.load(DINO, allow_pickle=False) as arrays:
        visual = [arrays[k].reshape(len(data.objects), VIEWS, -1) for k in ('crop', 'full', 'parts')]
    with np.load(FOREGROUND, allow_pickle=False) as store:
        if store['fingerprint'].item() != data.fingerprint:
            raise ValueError('RGB outline differs from the original single-view dataset.')
        outline = store['features']
    return visual, outline, stamp['sha256']


def unit(value):
    return value / np.linalg.norm(value, axis=-1, keepdims=True).clip(1.e-6)


def visual_kernel(features, fit, query):
    fitted, held = 0., 0.
    for x, weight in zip(features, (.50, .25, .25), strict=True):
        center = x[fit].mean((0, 1))
        y = unit(x[fit].mean(1) - center)
        z = unit(x[query].reshape(len(query) * VIEWS, -1) - center)
        y_cos = y @ y.T
        z_cos = z @ y.T
        fitted += weight * (y_cos + np.exp(3. * (y_cos - 1.)))
        held += weight * (z_cos + np.exp(3. * (z_cos - 1.)))
    return fitted, held


def physical_kernel(features, fit, query, permutation=None):
    # Use train-only medians and spread to limit the effect of invalid boundary predictions.
    values = features[fit]
    q = np.quantile(values.reshape(-1, values.shape[-1]), (.05, .50, .95), axis=0).astype(np.float32)
    spread = ((q[2] - q[0]) / 3.2897).clip(.025)
    normal = lambda a: ((a - q[1]) / spread).clip(-5., 5.)
    x = np.median(normal(values), axis=1)
    if permutation is not None:
        x = x[permutation]
    y = normal(features[query]).reshape(len(query) * VIEWS, -1)

    def similarity(a, b):
        dot = a @ b.T / a.shape[1]
        dist = (np.square(a).mean(1, keepdims=True) + np.square(b).mean(1) - 2. * dot).clip(0.)
        return .25 * dot + np.exp(-.65 * dist)

    return similarity(x, x), similarity(y, x)


def readout(fit_kernel, query_kernel, labels):
    center = labels.mean(0)
    k = fit_kernel.astype(np.float64)
    k.flat[::len(k) + 1] += PENALTY
    coefficients = np.linalg.solve(k, labels - center)
    return (query_kernel @ coefficients + center), {'center': center, 'coefficients': coefficients}


def forecast(data, features, outline, geometry, fit, query, targets):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Expected original training IDs and a disjoint query.')
    rgb_fit, rgb_query = visual_kernel(features, fit, query)
    outline_fit, outline_query = physical_kernel(outline, fit, query)
    base_fit, base_query = rgb_fit + .4 * outline_fit, rgb_query + .4 * outline_query
    small_fit, small_query = physical_kernel(geometry[0], fit, query)
    big_fit, big_query = physical_kernel(geometry[1], fit, query)
    permuted = np.random.default_rng(SEED).permutation(len(fit))
    perm_fit, perm_query = physical_kernel(geometry[1], fit, query, permuted)
    res = {}
    for arm, initial_fit, initial_query in zip(ARMS, (0., small_fit, big_fit, perm_fit),
                                               (0., small_query, big_query, perm_query), strict=True):
        fitted, _ = readout(base_fit + GEO_WEIGHT * initial_fit, base_query + GEO_WEIGHT * initial_query, targets[fit])
        res[arm] = np.expm1(fitted.clip(0., 9.3)).reshape(len(query), VIEWS, 2)
    return res


def transfer(anchor, control, corrected, strength):
    delta = (np.log1p(corrected) - np.log1p(control)).clip(-.50, .50)
    return np.maximum(0., np.expm1(np.log1p(anchor) + delta * strength))


def choose(data, oof):
    truth = data.targets[data.train, None]
    choices, strengths = {}, {}
    for name, (before, after) in SHIFTS.items():
        base = oof[before]
        options = np.stack([np.abs(transfer(base, base, oof[after], a) - truth).mean((0, 1)) for a in STRENGTHS])
        strengths[name] = STRENGTHS[options.argmin(0)]
        choices[name] = options.tolist()
    return choices, strengths


def train_geometry(data, caches):
    path = data.root / 'geometry.npz'
    if read_json(data.root / 'dataset.json')['cache_sha256']['geometry.npz'] != sha256(path):
        raise ValueError('Training 3D archive differs from its original hash.')
    ids = data.view_indices[data.train, 0] // VIEWS
    with np.load(path, allow_pickle=False) as source:
        exact = np.log(np.sort(source['extents'][ids], axis=-1)[:, ::-1])
    records = {}
    for name, x in zip(('small', 'base'), caches, strict=True):
        # A diagnostic only. The true dimensions are never fed to any regression feature.
        predicted = x[data.train, :, 15:18].mean(1)
        corr = [np.corrcoef(a, b)[0, 1] for a, b in zip(predicted.T, exact.T, strict=True)]
        records[name] = {'log_dimension_correlation_long_medium_short': corr,
                         'log_projected_area_vs_log_volume_correlation': float(np.corrcoef(
                             x[data.train, :, 19].mean(1), np.log1p(data.targets[data.train, 0]))[0, 1]),
                         'median_valid_foreground': float(np.median(x[data.train, :, 0])),
                         'median_predicted_mask_coverage': float(np.median(x[data.train, :, 1]))}
    return records, sha256(path)


def run(args):
    data = Development.load(PREPARED)
    features, outline, dino_sha = rgb_inputs(data)
    small, small_stamp = checked_moge(args.small, data, SMALL_SHA)
    base, base_stamp = checked_moge(args.base, data, BASE_SHA)
    matched = ('tokens', 'moge_revision', 'utils3d_revision', 'input_rgb_sha256', 'features')
    if any(small_stamp[key] != base_stamp[key] for key in matched):
        raise ValueError('Small and Base geometry require matching tokens, source implementation and feature definitions.')
    geometry = small, base
    diagnostics, points_sha = train_geometry(data, geometry)
    labels = np.zeros((len(data.objects), 2), np.float64)
    labels[data.train] = np.log1p(data.targets[data.train])
    args.output.mkdir(parents=True, exist_ok=False)
    oof = {a: np.empty((len(data.train), VIEWS, 2), np.float64) for a in ARMS}
    folds = []
    for fit, held in data.folds(SEED):
        by_arm = forecast(data, features, outline, geometry, fit, held, labels)
        for name, x in by_arm.items():
            oof[name][np.searchsorted(data.train, held)] = x
        folds.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist()})
        print(f'Completed OOF geometry fold {len(folds)}/5.', flush=True)
    choices, strengths = choose(data, oof)
    for arm, x in oof.items():
        save_predictions(args.output / f'{arm}-oof.csv', data, x, data.train)
    lock = {'seed': SEED, 'dataset': data.fingerprint, 'train_objects': len(data.train), 'dev_objects': len(data.val),
            'images_per_prediction': 1, 'test_evaluations': 0, 'folds': folds, 'ridge_penalty': PENALTY,
            'geometry_kernel_weight': GEO_WEIGHT, 'source_sha256': sha256(Path(__file__)), 'dino_sha256': dino_sha,
            'outline_sha256': sha256(FOREGROUND), 'moge2_small': small_stamp, 'moge2_base': base_stamp,
            'training_point_clouds_sha256': points_sha, 'training_geometry_diagnostics': diagnostics,
            'strength_choices': STRENGTHS.tolist(), 'oof_mae_by_strength': choices,
            'reference_ledger_sha256': sha256(args.reference),
            'strengths': {key: value.tolist() for key, value in strengths.items()},
            'oof': {name: metrics(data, x, data.train) for name, x in oof.items()}}
    atomic_json(args.output / 'training-lock.json', lock)
    incumbent = open_ledger(args.reference, data)
    forecasts = forecast(data, features, outline, geometry, data.train, data.val, labels)
    results = {**forecasts, 'incumbent': incumbent}
    for name, (reference, corrected) in SHIFTS.items():
        results[name] = transfer(incumbent, forecasts[reference], forecasts[corrected], strengths[name])
    rows = {}
    for name, x in results.items():
        path = args.output / f'{name}.csv'
        save_predictions(path, data, x, data.val)
        score = metrics(data, x, data.val)
        rows[name] = {'metrics': score, 'ledger_sha256': sha256(path), 'paired_vs_incumbent': paired(data, incumbent, x)}
        print(f'{name}: {score["selection_score"]:.6%}', flush=True)
    atomic_json(args.output / 'results.json', {'seed': SEED, 'dataset': data.fingerprint,
            'images_per_prediction': 1, 'test_evaluations': 0, 'training_lock_sha256': sha256(args.output / 'training-lock.json'),
            'reference_ledger_sha256': sha256(args.reference), 'candidates': rows,
            'base_vs_small': paired(data, forecasts['moge2-small'], forecasts['moge2-base'])})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--small', type=Path, default=SMALL)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--reference', type=Path, default=ANCHOR)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
