"""Estimate portion size using direction and spacing of texture from center to rim."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np

from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_single_short_axis as axes
from . import metafood3d_v2_selective_heat_guard as strong
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase4_shape import DENSE, WEIGHT_SHA256
from .metafood3d_v2_selective_view_next import ranges
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-surface-slant-v1')
REFERENCE = strong.tail.OUTPUT / 'locked-predictions.csv'
STAGES = ('plain', 'rings', 'direction')
COMPARISONS = (('plain', 'rings'), ('rings', 'direction'), ('plain', 'direction'))
TARGETS = ('volume', 'short-axis', 'three-axes')
GAINS = (.125, .25, .50, 1.)


def describe(cv, image):
    mask = image.max(-1) > 2
    y, x = np.nonzero(mask)
    image = image[y.min():y.max()+1, x.min():x.max()+1]
    side = max(image.shape[:2])
    px = np.zeros((side + 8, side + 8, 3), np.uint8)
    a, b = (np.array(px.shape[:2]) - image.shape[:2]) // 2
    px[a:a+image.shape[0], b:b+image.shape[1]] = image
    px = cv.resize(px, (88, 88), interpolation=cv.INTER_AREA)
    mask = px.max(-1) > 3
    dist = cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, 5)
    smooth = cv.GaussianBlur(dist, (0, 0), 2)
    def gradient(arr):
        return (cv.Sobel(arr, cv.CV_32F, u, v, 3, scale=.125) for u, v in ((1, 0), (0, 1)))
    nx, ny = gradient(smooth)
    length = np.hypot(nx, ny).clip(.001)
    nx, ny = nx/length, ny/length
    depth = dist / max(1., dist.max())
    # Suppress the foreground/background boundary in every derivative filter.
    trimmed = dist >= 2
    layers = [(trimmed & (depth >= low) & (depth < high)) for low, high in ((0., .34), (.34, .67), (.67, 1.01))]
    scalar, oriented = [], []
    rgb = px.astype(np.float32) / 255.
    gray = rgb @ np.array([.299, .587, .114], dtype=np.float32)
    for sigma in (.65, 1.4, 3.):
        smooth = cv.GaussianBlur(gray, (0, 0), sigma)
        dx, dy = gradient(smooth)
        dx, dy = sigma * dx, sigma * dy
        intensity = dx*dx + dy*dy
        # The structure tensor yields double-angle direction without a sign ambiguity.
        blur = lambda z: cv.GaussianBlur(z, (0, 0), 2.)
        power = blur(intensity)
        real, imaginary = blur(dx*dx - dy*dy), blur(2*dx*dy)
        magnitude = np.hypot(real, imaginary)
        alignment = real*(nx*nx - ny*ny) + imaginary*(2*nx*ny)
        ramp = dx*nx + dy*ny
        for layer in layers:
            selected = layer & (dist > max(2., 2*sigma))
            if selected.sum() < 4:
                scalar.extend((0., 0., 0.))
                oriented.extend((0., 0., 0., 0.))
                continue
            p = power[selected].mean() + 1.e-5
            scalar.extend((np.log(p), smooth[selected].mean(), smooth[selected].std()))
            oriented.extend((magnitude[selected].mean()/p, alignment[selected].mean()/p,
                             np.abs(alignment[selected]).mean()/p, ramp[selected].mean()/np.sqrt(p)))
    return np.array(scalar + oriented, np.float32)


def cache(data):
    dest = OUTPUT / 'one-photo-features.npz'
    if dest.exists():
        with np.load(dest) as saved:
            if saved['source'].item() != sha256(__file__) or saved['dataset'].item() != data.fingerprint:
                raise ValueError('Existing descriptors were generated using different software or images.')
            np.testing.assert_array_equal(saved['indices'], data.view_indices)
            return saved['features']
    sys.path.append(str(Path('.cache/official-moge2/deps').resolve()))
    import cv2 as cv
    cv.setNumThreads(1)
    pixels = data.rgb_cache()
    def one(views):
        return np.stack([describe(cv, pixels[i]) for i in views])
    with ThreadPoolExecutor(max_workers=4) as pool:
        features = np.stack(list(pool.map(one, data.view_indices)))
    if features.shape != (len(data.objects), VIEWS, 63) or not np.isfinite(features).all():
        raise ValueError('Incomplete original RGB features.')
    np.savez_compressed(dest, features=features, indices=data.view_indices, source=sha256(__file__), dataset=data.fingerprint)
    return features


def forecast(data, banks, known, query, actual):
    if np.intersect1d(known, query).size or not np.isin(known, data.train).all():
        raise ValueError('Training and held foods overlap.')
    visual, outline, depth, texture = banks
    vk, vc = axes.rgb_kernel(visual, known, query)
    ok, oc = axes.numeric_kernel(outline, known, query)
    dk, dc = axes.numeric_kernel(depth, known, query)
    k, c = vk + .4*ok + .35*dk, vc + .4*oc + .35*dc
    labels = np.column_stack((np.log(data.targets[known, 0].clip(.01)), actual[known]))
    values = {}
    for key, descriptor in zip(STAGES, (None, texture[..., :27], texture[..., 27:]), strict=True):
        if descriptor is not None:
            tk, tc = axes.numeric_kernel(descriptor, known, query)
            k, c = k + .20*tk, c + .20*tc
        pred = common.readout(k, c, labels)[0]
        values[key] = pred.reshape(len(query), VIEWS, 4)
    return values


def implied(values):
    return {'volume': values[..., 0], 'short-axis': values[..., 1], 'three-axes': values[..., 1:].sum(-1)}


def changes(predictions, config):
    before, after, target, step = config
    d = implied(predictions[after])[target] - implied(predictions[before])[target]
    return step * d.clip(-.4, .4)


def revise(base, delta):
    pred = base.copy()
    pred[..., 0] = np.expm1(np.log1p(pred[..., 0]) + delta).clip(0.)
    return pred


def diagnostics(dat, forecasts, ids, truth):
    measures = {}
    errors = {}
    for name, x in forecasts.items():
        ratio = 100. * abs(np.expm1(x[..., 1:] - truth[ids, None]))
        errors[name] = ratio[..., 0].mean(1)
        measures[name] = {'axis_median_pct': np.median(ratio, axis=(0, 1)).tolist(),
                          'axis_mean_pct': ratio.mean((0, 1)).tolist(),
                          'direct_ml': float(abs(np.exp(x[..., 0]) - dat.targets[ids, None, 0]).mean())}
    rng = np.random.default_rng(108)
    sample = rng.integers(0, len(ids), (10000, len(ids)))
    for left, right in COMPARISONS:
        diff = errors[right] - errors[left]
        measures[f'{right}-minus-{left}'] = {'mean_thickness_pp': float(diff.mean()),
                                               'ci95_pp': np.quantile(diff[sample].mean(1), (.025, .975)).tolist()}
    return measures


def run():
    data = Development.load(PREPARED)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    texture = cache(data)
    visual, outline, rgb_sha = common.rgb_inputs(data)
    depth, checked = common.checked_moge(DENSE, data, WEIGHT_SHA256)
    banks = visual, outline, depth, texture
    parent, other, _, old, latest, slots, receipt = strong.load(data)
    if receipt['previous_development_ledger_sha256'] != sha256(REFERENCE):
        raise ValueError('Baseline prediction receipts differ.')
    lab, geom_sha = axes.native_dimensions(data, data.train)
    truth = np.full((len(data.objects), 3), np.nan)
    truth[data.train] = lab
    oof = {key: np.zeros((len(data.train), VIEWS, 4)) for key in STAGES}
    base = np.zeros_like(parent)
    outside, inside = np.zeros((2, len(data.train)), dtype=bool)
    folds = []
    for known, query in data.folds(7):
        f, h = (np.searchsorted(data.train, z) for z in (known, query))
        p = forecast(data, banks, known, query, truth)
        for k, x in p.items():
            oof[k][h] = x
        base[h], _ = strong.parent_predictions(parent[f], other[f], data.targets[known].astype(float),
                                                parent[h], other[h], old, latest, (0, 1))
        outside[h], inside[h] = [group[:, 0] for group in ranges(data, known, query)]
        folds.append(h)
    records = []
    y = data.targets[data.train, None, 0]
    baseline_error = abs(base[..., 0] - y)
    limited = {key: x[np.arange(len(data.train))[:, None], slots] for key, x in oof.items()}
    for pair, target, gain in product(COMPARISONS, TARGETS, GAINS):
        config = (*pair, target, gain)
        err = abs(revise(base, changes(limited, config))[..., 0] - y) - baseline_error
        fold = [float(err[h].mean()) for h in folds]
        records.append({'config': config, 'mae_delta_ml': float(err.mean()), 'inside_ml': float(err[inside].mean()),
                        'tail_ml': float(err[outside].mean()), 'folds_ml': fold,
                        'mape_delta_pp': float(100*(err/y.clip(.01)).mean()),
                        'eligible': bool(err.mean() < 0 and sum(i < 0 for i in fold) >= 4 and
                                         err[inside].mean() <= .05 and err[outside].mean() <= 0 and
                                         100*(err/y.clip(.01)).mean() <= .05)})
    records.sort(key=lambda x: x['mae_delta_ml'])
    lock = {'records': records, 'locked': next((r['config'] for r in records if r['eligible']), None),
            'exploratory': records[0]['config'], 'train_geometry': diagnostics(data, oof, data.train, truth),
            'dataset': data.fingerprint, 'seed': 7, 'code_sha256': sha256(__file__), 'geometry_sha256': geom_sha,
            'visual_sha256': rgb_sha, 'moge_sha256': checked['features_sha256'], 'descriptor_sha256': sha256(OUTPUT/'one-photo-features.npz'),
            'baseline_sha256': sha256(REFERENCE), 'training_foods': len(data.train), 'development_evaluations': 0}
    atomic_json(OUTPUT/'training-lock.json', lock)
    print('training-locked', lock['locked'], lock['exploratory'], flush=True)
    p = forecast(data, banks, data.train, data.val, truth)
    original = open_ledger(REFERENCE, data)
    forecasts = {'baseline': original}
    for kind in ('locked', 'exploratory'):
        config = lock[kind]
        forecasts[kind] = revise(original, changes(p, config)) if config else original.copy()
    truth[data.val], _ = axes.native_dimensions(data, data.val)
    result = {'training_lock_sha256': sha256(OUTPUT/'training-lock.json'), 'images_per_prediction': 1,
              'historical_test_evaluations': 0, 'dev_geometry': diagnostics(data, p, data.val, truth),
              'development': {}, 'diagnostic_exact_axis': {}}
    for name, x in forecasts.items():
        path = OUTPUT / f'{name}-predictions.csv'
        save_predictions(path, data, x, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), x)
        result['development'][name] = {'metrics': metrics(data, x, data.val), 'paired': paired(data, original, x),
                                      'ledger_sha256': sha256(path)}
    # Oracle on development labels is diagnostic only. All exponents and clipping fixed in advance.
    for name, delta in [('exact-short', truth[data.val, None, 0] - p['direction'][..., 1]),
                        ('exact-three', (truth[data.val, None] - p['direction'][..., 1:]).sum(-1))]:
        x = revise(original, delta.clip(-.4, .4))
        result['diagnostic_exact_axis'][name] = {'metrics': metrics(data, x, data.val), 'paired': paired(data, original, x)}
    archive = OUTPUT / 'predicted-log-dimensions.npz'
    np.savez_compressed(archive, ids=data.val, **p)
    result['axis_predictions_sha256'] = sha256(archive)
    atomic_json(OUTPUT/'results.json', result)
    print('Development', result['dev_geometry'], {k: v['metrics']['selection_score'] for k,v in result['development'].items()})


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
