"""Learn rotation-induced silhouette area bias without querying multiple test images."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_shape as shape
from . import metafood3d_v2_phase4_shape_surface as prior
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = shape.common.ROOT / 'metafood3d-v2-phase4-geo-view-support-v1'
CONTROL = 'pooled-contour'
ARMS = ('direct', CONTROL, 'corrected-contour', 'cloud-calibrated', 'local-cloud-calibrated')
STRENGTHS = (0., .0625, .125, .25, .50, .75, 1.)
QUANTILES = (.01, .05, .10, .25, .5, .75, .90, .95, .99)


def profile(mask):
    rows = mask.sum(1)
    area = rows.sum()
    filled = rows > 0
    positions = np.flatnonzero(filled)
    if len(positions) < 2:
        raise ValueError('A contour is too thin to measure its projected support.')
    low, high = positions[0], positions[-1]
    height = high - low + 1
    # The occupied width and enclosing width distinguish disconnected clusters from compact objects.
    left = mask[filled].argmax(1)
    right = mask.shape[1] - mask[filled, ::-1].argmax(1)
    occupancy = rows[filled] / (right - left)
    axis = (positions - low + .5) / height
    weight = rows[filled] / area
    slots = np.minimum(np.searchsorted(np.cumsum(weight), QUANTILES), len(rows[filled]) - 1)
    by_height = np.interp(np.asarray(QUANTILES), axis, rows[filled] / np.sqrt(area))
    return np.r_[axis[slots], by_height, np.quantile(occupancy, (.10, .50, .90)),
                 np.sum(weight * axis), np.sqrt(np.sum(weight * (axis - .5) ** 2))]


def image_features(frame):
    channel = frame.max(-1)
    mask = channel > 2
    if mask.sum() < 25:
        raise ValueError('An original RGB foreground is unexpectedly empty.')
    base = np.r_[profile(mask), profile(mask.T)]
    extent = np.stack(np.nonzero(mask))
    rgba = channel[mask]
    relative = np.r_[np.quantile(rgba, (.10, .50, .90)) / 255.,
                    extent[0].min() / 224., extent[0].max() / 224.,
                    extent[1].min() / 224., extent[1].max() / 224.]
    threshold = []
    for cut in (16, 32, 64, 112):
        strict = channel > cut
        if strict.sum() < 25:
            strict = mask
        y, x = np.nonzero(strict)
        threshold.extend((np.log(strict.sum() / mask.sum()), np.log((y.max() - y.min() + 1) / (np.ptp(extent[0]) + 1)),
                          np.log((x.max() - x.min() + 1) / (np.ptp(extent[1]) + 1))))
    return np.asarray(np.r_[base, relative, threshold], dtype=np.float32)


def acquire(data, output):
    path = output / 'contours.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw['frames'], data.view_indices)
            return raw['feature']
    output.mkdir(parents=True, exist_ok=True)
    rgb = data.rgb_cache()
    rows = []
    for n, frames in enumerate(data.view_indices, 1):
        rows.append(np.stack([image_features(rgb[frame]) for frame in frames]))
        if n % 110 == 0 or n == len(data.objects):
            print(f'Contour profiles {n}/{len(data.objects)}.', flush=True)
    feature = np.stack(rows)
    np.savez_compressed(path, frames=data.view_indices, feature=feature)
    return feature


def amount(gram, cross, target):
    return shape.common.readout(gram, cross, target)[0]


def camera_residual(fit, query, area):
    raw = fit.reshape(-1, fit.shape[-1]).astype(np.float64)
    center = raw.mean(0)
    spread = raw.std(0).clip(.025)
    design = ((fit - center) / spread).clip(-5., 5.)
    held = ((query - center) / spread).clip(-5., 5.)
    # Differencing within each training specimen removes its fixed metric scale.
    within = (design - design.mean(1, keepdims=True)).reshape(-1, raw.shape[-1])
    expected = (area - area.mean(1, keepdims=True)).ravel()
    gram = within.T @ within
    gram.flat[::len(gram) + 1] += .04 * len(within)
    weights = np.linalg.solve(gram, within.T @ expected)
    transform = (held @ weights).clip(-.35, .35)
    matched = (design @ weights).clip(-.35, .35)
    left = area - matched
    def average(x):
        return np.abs(x - x.mean(1, keepdims=True)).mean()
    return matched, transform, [float(average(area)), float(average(left))]


def forecast(data, bank, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Only fitted original training objects can contribute annotations.')
    visual, outline, geometry, contours, size = bank
    xy = .5 * outline[..., 0].astype(np.float64)
    fit_bias, held_bias, residual = camera_residual(contours[fit], contours[held], xy[fit])
    log_truth = np.log(data.targets[fit].astype(np.float64).clip(.01))
    av, aq = shape.common.visual_kernel(visual, fit, held)
    ov, oq = shape.common.physical_kernel(outline, fit, held)
    dv, dq = shape.common.physical_kernel(geometry, fit, held)
    sv, sq = shape.common.physical_kernel(shape.shape_inputs(geometry), fit, held)
    fv, fq = shape.common.physical_kernel(contours, fit, held)
    standard = amount(av + .4 * ov + .3 * dv, aq + .4 * oq + .3 * dq, log_truth)
    fill_v, fill_q = av + .25 * sv, aq + .25 * sq
    cloud = size[fit, 2:3]

    def factor(train_proxy, query_proxy, use_cloud=False, include_contour=False):
        observed = np.mean(train_proxy, axis=1, keepdims=True)
        query_proxy = query_proxy.reshape(-1, 1)
        target = cloud if use_cloud else observed
        if use_cloud:
            scale_gram = (.8 * ov + .30 * sv + (.30 * fv if include_contour else 0.))
            scale_cross = (.8 * oq + .30 * sq + (.30 * fq if include_contour else 0.))
            log_scale = query_proxy + amount(scale_gram, scale_cross, target - observed)
        else:
            log_scale = query_proxy
        return amount(fill_v, fill_q, log_truth - 3. * target) + 3. * log_scale

    corrected_fit = xy[fit] - fit_bias
    corrected_held = xy[held] - held_bias
    variants = [standard, factor(xy[fit], xy[held]), factor(corrected_fit, corrected_held),
                factor(xy[fit], xy[held], True), factor(corrected_fit, corrected_held, True, True)]
    return {k: np.exp(v.clip(-5., 9.3)).reshape(len(held), VIEWS, 2) for k, v in zip(ARMS, variants, strict=True)}, residual


def select(data, oof, strong, slots, energy):
    y = data.targets[data.train, None]
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(shape.common.SEED)]
    row = np.arange(len(data.train))[:, None], slots
    pairings = (('direct', 'corrected-contour'), (CONTROL, 'corrected-contour'),
                ('cloud-calibrated', 'local-cloud-calibrated'), ('direct', 'local-cloud-calibrated'))
    selection = []
    trials = []
    for dim in (0, 1):
        options = []
        for before, arm in pairings:
            old, new = oof[before][..., dim], oof[arm][..., dim]
            for strength in STRENGTHS:
                anchors = {'matched': (old, old, new), 'strong': (strong[..., dim], old, new)}
                if dim == 1:
                    anchors['strong-same-view'] = (energy, old[row], new[row])
                evidence = {}
                for name, (a, b, c) in anchors.items():
                    shifted = shape.common.transfer(a, b, c, strength) if strength else a
                    delta = (np.abs(shifted - y[..., dim]) - np.abs(a - y[..., dim])).mean(1)
                    by_fold = [float(delta[f].mean()) for f in folds]
                    evidence[name] = {'mae_change': float(delta.mean()), 'fold_wins': sum(x < 0. for x in by_fold),
                                      'fold_changes': by_fold}
                eligible = not strength or all(v['mae_change'] < 0. and v['fold_wins'] >= 4 for v in evidence.values())
                options.append({'control': before, 'arm': arm, 'strength': strength, 'eligible': eligible,
                                'worst': max(v['mae_change'] for v in evidence.values()), 'evidence': evidence})
        selection.append(min((x for x in options if x['eligible']), key=lambda x: x['worst']))
        trials.append(options)
    return selection, trials


def run(stage, output):
    data = Development.load(shape.common.PREPARED)
    visual, outline, dino = shape.common.rgb_inputs(data)
    geometry, moge = shape.common.checked_moge(shape.DENSE, data, shape.WEIGHT_SHA256)
    true_size, point_archive = shape.point_targets(data)
    true_size = true_size / 3.
    contours = acquire(data, output)
    bank = visual, outline, geometry, contours, true_size
    strong, slots, energy = prior.updated_reference(data)
    plan_path = output / 'plan.json'
    lock_path = output / 'training-lock.json'
    archive = output / 'training-oof.npz'
    plan = {'dataset': data.fingerprint, 'seed': shape.common.SEED, 'source_sha256': sha256(__file__),
            'dino_sha256': dino, 'moge_sha256': moge['features_sha256'],
            'contour_sha256': sha256(output / 'contours.npz'), 'point_archive_sha256': point_archive,
            'anchor_sha256': sha256(prior.PARENT), 'images_per_prediction': 1, 'test_evaluations': 0}
    if stage == 'train':
        if lock_path.exists() or archive.exists():
            raise FileExistsError('Existing immutable training results.')
        atomic_json(plan_path, plan)
        panel = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ARMS}
        folds = []
        for fit, held in data.folds(shape.common.SEED):
            estimates, residual = forecast(data, bank, fit, held)
            for arm, values in estimates.items():
                panel[arm][np.searchsorted(data.train, held)] = values
            folds.append({'fit': fit.tolist(), 'held': held.tolist(), 'fitted_silhouette_view_mae': residual})
            print(f'Contour grouped fold {len(folds)}/5 complete.', flush=True)
        if not all(np.isfinite(x).all() for x in panel.values()):
            raise ValueError('One or more original training RGBs are missing.')
        selected, trials = select(data, panel, strong, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **panel)
        mae = {k: np.abs(x - data.targets[data.train, None]).mean((0, 1)).tolist() for k, x in panel.items()}
        atomic_json(lock_path, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(archive),
                                'folds': folds, 'mae_ml_kcal': mae, 'selected': selected, 'trials': trials,
                                'test_evaluations': 0, 'development_evaluations': 0})
        print(mae, [(x['arm'], x['strength']) for x in selected], flush=True)
        return
    lock = read_json(lock_path)
    if plan != read_json(plan_path) or lock['plan_sha256'] != sha256(plan_path) or lock['oof_sha256'] != sha256(archive):
        raise ValueError('Archived protocol changed.')
    if not any(item['strength'] for item in lock['selected']):
        print('Development scoring skipped. Training correction locked zero.', flush=True)
        return
    result = output / 'results.json'
    if result.exists():
        raise FileExistsError(result)
    candidate, _ = forecast(data, bank, data.train, data.val)
    anchor = open_ledger(prior.PARENT, data)
    estimate = anchor.copy()
    for dim, item in enumerate(lock['selected']):
        if item['strength']:
            estimate[..., dim] = shape.common.transfer(anchor[..., dim], candidate[item['control']][..., dim],
                                                       candidate[item['arm']][..., dim], item['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, estimate, data.val)
    np.testing.assert_array_equal(estimate, open_ledger(ledger, data))
    document = {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, estimate, data.val),
                'paired': paired(data, anchor, estimate), 'ledger_sha256': sha256(ledger), 'lock_sha256': sha256(lock_path),
                'images_per_prediction': 1, 'test_evaluations': 0}
    atomic_json(result, document)
    print(f"Locked development composite {document['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
