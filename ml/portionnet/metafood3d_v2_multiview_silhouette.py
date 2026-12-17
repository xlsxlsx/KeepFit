"""Test image-space silhouette profiles for volume and energy from distinct views."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_paper_scale_transfer as phase6
from . import metafood3d_v2_phase11_multiview as multi
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-multiview-silhouette-v1')
PLANS = ((0, 5), (0, 10), (0, 5, 10), (0, 6, 13), (0, 5, 10, 15), (0, 3, 8, 13))
SEEDS = (7, 19)
FEATURE_GROUPS = ('estimates', 'outline', 'profiles', 'ellipse')
PENALTIES = (.10, .50, 2.)
STRENGTHS = (.25, .50, 1.)
SECTION_COUNT = 12


def profile(image):
    foreground = np.max(image, axis=-1) > 2
    y, x = np.nonzero(foreground)
    if not len(y):
        raise ValueError('The silhouette is empty.')
    start, end = y.min(), y.max() + 1
    # The 90th percentile avoids using one protruding pixel to set a band's width.
    width = foreground[start:end].sum(axis=1) / foreground.shape[1]
    band = np.minimum(SECTION_COUNT - 1, np.arange(end - start) * SECTION_COUNT // (end - start))
    return np.asarray([np.quantile(width[band == j], .90) if np.any(band == j) else 0.
                       for j in range(SECTION_COUNT)], dtype=np.float32)


def profile_cache(data):
    path = OUTPUT / 'profiles.npz'
    source = sha256(__file__)
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if archive['fingerprint'].item() == data.fingerprint and archive['source'].item() == source:
                return archive['widths'], sha256(path)
    rgb = data.rgb_cache()
    values = []
    for index, item in enumerate(data.view_indices, 1):
        values.append(np.stack([profile(rgb[v]) for v in item]))
        if index % 100 == 0:
            print(f'Silhouette profiles {index}/{len(data.objects)} objects', flush=True)
    values = np.stack(values)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, widths=values, source=source, fingerprint=data.fingerprint)
    temporary.replace(path)
    return values, sha256(path)


def pack(array, offsets):
    return np.stack([np.roll(array, -i, axis=1) for i in offsets], axis=2)


def ellipse_profile(width, offsets):
    """Use sequence phase as a periodic prior, without assuming calibrated camera poses."""
    phase = np.asarray(offsets) * (4 * np.pi / VIEWS)
    basis = np.column_stack((np.ones(len(offsets)), np.cos(phase), np.sin(phase)))
    # The fixed penalty stabilizes layouts with fewer than three independent directions.
    projection = np.linalg.solve(basis.T @ basis + np.diag([0., .30, .30]), basis.T)
    a, b, c = np.moveaxis(np.einsum('ij,...jk->...ik', projection, width ** 2), -2, 0)
    extent = np.minimum(np.hypot(b, c), .90 * np.maximum(a, 0.))
    return np.sqrt(np.maximum(a ** 2 - extent ** 2, 0.))


def features(base, shape, profile_width, offsets):
    anchor = pack(base, offsets).mean(axis=2)
    log_views = np.log1p(pack(base, offsets))
    log_anchor = np.log1p(anchor)
    estimate = np.concatenate((log_anchor, np.diff(log_anchor, axis=-1), log_views.std(2),
                               log_views.min(2) - log_anchor, log_views.max(2) - log_anchor), axis=-1)
    outlines = pack(shape[..., [0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 12, 13]], offsets)
    outline = np.concatenate((estimate, outlines.mean(2), outlines.std(2),
                              outlines[..., 1].min(2)[..., None] + outlines[..., 2].min(2)[..., None]
                              + outlines[..., 2].max(2)[..., None]), axis=-1)
    widths = pack(profile_width, offsets)
    log_height = outlines[..., 1].mean(2)
    min_width, max_width = widths.min(2), widths.max(2)
    # Normalize the profile itself to preserve shape information independently of overall image size.
    typical_width = np.maximum(widths.mean((2, 3)), .001)
    cross = widths.mean(2) ** 2
    envelope = min_width * max_width
    ellipse = ellipse_profile(widths, offsets)
    areas = np.stack((cross.mean(-1), envelope.mean(-1), ellipse.mean(-1)), axis=-1)
    proxy_volume = np.log(areas.clip(1e-7)) + log_height[..., None]
    common = np.concatenate((outline, widths.mean(2) / typical_width[..., None],
                             (max_width - min_width) / typical_width[..., None]), axis=-1)
    geom = np.concatenate((common, proxy_volume[..., :2]), axis=-1)
    with_ellipse = np.concatenate((geom, proxy_volume[..., 2:],
                                   ellipse / (typical_width[..., None] ** 2)), axis=-1)
    return anchor, dict(zip(FEATURE_GROUPS, (estimate, outline, geom, with_ellipse), strict=True))


def fit_score(x, residual, query, penalty):
    x = x.reshape(-1, x.shape[-1])
    y = residual.reshape(-1, residual.shape[-1]).clip(-1.5, 1.5)
    center, spread = x.mean(0), x.std(0).clip(1e-4)
    x = ((x - center) / spread).clip(-5., 5.)
    q = ((query - center) / spread).clip(-5., 5.)
    average = y.mean(0)
    weights = np.linalg.solve((x.T @ x) / len(x) + penalty * np.eye(x.shape[-1]),
                              (x.T @ (y - average)) / len(x))
    return (q @ weights + average).clip(-.40, .40)


def corrected(anchor, adjustment, strength):
    return np.expm1(np.log1p(anchor) + strength * adjustment).clip(0.)


def train(data, base, shape, widths, slots):
    rows = np.arange(len(slots))[:, None]
    truth = data.targets[data.train].astype(np.float64)
    scales = truth.mean(0)
    folds = {seed: [(np.searchsorted(data.train, fit), np.searchsorted(data.train, held))
                    for fit, held in data.folds(seed)] for seed in SEEDS}
    results = []
    for plan in PLANS:
        starting, groups = features(base, shape, widths, plan)
        error = np.abs(starting - truth[:, None]) / scales
        residual = np.log1p(truth[:, None]) - np.log1p(starting)
        for kind, x in groups.items():
            for penalty in PENALTIES:
                adjustment = np.full((len(SEEDS), *starting.shape), np.nan)
                for j, seed in enumerate(SEEDS):
                    for fit, held in folds[seed]:
                        adjustment[j, held] = fit_score(x[fit], residual[fit], x[held], penalty)
                if not np.isfinite(adjustment).all():
                    raise ValueError('Incomplete cross-fitted residuals.')
                for strength in STRENGTHS:
                    prediction = corrected(starting, adjustment, strength)
                    loss = np.abs(prediction - truth[None, :, None]) / scales
                    signed = loss[:, rows, slots]
                    raw = signed.mean((1, 2)) * 100.
                    delta = (signed - error[rows, slots]).mean((1, 2)) * 100.
                    fold_delta = np.stack([[(signed[j, held] - error[rows, slots][held]).mean((0, 1)) * 100.
                                            for _, held in folds[seed]] for j, seed in enumerate(SEEDS)])
                    results.append({'plan': list(plan), 'features': kind, 'penalty': penalty, 'strength': strength,
                                    'signed_fold_errors_by_endpoint_pp': raw.tolist(),
                                    'signed_fold_deltas_by_endpoint_pp': delta.tolist(),
                                    'fold_deltas_by_endpoint_pp': fold_delta.tolist(),
                                    'all_angle_deltas_by_endpoint_pp': ((loss - error).mean((1, 2)) * 100.).tolist()})
    return results


def select(trials, require_geometry=False):
    choices = {}
    for plan in PLANS:
        key = '-'.join(map(str, plan))
        choices[key] = []
        for q in range(2):
            best = None
            best_gain = 0.
            for row in trials:
                if row['plan'] != list(plan) or (require_geometry and row['features'] == 'estimates'):
                    continue
                signed = np.asarray(row['signed_fold_deltas_by_endpoint_pp'])[:, q]
                all_angle = np.asarray(row['all_angle_deltas_by_endpoint_pp'])[:, q]
                fold = np.asarray(row['fold_deltas_by_endpoint_pp'])[:, :, q]
                gain = max(signed.max(), all_angle.max())
                if gain < best_gain and np.all((fold < 0.).sum(1) >= 4):
                    best, best_gain = row, gain
            choices[key].append(best)
    return choices


def evaluate(data, before, base, shape, widths, locks):
    truth = data.targets[data.train].astype(np.float64)
    scores = {'single': {'metrics': metrics(data, before, data.val)}}
    predictions = {}
    for nominal in PLANS:
        key = '-'.join(map(str, nominal))
        first, training = features(base, shape[data.train], widths[data.train], nominal)
        residual = np.log1p(truth[:, None]) - np.log1p(first)
        family = {name: lock[key] for name, lock in locks.items()}
        shifts = {'nominal': nominal, 'early': (0, *(i - 2 for i in nominal[1:])),
                  'late': (0, *(i + 2 for i in nominal[1:]))}
        result = {}
        for name, plan in shifts.items():
            starting, query = features(before, shape[data.val], widths[data.val], plan)
            adjusted = {'average': starting}
            for version, methods in family.items():
                prediction = starting.copy()
                for q, method in enumerate(methods):
                    if method is not None:
                        kind = method['features']
                        delta = fit_score(training[kind], residual, query[kind], method['penalty'])
                        prediction[..., q] = corrected(starting[..., q], delta[..., q], method['strength'])
                adjusted[version] = prediction
            result[name] = {method: {'metrics': metrics(data, outcome, data.val),
                                     'paired_against_single': paired(data, before, outcome),
                                     'paired_against_average': paired(data, starting, outcome)}
                            for method, outcome in adjusted.items()}
            if name == 'nominal':
                predictions[key] = adjusted
        scores[key] = result
    return scores, predictions


def run(stage):
    data = Development.load(PREPARED)
    multi.verify_order(data)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    base, slots, approximation = multi.train_reference(data)
    precise, precise_slots = phase6.base_oof(data)
    np.testing.assert_array_equal(slots, precise_slots)
    base[np.arange(len(slots))[:, None], slots, 0] = precise
    shape, outlines = multi.clean_features(data)
    widths, profiles = profile_cache(data)
    lock_path = OUTPUT / 'training-lock.json'
    signing = {'data_fingerprint': data.fingerprint, 'source_sha256': sha256(__file__),
               'phase6_ledger_sha256': sha256(phase6.REFERENCE), 'training_reference_sha256': approximation,
               'outlines_sha256': outlines, 'profiles_sha256': profiles, 'fold_seeds': list(SEEDS),
               'exact_training_start_slots_per_object': slots.shape[1], 'historical_test_evaluations': 0}
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        trials = train(data, base, shape[data.train], widths[data.train], slots)
        locks = {'selected': select(trials), 'selected_geometry': select(trials, require_geometry=True)}
        atomic_json(lock_path, {**signing, 'all_training_results': trials, 'choices': locks, 'development_evaluations': 0})
        for key, value in locks['selected'].items():
            print(key, [x['features'] if x else 'average' for x in value], flush=True)
        return
    learned = read_json(lock_path)
    if any(learned[k] != v for k, v in signing.items()):
        raise ValueError('The training-locked inputs changed.')
    before = open_ledger(phase6.REFERENCE, data)
    scores, predictions = evaluate(data, before, base, shape, widths, learned['choices'])
    for key, values in predictions.items():
        for method in ('selected', 'selected_geometry'):
            path = OUTPUT / f'{key}-{method}-predictions.csv'
            save_predictions(path, data, values[method], data.val)
            np.testing.assert_array_equal(open_ledger(path, data), values[method])
            scores[key]['nominal'][method]['ledger_sha256'] = sha256(path)
        print(key, {name: f'{row["metrics"]["selection_score"]:.4%}'
                    for name, row in scores[key]['nominal'].items()}, flush=True)
    atomic_json(OUTPUT / 'results.json', {**signing, 'scores': scores, 'development_evaluations': 1,
                                         'training_lock_sha256': sha256(lock_path)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
