"""Calibrate RGB silhouette scale from training-only metric-shaped templates."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_break25_scale import relative_pose
from .metafood3d_v2_break25_tabular import FOREGROUND, PROFILES, normalize, weighted_quantile
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_dino_large import OUTPUT as DINO_ROOT
from .metafood3d_v2_seed7_density_gate import inputs as anchor_inputs
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


SEED = 7
OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-projection-templates-v1')
DINO = DINO_ROOT / 'dinov2-large-features.npz'
REFERENCE = Path('research/portionnet/metafood3d-v2-break25-weight-average-v1/'
                 'four-full-frame--encoder-only--factor_quarter_current.csv')
STRENGTHS = (0., .25, .5, .75, 1.)
METHODS = ('unscaled', 'pooled', 'matched', 'projected')


def load(data):
    stamp = read_json(DINO.with_suffix('.json'))
    shape = (len(data.objects), VIEWS, 1024)
    if stamp['inputs']['dataset'] != data.fingerprint or stamp['sha256'] != sha256(DINO):
        raise ValueError('DINOv2-L feature archive changed.')
    if stamp['inputs']['test_views'] or stamp['inputs']['inference_images_per_row'] != 1:
        raise ValueError('DINOv2-L features must be derived from one RGB image only.')
    with np.load(DINO, allow_pickle=False) as source:
        features = tuple(source[k].reshape(shape) for k in ('crop', 'full', 'parts'))
    with np.load(FOREGROUND, allow_pickle=False) as source:
        if source['fingerprint'].item() != data.fingerprint:
            raise ValueError('RGB silhouette cache changed.')
        outline = source['features']
    profile_stamp = read_json(PROFILES.with_suffix('.json'))
    if profile_stamp['source']['dataset'] != data.fingerprint or profile_stamp['output_sha256'] != sha256(PROFILES):
        raise ValueError('RGB silhouette profile changed.')
    pose = relative_pose(np.concatenate([outline, np.load(PROFILES, allow_pickle=False)], axis=-1))
    return features, outline[..., 1:3], pose


def camera_templates(data):
    path = data.root / 'geometry.npz'
    if read_json(data.root / 'dataset.json')['cache_sha256']['geometry.npz'] != sha256(path):
        raise ValueError('Prepared point archive changed.')
    ids = data.view_indices[data.train, 0] // VIEWS
    with np.load(path, allow_pickle=False) as source:
        point = source['points'][ids]
        extent = source['extents'][ids]
    point = point * np.median(extent / np.ptp(point, axis=1), axis=1)[:, None, None]
    left, heights = np.deg2rad(np.arange(0, 180, 15)), np.deg2rad(np.arange(-75, 90, 15))
    vectors = [(heading, elevation) for heading in left for elevation in heights]
    unit_x = np.stack((-np.sin(left), np.cos(left), np.zeros_like(left)), axis=1).astype(np.float32)
    unit_y = np.asarray([(-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el))
                         for az, el in vectors], dtype=np.float32)
    horizontal = np.ptp(point @ unit_x.T, axis=1).repeat(len(heights), axis=1)
    vertical = np.concatenate([np.ptp(point @ chunk.T, axis=1) for chunk in np.array_split(unit_y, 10)], axis=1)
    templates = np.log(np.stack((vertical, horizontal), axis=-1).clip(1.e-5))
    return templates, np.rad2deg(vectors).astype(np.int64)


def fit_camera(template, measured):
    # Shape, scale and orientation are matched on training silhouettes only.
    difference = measured[:, :, None] - template[:, None]
    bias = np.median(difference, axis=(0, 3))
    residual = np.abs(difference - bias[None, :, :, None]).mean(axis=(0, 3))
    slots = residual.argmin(axis=-1)
    projected = template[:, slots, :] + bias[np.arange(VIEWS), slots, None]
    return projected, slots, residual[np.arange(VIEWS), slots]


def appearance(features, fit, query):
    similarity = 0.
    for f, w in zip(features, (.60, .15, .25), strict=True):
        center = f[fit].mean((0, 1))
        x = normalize(f[query].reshape(-1, f.shape[-1]) - center)
        y = normalize(f[fit].mean(1) - center)
        similarity += w * (x @ y.T)
    return similarity


def forecast(data, features, measured, pose, templates, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('All stored 3D templates must come from fitted training objects.')
    index = np.searchsorted(data.train, fit)
    projected, camera_slots, projection_fit_error = fit_camera(templates[index], measured[fit])
    scaler = StandardScaler().fit(pose[fit].reshape(len(fit) * VIEWS, -1))
    fit_pose = scaler.transform(pose[fit].reshape(len(fit) * VIEWS, -1)).clip(-5., 5.)
    test_pose = scaler.transform(pose[query].reshape(len(query) * VIEWS, -1)).clip(-5., 5.)
    angle = LogisticRegression(C=.15, max_iter=150, random_state=SEED)
    angle.fit(fit_pose, np.tile(np.arange(VIEWS), len(fit)))
    query_pose = angle.predict_proba(test_pose)
    affinity = appearance(features, fit, query)
    top = np.argpartition(-affinity, kth=19, axis=-1)[:, :20]
    values = data.targets[fit][top]
    own = measured[query].reshape(-1, 2)
    weight = softmax(15. * np.take_along_axis(affinity, top, axis=1), axis=1)
    full_shape = fit_pose.reshape(len(fit), VIEWS, -1)
    shape_distance = np.mean(np.square(full_shape[top] - test_pose[:, None, None]), axis=-1)
    # One RGB query is compared with frozen TRAIN-only appearance and silhouettes.
    local_pose = softmax(-1.2 * shape_distance + .35 * np.log(query_pose[:, None].clip(1.e-6)), axis=-1)
    matched = np.einsum('nkv,nkvc->nkc', local_pose, measured[fit][top])
    projected_reference = np.einsum('nkv,nkvc->nkc', local_pose, projected[top])
    profile = {'unscaled': np.broadcast_to(own[:, None], matched.shape),
               'pooled': measured[fit].mean(1)[top], 'matched': matched, 'projected': projected_reference}
    out = {}
    for key, other in profile.items():
        adjustment = np.exp((1.9 * (own[:, None] - other).mean(2)).clip(-1.1, 1.1))
        score = weights_median(values * adjustment[..., None], weight)
        out[key] = score.reshape(len(query), VIEWS, 2)
    return out, camera_slots.tolist(), projection_fit_error.tolist()


def weights_median(value, weight):
    return np.column_stack([weighted_quantile(term, weight) for term in value.transpose(2, 0, 1)])


def transfer(before, after, anchor, strength):
    delta = np.log((1. + after) / (1. + before)).clip(-.45, .45)
    return np.maximum((1. + anchor) * np.exp(delta * strength) - 1., 0.)


def run(output):
    data = Development.load(PREPARED)
    features, measured, pose = load(data)
    _, _, train_reference = anchor_inputs(data)
    templates, angles = camera_templates(data)
    by_method = {key: np.empty_like(train_reference) for key in METHODS}
    output.mkdir(parents=True, exist_ok=False)
    fold_info = []
    for i, (fit, check) in enumerate(data.folds(SEED), 1):
        out, slots, fit_error = forecast(data, features, measured, pose, templates, fit, check)
        indices = np.searchsorted(data.train, check)
        for key, value in out.items():
            by_method[key][indices] = value
        fold_info.append({'fit_ids': fit.tolist(), 'check_ids': check.tolist(), 'angles': angles[slots].tolist(),
                          'mean_log_dimension_error': float(np.mean(fit_error))})
        print(f'Object-disjoint silhouette and projection fold {i}/5 complete.', flush=True)
    simple = {key: metrics(data, value, data.train) for key, value in by_method.items()}
    transfer_metrics = {}
    plans = []
    for dimension, name in enumerate(('volume_mae_ml', 'energy_mae_kcal')):
        results = {}
        for key in ('matched', 'projected'):
            for strength in STRENGTHS:
                forecast_now = transfer(by_method['pooled'], by_method[key], train_reference, strength)
                results[(key, strength)] = metrics(data, forecast_now, data.train)[name]
        method, strength = min(results, key=results.get)
        plans.append((method, strength))
        transfer_metrics[name] = [{'method': key, 'strength': s, 'value': x} for (key, s), x in results.items()]
    lock = {'seed': SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
            'training_count': len(data.train), 'development_count': len(data.val), 'folds': fold_info,
            'training_only_selected': plans, 'reference_sha256': sha256(REFERENCE),
            'source_sha256': sha256(Path(__file__)), 'projection_template_sha256': sha256(data.root / 'geometry.npz'),
            'rgb_cache_sha256': {str(path): sha256(path) for path in (DINO, FOREGROUND, PROFILES)},
            'training_diagnostics': simple, 'training_oof_anchor': metrics(data, train_reference, data.train),
            'oof_residual_scores': transfer_metrics}
    atomic_json(output / 'training-lock.json', lock)
    out, slots, fit_error = forecast(data, features, measured, pose, templates, data.train, data.val)
    anchor = open_ledger(REFERENCE, data)
    combined = np.stack([transfer(out['pooled'], out[key], anchor, strength)[..., i]
                         for i, (key, strength) in enumerate(plans)], axis=-1)
    development = {'anchor': anchor, **out, 'locked_transfer': combined}
    for key, value in development.items():
        save_predictions(output / f'{key}.csv', data, value, data.val)
        result = metrics(data, value, data.val)
        print(f'{key}: {result["selection_score"]:.6%} | {result["volume_mae_ml"]:.3f} mL | '
              f'{result["energy_mae_kcal"]:.3f} kcal', flush=True)
    results = {'training_lock_sha256': sha256(output / 'training-lock.json'),
               'full_train_camera': {'angles': angles[slots].tolist(), 'mean_log_dimension_error': float(np.mean(fit_error))},
               'metrics': {key: metrics(data, value, data.val) for key, value in development.items()},
               'paired': paired(data, anchor, combined),
               'ledger_sha256': {key: sha256(output / f'{key}.csv') for key in development}}
    atomic_json(output / 'results.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(4):
        run(args.output)
