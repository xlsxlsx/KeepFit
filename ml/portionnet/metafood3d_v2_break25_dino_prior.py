"""Cross-fit semantic and physical DINOv2 retrieval on the v2 development split."""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_scale import REFERENCE, reference_arrays
from .metafood3d_v2_break25_tabular import FOREGROUND, normalize, scalar_targets, weighted_quantile
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


FEATURES = Path('research/portionnet/metafood3d-v2-break25-neural-v1/dinov2-features.npz')
OUTPUT = Path('research/portionnet/metafood3d-v2-break25-dino-prior-v1')
RECIPES = tuple((k, focus, scale) for k in (8, 24) for focus in (0., .75, 1.5) for scale in (0., .65, 1.))
MODES = ('visual', 'true_class')


def predict(data, features, outline, labels, fit, query):
    n = len(query) * VIEWS
    xk, kk = np.zeros((n, len(fit)), np.float32), np.zeros((len(fit), len(fit)), np.float32)
    xy = xk.copy()
    for x, weight in zip(features, (.55, .20, .25), strict=True):
        center = x[fit].mean((0, 1))
        anchor = normalize(x[fit].mean(1) - center)
        val = normalize(x[query].reshape(n, -1) - center)
        cross, gram = val @ anchor.T, anchor @ anchor.T
        xk += weight * (cross + np.exp(3. * (cross - 1.)))
        kk += weight * (gram + np.exp(3. * (gram - 1.)))
        xy += weight * cross
    known = data.classes[fit]
    count = np.bincount(known, minlength=len(data.labels))
    targets = np.eye(len(data.labels), dtype=np.float32)[known]
    kk.flat[::len(kk)+1] += .14
    class_score = xk @ cho_solve(cho_factor(kk), targets)
    class_score[:, count == 0] = -10.
    posterior = softmax(12. * class_score, axis=1)
    class_pred = posterior.argmax(1)
    appearance = softmax(14. * xy, axis=1)
    posterior = posterior[:, known] / count[known]
    truth = data.classes[query].repeat(VIEWS)
    class_match = known[None] == truth[:, None]
    class_match = np.where(class_match.any(1, keepdims=True), class_match, True)
    area = 1.5 * outline[..., 0]
    area_delta = area[query].reshape(-1, 1) - np.median(area[fit], axis=1)
    refs = labels[fit]
    output = {}
    for mode in MODES:
        for amount, focus, slope in RECIPES:
            strength = appearance * (posterior ** focus if mode == 'visual' else class_match)
            keep = np.argsort(-strength, axis=1)[:, :amount]
            p = np.take_along_axis(strength, keep, axis=1)
            adjustment = np.exp((slope * np.take_along_axis(area_delta, keep, axis=1)).clip(-2.1, 2.1))
            value = refs[keep]
            estimate = np.column_stack([weighted_quantile(value[..., t] * adjustment, p) for t in range(3)] +
                                       [weighted_quantile(value[..., 3], p)])
            output[mode, amount, focus, slope] = estimate.reshape(len(query), VIEWS, 4)
    return output, float((class_pred == truth).mean())


def run(args):
    data = Development.load(PREPARED)
    metadata = read_json(FEATURES.with_suffix('.json'))
    if metadata['inputs']['dataset'] != data.fingerprint or metadata['sha256'] != sha256(FEATURES):
        raise ValueError('Wrong DINOv2 data signature.')
    with np.load(FEATURES, allow_pickle=False) as file:
        features = [normalize(file[k].reshape(len(data.objects), VIEWS, -1)) for k in ('crop', 'full', 'parts')]
    with np.load(FOREGROUND, allow_pickle=False) as file:
        if file['fingerprint'].item() != data.fingerprint:
            raise ValueError('Wrong silhouette data signature.')
        outline = file['features']
    labels = scalar_targets(data)
    identity = np.full(len(data.objects), -1)
    identity[data.train] = np.arange(len(data.train))
    gathered, accuracies = {}, []
    args.output.mkdir(parents=True, exist_ok=True)
    for index, (fit, held) in enumerate(data.folds(7), 1):
        predictions, accuracy = predict(data, features, outline, labels, fit, held)
        accuracies.extend([accuracy] * len(held))
        for key, value in predictions.items():
            rows = gathered.setdefault(key, np.full((len(data.train), VIEWS, 4), np.nan, dtype=np.float32))
            rows[identity[held]] = value
        print(f'Fold {index}/5, class Top-1 {accuracy:.3%}', flush=True)
    y = labels[data.train, None, :]
    plan = {}
    for mode in MODES:
        candidates = [k for k in gathered if k[0] == mode]
        plan[mode] = {
            'volume': min(candidates, key=lambda k: np.abs(gathered[k][..., 0] - y[..., 0]).mean()),
            'energy': min(candidates, key=lambda k: np.abs(gathered[k][..., 1] - y[..., 1]).mean()),
            'mass': min(candidates, key=lambda k: np.abs(gathered[k][..., 2] - y[..., 2]).mean()),
            'density': min(candidates, key=lambda k: np.abs(gathered[k][..., 3] * y[..., 2] - y[..., 1]).mean()),
            'physical': min(candidates, key=lambda k: np.abs(gathered[k][..., 2] * gathered[k][..., 3] - y[..., 1]).mean()),
        }
    atomic_json(args.output / 'training-plan.json', dict(selected=plan, data_fingerprint=data.fingerprint,
                training_oof_class_top1=float(np.mean(accuracies)), features_sha256=sha256(FEATURES),
                source_sha256=sha256(Path(__file__)), training_objects=456, development_objects=51,
                history_test_objects=0, source_reference_sha256=sha256(REFERENCE)))
    dev, top1 = predict(data, features, outline, labels, data.train, data.val)
    ref = reference_arrays(data)
    base = ref[..., [0, 2]]
    results = {'base': base}
    for mode, chosen in plan.items():
        new_v = dev[chosen['volume']][..., 0]
        new_energy = dev[chosen['energy']][..., 1]
        physical = dev[chosen['physical']][..., 2] * dev[chosen['physical']][..., 3]
        density = dev[chosen['density']][..., 3]
        energy_prior = density * ref[..., 1]
        results[f'{mode}_direct'] = np.stack([new_v, new_energy], axis=-1)
        results[f'{mode}_physical'] = np.stack([new_v, physical], axis=-1)
        results[f'{mode}_density_reference_mass'] = np.stack([ref[..., 0], energy_prior], axis=-1)
        results[f'{mode}_density_true_mass_DIAGNOSTIC'] = np.stack([ref[..., 0], density * ref[..., 3]], axis=-1)
        for key in ('direct', 'physical', 'density_reference_mass'):
            results[f'{mode}_{key}_half'] = .5 * results[f'{mode}_{key}'] + .5 * base
    digest = {}
    for name, value in results.items():
        item = metrics(data, value, data.val)
        digest[name] = item
        save_predictions(args.output / f'{name}.csv', data, value, data.val)
        print(f"{name} {100 * item['selection_score']:.3f}% {item['volume_mae_ml']:.2f} mL "
              f"{item['energy_mae_kcal']:.2f} kcal", flush=True)
    atomic_json(args.output / 'summary.json', dict(metrics=digest, development_class_top1=top1,
                reference_rgb_blend=.5, evaluation_inputs_per_image=1, historical_test_predictions=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    with threadpool_limits(args.threads):
        run(args)
