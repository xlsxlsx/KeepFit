"""Lock the original-accuracy/resize-robustness trade-off by endpoint using training folds."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase9_resize_pairs as base
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/metafood3d-v2-phase9-resize-frontier-v1')
BUDGETS = (0., .5, 1., 2., 4.)
MIXES = (.125, .25, .5, .75, 1.)


def summarize(predictions, baseline_cfg, target, scale):
    baseline = predictions[baseline_cfg]
    truth = target[None, :, None, :]
    options = [(baseline_cfg, 0.)]
    ma = [100. * np.abs(baseline - truth).mean((1, 2)) / scale / 2.]
    zoom = [100. * np.abs(baseline[3:] - baseline[:1]).mean((0, 1, 2)) / scale / 2.]
    for cfg, matrix in predictions.items():
        if cfg == baseline_cfg:
            continue
        for value in MIXES:
            mix = (1. - value) * baseline + value * matrix
            options.append((cfg, value))
            ma.append(100. * np.abs(mix - truth).mean((1, 2)) / scale / 2.)
            zoom.append(100. * np.abs(mix[3:] - mix[:1]).mean((0, 1, 2)) / scale / 2.)
    ma = np.asarray(ma)
    zoom = np.asarray(zoom)
    original = ma[:, None, 0, 0] + ma[None, :, 0, 1]
    worst = np.maximum.reduce([ma[:, None, k, 0] + ma[None, :, k, 1] for k in range(1, len(base.source.VARIANTS))])
    drift = zoom[:, None, 0] + zoom[None, :, 1]
    choices = {}
    for allowed in BUDGETS:
        good = (original <= original[0, 0] + allowed) & (drift <= drift[0, 0])
        masked = np.where(good, worst, np.inf)
        best = masked.min()
        contenders = np.flatnonzero(masked == best)
        winner = contenders[np.argmin(original.ravel()[contenders])]
        v, e = np.unravel_index(winner, original.shape)
        choices[f'original-budget-{allowed:g}pp'] = {'endpoint_settings': [options[v], options[e]],
                    'original_composite_pct': float(original[v, e]), 'worst_transformed_composite_pct': float(worst[v, e]),
                    'mean_zoom_drift_pp': float(drift[v, e])}
    return choices


def run(stage):
    data = Development.load(PREPARED)
    known, _, train = base.source.cache(data, base.source.OUTPUT, 'train')
    truth = data.targets[data.train].astype(np.float64)
    old = base.OUTPUT / 'training-lock.json'
    previous = read_json(old)
    anchor = tuple(previous['selected']['original-only'])
    protocol = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'training_features_sha256': train['sha256'],
                'parent_lock_sha256': sha256(old), 'endpoints': ['volume_ml', 'energy_kcal'], 'test_evaluations': 0,
                'original_regressor': list(anchor), 'images_per_prediction': 1}
    lock = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        selected = summarize(base.oof(data, known, truth), anchor, truth, truth.mean(0))
        atomic_json(lock, {**protocol, 'selected': selected, 'development_evaluations': 0})
        print(selected, flush=True)
        return
    signed = read_json(lock)
    if any(signed[k] != value for k, value in protocol.items()):
        raise ValueError('The earlier training choices or inputs changed.')
    observed, _, dev = base.source.cache(data, base.source.OUTPUT, 'dev')
    if any(dev[k] != train[k] for k in ('source_sha256', 'checkpoint_sha256', 'variant_order')):
        raise ValueError('Different protocols produced training and development inputs.')
    configured = [anchor] + [tuple(cfg) for trial in signed['selected'].values() for cfg, _ in trial['endpoint_settings']]
    raw = base.forecast(known, observed, truth, tuple(dict.fromkeys(configured)))
    base_prediction = raw[anchor]
    panels = {'original-only': base_prediction}
    for label, selection in signed['selected'].items():
        result = base_prediction.copy()
        for dim, (cfg, frac) in enumerate(selection['endpoint_settings']):
            result[..., dim] = (1. - frac) * base_prediction[..., dim] + frac * raw[tuple(cfg)][..., dim]
        panels[label] = result
    out = OUTPUT / 'development-predictions.npz'
    if out.exists():
        raise FileExistsError(out)
    np.savez(out, ids=data.val, frames=data.view_indices[data.val], **panels)
    scores = base.model_cards(panels, data.targets[data.val].astype(np.float64), truth.mean(0))
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock), 'archive_sha256': sha256(out),
                'development_features_sha256': dev['sha256'], 'development_images_per_variant': dev['rows_per_variant'],
                'selected': signed['selected'], 'results': scores, 'test_evaluations': 0})
    for name, result in scores.items():
        print(name, result['scores']['original']['composite_pct'], result['worst_transformed_composite_pct'],
              result['average_zoom_drift_pp'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
