"""Calibrate the incumbent with signed residuals from visually similar training objects."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase5_unidepth_reference as reference
from . import metafood3d_v2_seed7_moge_capacity as features
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase6-local-calibration-v1')
SCALES = (0., .125, .25, .5, 1.)
GEOMETRIC_WEIGHT = .35
MODELS = ('constant', 'visual', 'visual-and-amount', 'visual-shape-and-amount')


def paired_distances(a, b):
    return (np.square(a).mean(-1, keepdims=True) + np.square(b).mean(-1) - 2. * (a @ b.T) / a.shape[-1]).clip(0.)


def neighborhood(bank, fit, query):
    rgb, outline = bank
    _, similarity = features.visual_kernel(rgb, fit, query)
    dims = [0, 1, 2, 3, 5, 12, 13]
    x = outline[..., dims]
    center = np.median(x[fit], axis=(0, 1))
    scale = x[fit].std((0, 1)).clip(.03)
    geometry = ((x - center) / scale).clip(-5., 5.)
    query_shape = geometry[query].reshape(-1, len(dims))
    fit_shape = np.median(geometry[fit], axis=1)
    return similarity, paired_distances(query_shape, fit_shape)


def weighted_middle(weights, value):
    order = np.argsort(value)
    ordered = weights[:, order]
    indices = (ordered.cumsum(1) < .5 * ordered.sum(1, keepdims=True)).sum(1)
    return value[order[np.minimum(indices, len(order) - 1)]]


def proposals(similarity, shape, fit_base, query_base, y):
    fit_midpoint = np.median(fit_base, axis=1)
    flat = query_base.reshape(-1, 2)
    logscale = lambda x: np.log(np.maximum(x, 25.))
    size_dist = paired_distances(logscale(flat), logscale(fit_midpoint))
    residual = np.median(y[:, None, :] - fit_base, axis=1)
    attention = (5. * (similarity - similarity.max(1, keepdims=True))).clip(-20., 0.)
    result = {'constant': np.broadcast_to(np.median(residual, axis=0), query_base.shape)}
    for model, logits in (('visual', attention), ('visual-and-amount', attention - 1.5 * size_dist),
                          ('visual-shape-and-amount', attention - 1.5 * size_dist - GEOMETRIC_WEIGHT * shape)):
        w = np.exp(logits - logits.max(1, keepdims=True))
        correction = np.stack([weighted_middle(w, residual[:, end]) for end in (0, 1)], axis=-1)
        result[model] = correction.reshape(query_base.shape)
    return result


def with_exact_energy(prediction, slots, energy):
    out = prediction.copy()
    out[np.arange(len(slots))[:, None], slots, 1] = energy
    return out


def select(data, bank, base, slots):
    y = data.targets[data.train].astype(np.float64)
    panels = {name: np.full_like(base, np.nan) for name in MODELS}
    folds = []
    for fit, held in data.folds(7):
        k, h = (np.searchsorted(data.train, x) for x in (fit, held))
        folds.append(h)
        sim, shape = neighborhood(bank, fit, held)
        for name, panel in proposals(sim, shape, base[k], base[h], y[k]).items():
            panels[name][h] = panel
    if not all(np.isfinite(x).all() for x in panels.values()):
        raise ValueError('Training fold predictions must cover every original training image.')
    where = np.arange(len(slots))[:, None], slots
    options = []
    for endpoint in (0, 1):
        cases = []
        for name, shift in panels.items():
            for strength in SCALES:
                results = {}
                evaluations = {'all_training_views': (base[..., endpoint], shift[..., endpoint]),
                               'three_aligned_views': (base[where][..., endpoint], shift[where][..., endpoint])}
                for group, (before, delta) in evaluations.items():
                    truth = y[:, None, endpoint]
                    diff = (np.abs((before + strength * delta).clip(0.) - truth) - np.abs(before - truth)).mean(1)
                    results[group] = {'delta': float(diff.mean()), 'fold_deltas': [float(diff[x].mean()) for x in folds]}
                eligible = not strength or all(x['delta'] < 0. and sum(v < 0. for v in x['fold_deltas']) >= 4 for x in results.values())
                cases.append({'model': name, 'strength': strength, 'groups': results, 'eligible': eligible,
                              'worst_delta': max(x['delta'] for x in results.values())})
        options.append(cases)
    return [min((x for x in cases if x['eligible']), key=lambda x: x['worst_delta']) for cases in options], options


def run(stage):
    data = Development.load(PREPARED)
    visual, outline, visual_sha = features.rgb_inputs(data)
    base, slots, energy = reference.updated_reference(data)
    base = with_exact_energy(base, slots, energy)
    bank = visual, outline
    rule_path = OUTPUT / 'training-lock.json'
    protocol = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'anchor_sha256': sha256(reference.ANCHOR),
                'visual_sha256': visual_sha, 'outline_sha256': sha256(features.FOREGROUND),
                'original_rgb_only': True, 'historical_test_evaluations': 0,
                'reference': 'Archived Phase 5 surrogate point estimates with the aligned energy update on three views.'}
    if stage == 'train':
        if rule_path.exists():
            raise FileExistsError(rule_path)
        choices, options = select(data, bank, base, slots)
        atomic_json(rule_path, {**protocol, 'choices': choices, 'options': options, 'development_evaluations': 0})
        print('Local residual choices:', [(x['model'], x['strength'], x['worst_delta']) for x in choices], flush=True)
        return
    lock = read_json(rule_path)
    if any(lock[k] != v for k, v in protocol.items()):
        raise ValueError('The training lock must match the development scoring environment.')
    if not any(x['strength'] for x in lock['choices']):
        print('Both local calibration strengths were zero in grouped training. No development candidate scored.')
        return
    path = OUTPUT / 'locked-predictions.csv'
    if path.exists():
        raise FileExistsError(path)
    before = open_ledger(reference.ANCHOR, data)
    sim, shape = neighborhood(bank, data.train, data.val)
    panels = proposals(sim, shape, base, before, data.targets[data.train].astype(np.float64))
    after = before.copy()
    for endpoint, rule in enumerate(lock['choices']):
        after[..., endpoint] = (before[..., endpoint] + rule['strength'] * panels[rule['model']][..., endpoint]).clip(0.)
    save_predictions(path, data, after, data.val)
    np.testing.assert_array_equal(open_ledger(path, data), after)
    result = {'baseline': metrics(data, before, data.val), 'candidate': metrics(data, after, data.val),
              'paired': paired(data, before, after), 'ledger_sha256': sha256(path),
              'lock_sha256': sha256(rule_path), 'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(OUTPUT / 'results.json', result)
    print(f"Local residual composite {result['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
