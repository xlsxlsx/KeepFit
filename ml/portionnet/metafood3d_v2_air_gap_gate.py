"""Check if a single photograph identifies foods that benefit from cavity correction."""

from itertools import product

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr

from . import metafood3d_v2_voxel_shell as shell
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_selective_view_next import ranges
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUT = shell.OUTPUT
GATES = ('visible-gaps', 'predicted-gaps', 'both-gaps')
GAINS = (.125, .375, .75)
QUANTILES = (.50, .75)


def visible(frame):
    mask = frame.max(-1).reshape(112, 2, 112, 2).max((1, 3)) > 2
    if mask.sum() < 4:
        return 0.
    edge = mask & ~ndimage.binary_erosion(mask)
    points = np.column_stack(np.nonzero(edge))
    if len(points) < 3 or np.any(np.ptp(points, axis=0) == 0):
        return 0.
    h = ConvexHull(points)
    # Area plus half the perimeter approximates the area of the boundary pixels.
    return float(np.clip(1. - mask.sum() / (h.volume + .5 * h.area + 1.), 0., 1.))


def signals(data, fit, held, banks, train_geometry, gaps):
    vis, silhouette = banks
    k, q = shell.bank.visual_kernel(vis, fit, held)
    a, b = shell.bank.physical_kernel(silhouette, fit, held)
    f = np.searchsorted(data.train, fit)
    frac = -np.expm1(train_geometry[f, -1] - train_geometry[f, 0])
    predicted = shell.bank.readout(k + .35*a, q + .35*b, frac[:, None])[0].reshape(len(held), VIEWS).clip(0., 1.)
    cuts = np.array([np.quantile(np.median(gaps[fit], axis=1), QUANTILES), np.quantile(frac, QUANTILES)])
    panel = np.stack((gaps[held], predicted), axis=-1)
    return panel, cuts


def membership(signal, cut):
    visible_gap = signal[..., 0] >= cut[..., 0]
    model_gap = signal[..., 1] >= cut[..., 1]
    return (visible_gap, model_gap, visible_gap & model_gap)


def predict(base, readout, selected, config):
    gate, kernel, quantile, gain, direction = config
    shift = (np.log1p(readout[..., kernel]) - np.log1p(readout[..., 0])).clip(-.5, .5)
    if direction == 'only-decrease':
        shift = np.minimum(shift, 0.)
    active = selected[quantile][gate]
    pred = base.copy()
    pred[..., 0] = np.where(active, np.expm1(np.log1p(base[..., 0]) + gain * shift).clip(0.), base[..., 0])
    return pred


def sample_summary(data, piece, error, ids):
    delta = error[piece]
    chosen = ids[piece]
    summary = {'foods': len(chosen)}
    if len(chosen):
        draw = np.random.default_rng(417).integers(0, len(chosen), (10000, len(chosen)))
        summary.update({'mean_change_ml': float(delta.mean()), 'ci95_ml': np.quantile(delta[draw].mean(1), (.025, .975)).tolist(),
                        'improved_foods': int((delta < 0).sum()), 'class_examples':
                            [data.objects[j]['object_id'] for j in chosen[:8]]})
    return summary


def run():
    data = Development.load(PREPARED)
    manifest = read_json(OUT/'training-lock.json')
    verified = read_json(OUT/'results.json')
    if (sha256(shell.__file__) != manifest['code_sha256'] or manifest['dataset'] != data.fingerprint or
            sha256(OUT/'training-lock.json') != verified['training_lock_sha256']):
        raise ValueError('The paired voxel experiment changed.')
    source = OUT/'geometry-evaluation.npz'
    with np.load(source) as bank:
        np.testing.assert_array_equal(bank['train_ids'], data.train)
        geom, oof = bank['train_geometry'], bank['oof_ml']
    gallery = OUT.parent/'portionnet-local-patch-gallery-guard-v1'
    if sha256(gallery/'training-oof.npz') != read_json(gallery/'training-lock.json')['training_oof_sha256']:
        raise ValueError('The image-aligned baseline differs.')
    with np.load(gallery/'training-oof.npz', allow_pickle=False) as records:
        np.testing.assert_array_equal(records['ids'], data.train)
        base, slots = records['base'], records['slots']
    frames = data.rgb_cache()
    gaps = np.zeros(data.view_indices.shape)
    def calculate(ids):
        for i in ids:
            gaps[i] = [visible(frames[j]) for j in data.view_indices[i]]
    calculate(data.train)
    rgb, outline, _ = shell.bank.rgb_inputs(data)
    indices = np.arange(len(base))[:, None], slots
    aligned = oof[indices]
    s = np.full((*slots.shape, 2), np.nan)
    cuts = np.zeros((len(base), 1, 2, len(QUANTILES)))
    outside, inside = np.zeros((2, len(base)), bool)
    folds = []
    for fit, held in data.folds(7):
        h = np.searchsorted(data.train, held)
        full, threshold = signals(data, fit, held, (rgb, outline), geom, gaps)
        s[h] = full[np.arange(len(h))[:, None], slots[h]]
        cuts[h] = threshold
        outside[h], inside[h] = [v[:, 0] for v in ranges(data, fit, held)]
        folds.append(h)
    if not np.isfinite(s).all():
        raise ValueError('Missing grouped held foods.')
    flags = [membership(s, cuts[..., j]) for j in range(len(QUANTILES))]
    truth = data.targets[data.train, None, 0]
    ab = abs(base[..., 0] - truth)
    trials = []
    for config in product(range(len(GATES)), (1, 2, 3, 4), range(len(QUANTILES)), GAINS, ('both-directions', 'only-decrease')):
        p = predict(base, aligned, flags, config)
        delta = abs(p[..., 0] - truth) - ab
        scores = [float(delta[h].mean()) for h in folds]
        delta_mape = float((100*delta/truth.clip(.01)).mean())
        coverage = int((p[..., 0] != base[..., 0]).any(1).sum())
        valid = (coverage >= 30 and sum(d < 0. for d in scores) >= 4 and all(v <= 0. for v in
                 (delta_mape, delta[outside].mean(), delta[inside].mean())) and delta.mean() < 0.)
        trials.append({'config': list(config), 'mean_ml': float(delta.mean()), 'mape_change_pp': delta_mape,
                       'within_ml': float(delta[inside].mean()), 'outside_ml': float(delta[outside].mean()),
                       'fold_delta_ml': scores, 'foods_changed': coverage, 'eligible': bool(valid)})
    trials.sort(key=lambda row: row['mean_ml'])
    choice = next((t for t in trials if t['eligible']), None)
    lock = OUT/'gate-training-lock.json'
    atomic_json(lock, {'parent': verified['training_lock_sha256'], 'geometry_archive_sha256': sha256(source),
                       'source_sha256': sha256(__file__), 'gates': GATES, 'quantiles': QUANTILES, 'trials': trials,
                       'selected': choice, 'train_best': trials[0], 'development_evaluations': 0})
    print('Locked', choice, 'OOF best', trials[0], flush=True)
    calculate(data.val)
    signals_dev, cut = signals(data, data.train, data.val, (rgb, outline), geom, gaps)
    flags = [membership(signals_dev, cut[:, j]) for j in range(len(QUANTILES))]
    original = open_ledger(shell.REFERENCE, data)
    with np.load(source) as bank:
        np.testing.assert_array_equal(bank['held_ids'], data.val)
        dev, actual_geometry = bank['predicted_ml'], bank['held_geometry']
    frac = -np.expm1(actual_geometry[:, -1] - actual_geometry[:, 0])
    typical = np.median(-np.expm1(geom[:, -1] - geom[:, 0]))
    quality = {'constant_mae_pp': float(100 * abs(typical - frac).mean()),
               'predicted_mae_pp': float(100 * abs(signals_dev[..., 1] - frac[:, None]).mean()),
               'photo_vs_scan_spearman_per_food': float(spearmanr(np.median(signals_dev[..., 1], axis=1), frac).statistic),
               'visible_vs_scan_spearman_per_food': float(spearmanr(np.median(signals_dev[..., 0], axis=1), frac).statistic),
               'training_scan_cutoffs': cut[1].tolist(), 'training_visible_cutoffs': cut[0].tolist()}
    rows = {}
    for name, selected in (('locked', choice), ('train-best', trials[0])):
        p = predict(original, dev, flags, selected['config']) if selected else original.copy()
        ledger = OUT/(name+'-gated.csv')
        save_predictions(ledger, data, p, data.val)
        np.testing.assert_array_equal(p, open_ledger(ledger, data))
        rows[name] = {'metrics': metrics(data, p, data.val), 'changed_photos': int((p != original).any(-1).sum()),
                      'paired': paired(data, original, p), 'ledger_sha256': sha256(ledger)}
    # Summarize each food by its median view score for group reporting after locking the per-photo rules.
    groups = {name: np.median(signals_dev[..., n], axis=1) >= cut[n, 0]
              for n, name in enumerate(GATES[:2])}
    answer = data.targets[data.val, None, 0]
    alternatives = {'thin-shell-matched': (abs(dev[..., 2]-answer)-abs(dev[..., 0]-answer)).mean(1),
                    'wide-shell-matched': (abs(dev[..., 4]-answer)-abs(dev[..., 0]-answer)).mean(1)}
    groups_report = {key: {what: {tag: sample_summary(data, mask if tag == 'high' else ~mask, delta, data.val)
                                     for tag in ('high','low')} for what, delta in alternatives.items()}
                     for key, mask in groups.items()}
    thin = alternatives['thin-shell-matched']
    examples = [{'object': data.objects[data.val[j]]['object_id'], 'volume_ml': float(answer[j, 0]),
                 'thin_change_ml': float(thin[j])} for j in np.r_[np.argsort(thin)[:4], np.argsort(thin)[-4:]]]
    atomic_json(OUT/'gate-results.json', {'lock_sha256': sha256(lock), 'images_per_prediction': 1,
                'historical_test_evaluations': 0, 'gap_quality': quality, 'development': rows, 'groups': groups_report,
                'matched_example_extremes': examples})
    print('Development', quality, {k: v['metrics'] for k,v in rows.items()}, flush=True)


if __name__ == '__main__':
    run()
