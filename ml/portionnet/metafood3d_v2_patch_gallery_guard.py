"""Gate training-gallery adjustments by per-image agreement and upper-portion protection."""

from itertools import product

import numpy as np
import torch

from . import metafood3d_v2_patch_gallery as gallery
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = gallery.OUTPUT.parent / 'portionnet-local-patch-gallery-guard-v1'
VOTERS = ('global_physical-slope_5', 'local_physical-slope_5',
          'global_size-slope_5', 'local_size-slope_5',
          'global_physical-slope_16', 'local_physical-slope_16',
          'global_size-slope_16', 'local_size-slope_16')
MODES = ('all-eight', 'physical-four', 'local-four')
AGREEMENT = ('direction', 'tight-band')


def suggestion(proposals, start, j, mode, trust):
    voters = [k for k in VOTERS if (mode == 'all-eight' or (mode == 'physical-four' and 'physical' in k)
                                    or (mode == 'local-four' and k.startswith('local')))]
    log = np.log1p(start[..., j])
    neighbors = np.stack([np.log1p(proposals[v][..., j]) for v in voters])
    delta = neighbors - log
    share = (delta > 0).mean(0)
    agreement = (share <= .25) | (share >= .75)
    if trust == 'tight-band':
        agreement &= np.ptp(neighbors, axis=0) <= .32
    return np.where(agreement, np.median(delta, axis=0).clip(-.3, .3), 0.)


def adjust(base, shift, cutoff, weight):
    # A high prediction may increase, while contradictory negative edits are suppressed.
    shift = np.where((base >= cutoff) & (shift < 0.), 0., shift)
    return np.where(shift != 0., np.maximum(0., np.expm1(np.log1p(base) + weight * shift)), base)


def select(data, base, recipes, seeds):
    y = data.targets[data.train, None].astype(np.float64)
    choices, trials = [], []
    for j in range(2):
        prior_error = np.abs(base[..., j] - y[..., j])
        stats = []
        for mode, trust in product(MODES, AGREEMENT):
            shifts = {s: suggestion(value, base, j, mode, trust) for s, value in recipes.items()}
            for percentile, weight in product((0., .50, .75), (.125, .25, .50)):
                repeats = []
                for seed, part in seeds.items():
                    delta = np.empty_like(prior_error)
                    large = np.zeros(len(base), bool)
                    by_fold = []
                    for f, h in part:
                        threshold = np.quantile(base[f, :, j], percentile)
                        edited = adjust(base[h, :, j], shifts[seed][h], threshold, weight)
                        delta[h] = abs(edited - y[h, :, j]) - prior_error[h]
                        large[h] = y[h, 0, j] > np.quantile(y[f, 0, j], .75)
                        by_fold.append(float(delta[h].mean()))
                    positive = y[:, 0, j] > 0
                    macro = [delta[data.classes[data.train] == c].mean() for c in np.unique(data.classes[data.train])]
                    repeats.append({'delta': float(delta.mean()), 'top_quartile': float(delta[large].mean()),
                                    'macro_class': float(np.mean(macro)),
                                    'mape_pp': float((delta[positive] / y[positive, :, j]).mean() * 100),
                                    'folds': by_fold})
                allowed = all(s['delta'] < 0 and s['top_quartile'] <= 0 and s['macro_class'] <= 0 and
                              s['mape_pp'] <= 0 and sum(v < 0 for v in s['folds']) >= 4 for s in repeats)
                stats.append({'config': [mode, trust, percentile, weight], 'seeds': repeats, 'eligible': allowed,
                              'worst_delta': max(s['delta'] for s in repeats)})
        stats.sort(key=lambda s: s['worst_delta'])
        choices.append(next((s['config'] for s in stats if s['eligible']), None))
        trials.append(stats)
    return choices, trials


def outcomes(choices, train, proposals, start, fit_rows=None):
    result = start.copy()
    if fit_rows is None:
        fit_rows = [(np.arange(len(train)), np.arange(len(start)))]
    for j, cfg in enumerate(choices):
        if cfg is None:
            continue
        mode, trust, percentile, weight = cfg
        delta = suggestion(proposals, start, j, mode, trust)
        for f, h in fit_rows:
            threshold = np.quantile(train[f, :, j], percentile)
            result[h, :, j] = adjust(start[h, :, j], delta[h], threshold, weight)
    return result


def run():
    data = Development.load(PREPARED)
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    known, outline, stamp = gallery.visual.rgb_inputs(data)
    prior = gallery.OUTPUT / 'training-lock.json'
    previous = read_json(prior)
    original = gallery.strong.tail.OUTPUT / 'locked-predictions.csv'
    if (previous['rgb_sha256'] != stamp or previous['dataset'] != data.fingerprint or
            previous['baseline_sha256'] != sha256(original) or previous['source_sha256'] != sha256(gallery.__file__)):
        raise ValueError('The original gallery protocol changed.')
    old_archive = gallery.OUTPUT / 'training-oof.npz'
    if previous['oof_sha256'] != sha256(old_archive):
        raise ValueError('Invalid training gallery.')
    with np.load(old_archive, allow_pickle=False) as saved:
        np.testing.assert_array_equal(data.train, saved['ids'])
        signed, base = saved['slots'], saved['base']
        recipes = {7: {name: saved[name] for name in VOTERS}}
    banks = np.empty((len(data.objects), VIEWS, 16, 18), np.float32)
    masks = np.zeros(banks.shape[:3], bool)
    banks[data.train], masks[data.train] = gallery.extract(data, data.train, device)
    seeds = {}
    for seed in gallery.SEEDS:
        seeds[seed] = []
        for fit, held in data.folds(seed):
            f, h = (np.searchsorted(data.train, ids) for ids in (fit, held))
            seeds[seed].append((f, h))
            if seed != 7:
                p = gallery.match(data, known, banks, masks, outline, fit, held, signed[h], device)
                for name in VOTERS:
                    recipes.setdefault(seed, {}).setdefault(name, np.empty_like(base))[h] = p[name]
    choices, checked = select(data, base, recipes, seeds)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    archive = OUTPUT / 'training-oof.npz'
    np.savez_compressed(archive, ids=data.train, slots=signed, base=base,
                        selected=outcomes(choices, base, recipes[7], base, seeds[7]))
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'source_sha256': sha256(__file__), 'training_oof_sha256': sha256(archive),
                       'prior_training_lock_sha256': sha256(prior), 'choices': choices, 'trials': checked,
                       'historical_test_evaluations': 0, 'development_labels_used_for_selection': 0,
                       'design_context': 'Upper-portion risk was also seen on the reused development set in the preceding experiment.'})
    banks[data.val], masks[data.val] = gallery.extract(data, data.val, device)
    slots = np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS))
    p = gallery.match(data, known, banks, masks, outline, data.train, data.val, slots, device)
    start = open_ledger(original, data)
    pred = outcomes(choices, base, p, start)
    ledger = OUTPUT / 'locked-predictions.csv'
    save_predictions(ledger, data, pred, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), pred)
    result = {'lock_sha256': sha256(lock), 'baseline': metrics(data, start, data.val), 'locked': metrics(data, pred, data.val),
              'paired': paired(data, start, pred), 'changed_images_per_endpoint': (pred != start).sum((0, 1)).tolist(),
              'ledger_sha256': sha256(ledger), 'views_per_prediction': 1, 'historical_test_evaluations': 0}
    atomic_json(OUTPUT / 'results.json', result)
    print('Training choices', choices, 'development', result['locked'], 'modified', result['changed_images_per_endpoint'], flush=True)


if __name__ == '__main__':
    run()
