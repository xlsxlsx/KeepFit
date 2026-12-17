"""Separate pair-based correction of volume and kcal per mL and protect large portions."""

from itertools import product

import numpy as np

from . import metafood3d_v2_paired_portion_residual as pairs
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = pairs.OUTPUT.parent / 'portionnet-paired-portion-density-v1'
MODES = ('energy-direct', 'density', 'agree-density', 'agree-size')


def shifts(raw, best, base):
    def signal(arm):
        absolute = raw[arm]
        anchor = np.log1p(base)
        return (absolute - anchor).clip(-1., 1.)
    direct, error = (signal(a) for a in ('amount-difference', 'error-difference'))
    concentration = direct[..., 1] - direct[..., 0]
    counterpart = error[..., 1] - error[..., 0]
    size = np.log1p(best[..., 0]) - np.log1p(base[..., 0])
    return {'energy-direct': direct[..., 1], 'density': concentration + size,
            'agree-density': np.where(concentration * counterpart > 0., concentration, 0.) + size,
            'agree-size': np.where(direct[..., 1] * size > 0., direct[..., 1], 0.)}


def apply(base, signal, cutoff, strength):
    delta = np.where((base > cutoff) & (signal < 0.), 0., signal).clip(-.4, .4)
    return np.where(delta != 0., np.expm1((np.log1p(base) + strength * delta).clip(0., 10.)), base)


def run():
    data = Development.load(PREPARED)
    parent = read_json(pairs.OUTPUT / 'training-lock.json')
    path = pairs.OUTPUT / 'training-oof.npz'
    if parent['source_sha256'] != sha256(pairs.__file__) or parent['training_oof_sha256'] != sha256(path):
        raise ValueError('The signed paired-food model changed.')
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ids'], data.train)
        slots = saved['slots']
        base, best = saved['base'], saved['selected']
        estimates = {key: saved[key] for key in pairs.ARMS}
    signal = shifts(estimates, best, base)
    splits = [(np.searchsorted(data.train, f), np.searchsorted(data.train, h)) for f, h in data.folds(7)]
    gold = data.targets[data.train, None, 1]
    masks = {k: np.zeros(len(base), bool) for k in pairs.stack.bins(data, data.train, data.train, 1)}
    for f, h in splits:
        for k, v in pairs.stack.bins(data, data.train[f], data.train[h], 1).items():
            masks[k][h] = v
    trials = []
    for mode, strength, q in product(MODES, (.0625, .125, .25, .50), (.25, .5, .75)):
        predicted = base[..., 1].copy()
        for f, h in splits:
            predicted[h] = apply(base[h, :, 1], signal[mode][h], np.quantile(base[f, :, 1], q), strength)
        score = pairs.stack.quantify(predicted, base[..., 1], gold, masks)
        change = abs(predicted - gold) - abs(base[..., 1] - gold)
        by_fold = [float(change[h].mean()) for f, h in splits]
        eligible = (max(score[k] for k in (*masks, 'mape_pp', 'overall')) <= 0. and
                    sum(x < 0. for x in by_fold) >= 4)
        trials.append({'config': [mode, strength, q], 'eligible': bool(eligible), 'by_fold': by_fold, **score})
    trials.sort(key=lambda r: r['overall'])
    selected = next((r for r in trials if r['eligible']), None)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lockfile = OUTPUT / 'training-lock.json'
    chosen_oof = base.copy()
    chosen_oof[..., 0] = best[..., 0]
    if selected:
        mode, weight, q = selected['config']
        for f, h in splits:
            chosen_oof[h, :, 1] = apply(base[h, :, 1], signal[mode][h], np.quantile(base[f, :, 1], q), weight)
    archive = OUTPUT / 'training-oof.npz'
    np.savez_compressed(archive, ids=data.train, slots=slots, base=base, selected=chosen_oof)
    atomic_json(lockfile, {'source_sha256': sha256(__file__), 'training_oof_sha256': sha256(archive),
        'dataset': data.fingerprint, 'parent_lock': sha256(pairs.OUTPUT / 'training-lock.json'),
        'design_context': 'After seeing that large development foods were underpredicted by the previous energy pair model.',
        'choices': selected, 'trials': trials, 'test_evaluations': 0, 'development_labels_used_in_selection': 0})
    look, outline, _ = pairs.gallery.visual.rgb_inputs(data)
    depth, _ = pairs.gallery.visual.checked_moge(pairs.DENSE, data, pairs.WEIGHT_SHA256)
    raw = pairs.proposals(data, look, outline, depth, data.train, data.val,
                          np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS)))
    strong = open_ledger(pairs.gallery.strong.tail.OUTPUT / 'locked-predictions.csv', data)
    paired_all = open_ledger(pairs.OUTPUT / 'all-predictions.csv', data)
    dev_signal = shifts(raw, paired_all, strong)
    summary = {}
    for name, row in [('locked', selected), ('pooled-best', trials[0]), ('volume-only', None)]:
        result = strong.copy()
        result[..., 0] = paired_all[..., 0]
        if row:
            mode, weight, q = row['config']
            result[..., 1] = apply(strong[..., 1], dev_signal[mode], np.quantile(base[..., 1], q), weight)
        ledger = OUTPUT / (name + '-predictions.csv')
        save_predictions(ledger, data, result, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), result)
        summary[name] = {'metrics': metrics(data, result, data.val), 'paired': paired(data, strong, result),
            'energy_groups': pairs.stack.quantify(result[..., 1], strong[..., 1], data.targets[data.val, None, 1],
            pairs.stack.bins(data, data.train, data.val, 1)), 'ledger_sha256': sha256(ledger)}
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lockfile), 'arms': summary,
                'baseline': metrics(data, strong, data.val), 'historical_test_evaluations': 0})
    print(selected, {k:v['metrics'] for k,v in summary.items()}, flush=True)


if __name__ == '__main__':
    run()
