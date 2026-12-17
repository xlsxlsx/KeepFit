"""Test whether independent one-RGB estimates agree on how far a portion should move."""

from itertools import product

import numpy as np

from . import metafood3d_v2_single_joint_retest as active
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = active.ROOT / 'portionnet-single-consensus-gain-v1'
MODES = ('all', 'direction', 'agreement', 'portion', 'agreement-portion')
CAPS = (1., 3., 8.)


def evidence(base, sources, t):
    parent = base[..., t]
    alternatives = np.stack([sources[k][..., t] for k in active.SOURCES[t]], -1)
    diff = alternatives - parent[..., None]
    direction = diff.sum(-1)
    total = abs(diff).sum(-1)
    agreement = np.divide(abs(direction), total, out=np.zeros_like(total), where=total > 1.e-6)
    combined = active.candidate(base, sources, t, np.ones(len(active.SOURCES[t])))
    return combined-parent, agreement


def gain(delta, err, prior, shrink, cap):
    use = abs(delta) > 1.e-4
    magnitude = abs(delta[use])
    if not len(magnitude):
        return prior
    ratios = err[use] / delta[use]
    # The weights reproduce the loss in original physical units for each candidate gain.
    ratios = np.r_[ratios, prior]
    weight = np.r_[magnitude, shrink]
    order = np.argsort(ratios)
    mid = np.searchsorted(weight[order].cumsum(), weight.sum() / 2)
    return float(np.clip(ratios[order[mid]], 0., cap))


def make_groups(base, delta, agreement, boundary, mode):
    sign = (delta > 0).astype(int)
    certainty = (agreement > .8).astype(int)
    size = np.searchsorted(boundary, base)
    return {'all': np.zeros_like(sign), 'direction': sign, 'agreement': sign + 2 * certainty,
            'portion': sign + 2*size, 'agreement-portion': sign + 2*certainty + 4*size}[mode]


def estimate(fit, query, true_y, mode, cap, pseudo_foods):
    base, delta, agreement = fit
    nextbase, nextdelta, nextagreement = query
    cut = np.quantile(base, (.40, .80))
    train_group = make_groups(base, delta, agreement, cut, mode)
    held_group = make_groups(nextbase, nextdelta, nextagreement, cut, mode)
    err = true_y[:, None] - base
    # A pseudo-food has the median positive shift magnitude and the same number of rows as a training specimen.
    typical = np.median(abs(delta)[abs(delta) > 1.e-4]) * base.shape[1]
    shrink = pseudo_foods * typical
    prior = gain(delta, err, 1., shrink, cap)
    multipliers = np.full_like(nextbase, prior)
    for group in np.unique(held_group):
        mask = train_group == group
        multipliers[held_group == group] = gain(delta[mask], err[mask], prior, shrink, cap)
    # Keep a predicted amount positive, and cap a single extrapolation to a factor of two.
    return np.clip(nextbase + nextdelta * multipliers, .5 * nextbase, 2. * nextbase)


def diagnostic(data, base, combo):
    true = data.targets[data.val, None].astype(np.float64)
    u = (true[..., 0] / combo[..., 0])
    v = (true[..., 1] / true[..., 0]) / (combo[..., 1] / combo[..., 0])
    table = []
    for f, g in product((0., .25, .5, .75, 1.), repeat=2):
        x = combo.copy()
        x[..., 0] *= u ** f
        x[..., 1] *= (u ** f) * (v ** g)
        table.append({'true_volume_log_correction_fraction': f, 'true_density_log_correction_fraction': g,
                      'score_pct': 100. * metrics(data, x, data.val)['selection_score']})
    changed = combo - base
    # Ideal multiplier chosen separately for each endpoint of every image, in the joint direction only.
    bounds = {}
    for limit in (1., 3., 8., 1000000.):
        extension = (base + limit * changed).clip(min=0.)
        best = np.clip(true, np.minimum(base, extension), np.maximum(base, extension))
        bounds[str(limit)] = metrics(data, best, data.val)
    return {'truth_assisted_factor_grid': table, 'truth_assisted_directional_gain': bounds}


def run():
    data = Development.load(PREPARED)
    base, src, receipts = active.training(data)
    gold = data.targets[data.train].astype(np.float64)
    folds = [(np.searchsorted(data.train, f), np.searchsorted(data.train, h)) for f, h in data.folds(7)]
    choices = {'unit-cap': [], 'extended': [], 'overall-training-best': []}
    grid = []
    for t in (0, 1):
        panel = (base[..., t], *evidence(base, src, t))
        ordinary = (panel[0] + panel[1])
        old = abs(ordinary - gold[:, t:t+1])
        rows = []
        for mode, cap, prior in product(MODES, CAPS, (12., 48.)):
            pred = np.full_like(ordinary, np.nan)
            for f, h in folds:
                pred[h] = estimate(tuple(x[f] for x in panel), tuple(x[h] for x in panel),
                                   gold[f, t], mode, cap, prior)
            delta = (abs(pred - gold[:, t:t+1]) - old).mean(1)
            changes = np.array([delta[h].mean() for _, h in folds])
            rows.append({'config': [mode, cap, prior], 'delta': float(delta.mean()), 'fold': changes.tolist(),
                         'mape_pp': float(100.*(delta / gold[:, t]).mean()),
                         'eligible': bool((changes < 0).sum() >= 4 and delta.mean() < 0.)})
        fallback = {'config': None, 'delta': 0.}
        for k in choices:
            values = [r for r in rows if (k == 'overall-training-best' or r['eligible']) and
                      (k != 'unit-cap' or r['config'][1] == 1.) and (k != 'extended' or r['config'][1] > 1.)]
            choices[k].append(min([fallback, *values], key=lambda row: row['delta']))
        grid.append(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'sha256': sha256(__file__), 'inputs': receipts,
                       'decisions': choices, 'trials': grid, 'dev_labels_in_selection': 0})
    heldbase, devsrc = active.dev(data)
    ref = open_ledger(active.OUTPUT / 'balanced-predictions.csv', data)
    # Reconstruct the signed balanced parent chosen by the earlier training rule before comparison.
    locked = read_json(active.OUTPUT / 'training-lock.json')['selection']['balanced']
    if not all(np.all(np.array(w) == 1.) for w in locked):
        raise ValueError('The fitted common direction no longer matches its parent.')
    results = {}
    for tag, pair in choices.items():
        pred = ref.copy()
        for t, row in enumerate(pair):
            fit = (base[..., t], *evidence(base, src, t))
            query = (heldbase[..., t], *evidence(heldbase, devsrc, t))
            np.testing.assert_allclose(query[0]+query[1], ref[..., t], rtol=1.e-12)
            if row['config'] is not None:
                pred[..., t] = estimate(fit, query, gold[:, t], *row['config'])
        path = OUTPUT / (tag + '-predictions.csv')
        save_predictions(path, data, pred, data.val)
        np.testing.assert_array_equal(pred, open_ledger(path, data))
        results[tag] = {'metrics': metrics(data, pred, data.val), 'paired_vs_combined': paired(data, ref, pred),
                        'paired_vs_original': paired(data, heldbase, pred), 'sha256': sha256(path)}
    atomic_json(OUTPUT / 'results.json', {'lock_sha256': sha256(lock), 'results': results,
                'diagnostic': diagnostic(data, heldbase, ref), 'historical_test_evaluations': 0})
    print('Gain estimates', {k:v['metrics']['selection_score'] for k,v in results.items()}, flush=True)


if __name__ == '__main__':
    run()
