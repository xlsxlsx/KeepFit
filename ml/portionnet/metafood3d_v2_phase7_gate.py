"""Train and replay volume-only gates over the locked Phase 6 geometry correction."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase6_tail as transport
from . import metafood3d_v2_phase6_tail_guard as guard
from . import metafood3d_v2_phase6_tail_portion_gate as phase6
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase7-gate-v1')
STRENGTHS = (.0625, .125, .25, .5, .75)
VOLUME_QUANTILES = (.25, .5, .65, .75, .85, .9)
SUPPORT_CUTOFFS = (.5, .7, .85, 1.)
LEARNED_CUTOFFS = (-.10, 0., .10, .20)
ARCHIVE = transport.OUTPUT / 'training-oof.npz'
PARENT_LEDGER = phase6.OUTPUT / 'volume-only-predictions.csv'
PARENT_RESULT = phase6.OUTPUT / 'results.json'


def volume_shift(reference, model):
    return guard.shifts(reference, model)['positive_geometry'][..., 0]


def learned_features(reference, primary, alternate):
    amount = np.log1p(reference)
    base, energy = np.moveaxis(amount, -1, 0)
    ref, scale, upward, support = np.moveaxis(primary[..., 0, :], -1, 0)
    ref2, scale2, upward2, support2 = np.moveaxis(alternate[..., 0, :], -1, 0)
    excess = base - support
    return np.stack((base, energy - base, excess, scale - ref, upward - base, base - ref,
                     scale2 - ref2, upward2 - base, support2 - support, base * excess), axis=-1)


def fit_benefit(train, query, base, truth, shift):
    # With an upward shift, normalized MAE benefit is strictly within [-1, 1].
    # Clipping edit weights keeps rare large portions from setting the whole boundary.
    probe = transport.apply(base, shift, .25)
    edit = probe - base
    active = edit > 1.e-7
    x = train[active]
    center = np.median(x, axis=0)
    spread = x.std(axis=0).clip(.08)
    x = ((x - center) / spread).clip(-5., 5.)
    x = np.column_stack((np.ones(len(x)), x))
    benefit = ((np.abs(base - truth) - np.abs(probe - truth))[active] / edit[active]).clip(-1., 1.)
    w = np.sqrt(edit[active].clip(.1, 12.))
    penalty = .2 * w.sum() * np.eye(x.shape[1])
    penalty[0, 0] = 0.
    coef = np.linalg.solve((x.T * w) @ x + penalty, x.T @ (w * benefit))
    xq = ((query - center) / spread).clip(-5., 5.)
    return coef[0] + xq @ coef[1:]


def all_gates(data, fit, reference, primary, alternate, expected_benefit):
    estimate = reference[..., 0]
    q85 = np.expm1(primary[..., 0, 3])
    size = volume_shift(reference, primary)
    size2 = volume_shift(reference, alternate)
    gates = {'none': np.ones_like(estimate),
             'depth-positive': (size2 > 0.).astype(float),
             'depth-similar': (size2 >= .5 * size).astype(float)}
    for q in VOLUME_QUANTILES:
        cutoff = np.quantile(data.targets[fit, 0].astype(np.float64), q)
        gates[f'volume-{q:g}'] = (estimate >= cutoff).astype(float)
    for ratio in SUPPORT_CUTOFFS:
        gates[f'support-{ratio:g}'] = (estimate >= ratio * q85).astype(float)
    for cutoff in LEARNED_CUTOFFS:
        gates[f'learned-{cutoff:g}'] = (expected_benefit >= cutoff).astype(float)
    gates['learned-continuous'] = (2. * expected_benefit).clip(0., 1.)
    return gates


def split_masks(data, fit, held):
    actual = data.targets[held, 0]
    upper = np.zeros(len(held), dtype=bool)
    within = np.zeros(len(held), dtype=bool)
    for cls in np.unique(data.classes[held]):
        group = data.classes[held] == cls
        support = data.targets[fit[data.classes[fit] == cls], 0]
        if len(support) >= 2:
            upper[group] = actual[group] > support.max()
            within[group] = (actual[group] >= support.min()) & (actual[group] <= support.max())
    return upper, within


def crossfit(data, folds, reference, primary, alternate):
    features = learned_features(reference, primary, alternate)
    base = reference[..., 0]
    truth = data.targets[data.train, None, 0]
    shift = volume_shift(reference, primary)
    g = {}
    upper, within = np.zeros((2, len(base)), dtype=bool)
    groups = []
    for fit, held in folds:
        f, h = (np.searchsorted(data.train, ids) for ids in (fit, held))
        expected = fit_benefit(features[f], features[h], base[f], truth[f], shift[f])
        panel = all_gates(data, fit, reference[h], primary[h], alternate[h], expected)
        for name, gate in panel.items():
            g.setdefault(name, np.full_like(base, np.nan))[h] = gate
        upper[h], within[h] = split_masks(data, fit, held)
        groups.append(h)
    if not all(np.isfinite(v).all() for v in g.values()):
        raise ValueError('Group folds must cover every aligned single training image.')
    return g, upper, within, groups


def trial_metrics(candidate, parent, truth, upper, within, groups):
    before = np.abs(parent - truth)
    after = np.abs(candidate - truth)
    change = (after - before).mean(1)
    fold_change = [float(change[h].mean()) for h in groups]
    return {'mae_change_ml': float(change.mean()), 'upper_mae_change_ml': float(change[upper].mean()),
            'within_mae_change_ml': float(change[within].mean()),
            'mape_change_pp': float(100. * ((after - before) / truth.clip(.01)).mean()),
            'fold_change_ml': fold_change, 'fold_wins': sum(x < 0. for x in fold_change),
            'edited_training_views': int(np.count_nonzero(candidate != parent))}


def choose(data, folds, base, model, alternate, strength_parent):
    g, upper, within, groups = crossfit(data, folds, base, model, alternate)
    shift = volume_shift(base, model)
    anchor = base[..., 0]
    truth = data.targets[data.train, None, 0]
    parent = transport.apply(anchor, shift, strength_parent)
    trials = []
    for name, gate in g.items():
        for strength in STRENGTHS:
            if name == 'none' and strength == strength_parent:
                continue
            candidate = transport.apply(anchor, shift * gate, strength)
            row = trial_metrics(candidate, parent, truth, upper, within, groups)
            eligible = (row['fold_wins'] >= 4 and row['mae_change_ml'] < 0. and row['upper_mae_change_ml'] <= 0.
                        and row['within_mae_change_ml'] <= 0. and row['mape_change_pp'] <= 0.)
            trials.append({'gate': name, 'strength': strength, **row, 'eligible': eligible})

    def best(rows):
        return min(rows, key=lambda r: (r['mae_change_ml'], r['upper_mae_change_ml']), default=None)

    choices = {'jointly-protected': best(r for r in trials if r['eligible']),
               'initial-volume': best(r for r in trials if r['gate'].startswith('volume-') and r['mape_change_pp'] <= 0.),
               'learned-benefit': best(r for r in trials if r['gate'].startswith('learned-') and r['mape_change_pp'] <= 0.),
               'second-depth-check': best(r for r in trials if r['gate'].startswith('depth-') and r['mape_change_pp'] <= 0.)}
    return choices, trials


def subgroup(data, prediction, before):
    upper, within = split_masks(data, data.train, data.val)
    true = data.targets[data.val, None, 0]
    return {name: {'objects': int(mask.sum()), 'phase6_mae_ml': float(np.abs(before[mask, :, 0] - true[mask]).mean()),
                   'candidate_mae_ml': float(np.abs(prediction[mask, :, 0] - true[mask]).mean())}
            for name, mask in (('above_class_max', upper), ('within_class_volume', within))}


def run(stage, output):
    torch.set_num_threads(2)
    data = Development.load(transport.features.common.PREPARED)
    folds = data.folds(transport.features.common.SEED)
    ref, slots, energy = transport.incumbent.updated_reference(data)
    ref = ref[np.arange(len(slots))[:, None], slots].copy()
    ref[..., 1] = energy
    phase6_result = read_json(PARENT_RESULT)
    prior = read_json(transport.OUTPUT / 'training-lock.json')
    p6_lock = phase6.OUTPUT / 'training-lock.json'
    p6 = read_json(p6_lock)['volume_choice']
    model_name = p6['model']
    fitting_names = (model_name, model_name + '-depthpro')
    if (p6['arm'] != 'positive_geometry' or prior['oof_sha256'] != sha256(ARCHIVE)
            or phase6_result['training_lock_sha256'] != sha256(p6_lock)
            or phase6_result['variants']['volume-only']['ledger_sha256'] != sha256(PARENT_LEDGER)):
        raise ValueError('The Phase 6 training or development anchor changed.')
    with np.load(ARCHIVE, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['ids'], data.train)
        np.testing.assert_array_equal(stored['slots'], slots)
        train, alternate = (stored[k] for k in fitting_names)
    signature = {'source_sha256': sha256(__file__), 'dataset': data.fingerprint, 'archive_sha256': sha256(ARCHIVE),
                 'phase5_sha256': sha256(transport.incumbent.ANCHOR), 'phase6_sha256': sha256(PARENT_LEDGER),
                 'phase6_lock_sha256': sha256(p6_lock), 'primary_model': model_name, 'second_model': fitting_names[1],
                 'images_per_prediction': 1, 'test_evaluations': 0}
    lock_path = output / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        choices, trials = choose(data, folds, ref, train, alternate, p6['strength'])
        atomic_json(lock_path, {**signature, 'choices': choices, 'trials': trials, 'development_evaluations': 0})
        print('Locked', choices, flush=True)
        return

    lock = read_json(lock_path)
    if any(lock[k] != value for k, value in signature.items()):
        raise ValueError('The trained gate no longer matches its inputs.')
    base = open_ledger(transport.incumbent.ANCHOR, data)
    parent = open_ledger(PARENT_LEDGER, data)
    bank, _ = transport.features.inputs(data)
    td, _ = transport.features.read_features(data, 'train', data.train, slots)
    dev_slots = np.broadcast_to(np.arange(VIEWS), base.shape[:2])
    dd, _ = transport.features.read_features(data, 'dev', data.val, dev_slots)
    known = transport.gather(bank, data.train, slots, td)
    query = transport.gather(bank, data.val, dev_slots, dd)
    dev_models = transport.forecast(data, data.train, data.val, known, query, set(fitting_names))
    m, n = (dev_models[k] for k in fitting_names)
    shift = volume_shift(base, m)
    np.testing.assert_array_equal(transport.apply(base[..., 0], shift, p6['strength']), parent[..., 0])
    np.testing.assert_array_equal(parent[..., 1], base[..., 1])
    features = learned_features(ref, train, alternate)
    dev_features = learned_features(base, m, n)
    prob = fit_benefit(features, dev_features, ref[..., 0], data.targets[data.train, None, 0], volume_shift(ref, train))
    gates = all_gates(data, data.train, base, m, n, prob)
    results = {}
    for name, rule in lock['choices'].items():
        if not rule:
            continue
        ledger = output / f'{name}-predictions.csv'
        if ledger.exists():
            raise FileExistsError(ledger)
        prediction = base.copy()
        prediction[..., 0] = transport.apply(base[..., 0], shift * gates[rule['gate']], rule['strength'])
        save_predictions(ledger, data, prediction, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), prediction)
        results[name] = {'metrics': metrics(data, prediction, data.val), 'delta_vs_phase6': paired(data, parent, prediction),
                         'subgroups': subgroup(data, prediction, parent), 'training_choice': rule,
                         'phase5_changed_volume_views': int(np.count_nonzero(prediction[..., 0] != base[..., 0])),
                         'ledger_sha256': sha256(ledger)}
    atomic_json(output / 'results.json', {'phase5': metrics(data, base, data.val), 'phase6': metrics(data, parent, data.val),
                                         'results': results, 'training_lock_sha256': sha256(lock_path),
                                         'development_evaluations': len(results), 'test_evaluations': 0})
    print({name: row['metrics']['selection_score'] for name, row in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
