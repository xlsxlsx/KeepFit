"""Combine preselected one-photo quantity and energy branches on identical, group-held views."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from . import metafood3d_v2_composition_mixture as mix
from . import metafood3d_v2_external_pergram as pergram
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'portionnet-single-joint-retest-v1'
PARENTS = {
    'reference': 'selective-rgb-tail', 'gallery': 'local-patch-gallery-guard',
    'pairs': 'paired-portion-density', 'recipe': 'composition-mixture', 'external': 'external-pergram',
}
SOURCES = (('gallery', 'pairs'), ('gallery', 'pairs', 'recipe', 'external'))


def folder(tag):
    return ROOT / ('portionnet-' + PARENTS[tag] + '-v1')


def training(data):
    sources = {}
    receipts = {}
    slots = None
    base = None
    for tag in ('gallery', 'pairs', 'recipe', 'external'):
        root = folder(tag)
        lock_path = root / 'training-lock.json'
        lock = read_json(lock_path)
        archive = root / 'training-oof.npz'
        digest = sha256(archive)
        if digest != lock.get('training_oof_sha256', lock.get('oof_sha256')):
            raise ValueError('Training forecast hash changed for ' + tag)
        receipts[tag] = [sha256(lock_path), digest]
        with np.load(archive, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['ids'], data.train)
            p = z['base' if 'base' in z else 'parent']
            if base is None:
                base, slots = p, z['slots']
            np.testing.assert_array_equal(slots, z['slots'])
            np.testing.assert_array_equal(base, p)
            if tag in ('gallery', 'pairs'):
                out = z['selected']
            elif tag == 'recipe':
                out = p.copy()
                n, mode, weight, direction = lock['choices']['protected']['config']
                out[..., 1] = mix.apply(p[..., 1], z[f'{n}__paired__{mode}'], weight, direction)
            else:
                out = p.copy()
                rule = lock['selection']['external']
                if rule['scope'] == 'protect-high':
                    raise ValueError('This experiment expects the signed only-down external recipe.')
                out[..., 1] = pergram.apply(p[..., 1], z[rule['method']], rule['strength'], rule['scope'], 0.)
            sources[tag] = out
    return base, sources, receipts


def dev(data):
    specs = {'reference': ('locked-predictions', ()), 'gallery': ('locked-predictions', ()),
             'pairs': ('locked-predictions', ('arms', 'locked')),
             'recipe': ('protected-paired-predictions', ('outcomes', 'protected-paired')),
             'external': ('external-predictions', ('results', 'external'))}
    out = {}
    for tag, (ledger, route) in specs.items():
        path = folder(tag) / (ledger + '.csv')
        recorded = read_json(folder(tag) / 'results.json')
        for k in route:
            recorded = recorded[k]
        if sha256(path) != recorded['ledger_sha256']:
            raise ValueError('Development ledger changed for ' + tag)
        out[tag] = open_ledger(path, data)
    return out.pop('reference'), out


def candidate(base, sources, endpoint, weights):
    z = np.log1p(base[..., endpoint])
    delta = sum(w * (np.log1p(sources[k][..., endpoint]) - z)
                for k, w in zip(SOURCES[endpoint], weights, strict=True))
    return np.expm1((z + np.clip(delta, -.7, .7)).clip(0., 11.))


def select(data, base, sources):
    truth = data.targets[data.train, None]
    fold_ids = [np.searchsorted(data.train, q) for _, q in data.folds(7)]
    decisions = {'fixed-split': [[1., 0.], [0., 0., 1., 0.]], 'balanced': [], 'largest-training-gain': []}
    details = []
    for t, names in enumerate(SOURCES):
        before = abs(base[..., t] - truth[..., t])
        tested = []
        for w in product((0., .5, 1.), repeat=len(names)):
            err = abs(candidate(base, sources, t, w) - truth[..., t]) - before
            group = err.mean(1)
            if not any(w):
                group = group * 0
            large = truth[:, 0, t] >= np.quantile(truth[:, 0, t], .75)
            changes = np.array([group[ix].mean() for ix in fold_ids])
            mape = float((group / truth[:, 0, t]).mean() * 100.)
            tested.append({'w': w, 'delta': float(group.mean()), 'fold_delta': changes.tolist(),
                           'trim_one': float(np.delete(group, group.argmin()).mean()), 'large': float(group[large].mean()),
                           'mape_pp': mape, 'allowed': bool(not any(w) or ((changes < 0).sum() >= 4 and
                             mape <= 0 and group[large].mean() <= 0 and np.delete(group, group.argmin()).mean() < 0))})
        decisions['balanced'].append(min((x for x in tested if x['allowed']), key=lambda x: x['delta'])['w'])
        decisions['largest-training-gain'].append(min(tested, key=lambda x: x['delta'])['w'])
        details.append(tested)
    return decisions, details


def audit(data, base, forecast):
    scale = data.targets[data.train].astype(np.float64).mean(0)
    truth = data.targets[data.val, None].astype(np.float64)
    dev_error = abs(forecast - truth).mean(1)
    change = ((dev_error - abs(base - truth).mean(1))/scale).mean(1) * 100.
    risk = (dev_error/scale).mean(1) * 100.
    def names(ix):
        return [{'food': data.objects[data.val[i]]['object_id'], 'error_contribution_pp': float(risk[i]/len(risk)),
                 'change_pp_for_food': float(change[i])} for i in ix]
    return {'improved_foods': int((change < 0.).sum()), 'worsened_foods': int((change > 0.).sum()),
            'change_after_drop_best': float(np.delete(change, change.argmin()).mean()),
            'worst_5': names(np.argsort(-risk)[:5]), 'best_gain': names([change.argmin()])}


def run(stage):
    data = Development.load(PREPARED)
    base, sources, receipts = training(data)
    proof = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'inputs': receipts,
             'photos_per_prediction': 1, 'historical_test_evaluations': 0}
    lockfile = OUTPUT / 'training-lock.json'
    if stage == 'train':
        decisions, details = select(data, base, sources)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        atomic_json(lockfile, {**proof, 'selection': decisions, 'all_trials': details,
                    'source_order': SOURCES, 'development_scored_in_selection': 0})
        return
    locked = read_json(lockfile)
    if any(v != locked[k] for k, v in proof.items()):
        raise ValueError('The selection inputs changed.')
    base, sources = dev(data)
    scale = data.targets[data.train].astype(np.float64).mean(0)
    out = {}
    values = []
    for name, weights in locked['selection'].items():
        forecast = np.stack([candidate(base, sources, t, w) for t, w in enumerate(weights)], -1)
        path = OUTPUT / (name + '-predictions.csv')
        save_predictions(path, data, forecast, data.val)
        np.testing.assert_array_equal(forecast, open_ledger(path, data))
        out[name] = {'metrics': metrics(data, forecast, data.val), 'paired': paired(data, base, forecast),
                     'influence': audit(data, base, forecast), 'sha256': sha256(path)}
        values.append(forecast)
    pool = np.stack([base, *sources.values(), *values])
    true = data.targets[data.val, None]
    lower, upper = pool.min(0), pool.max(0)
    nearest = np.clip(true, lower, upper)
    result = {'results': out, 'baseline': metrics(data, base, data.val), 'lock': sha256(lockfile),
              'available_interval_truth_diagnostic': metrics(data, nearest, data.val),
              'fraction_truth_outside': ((true < lower) | (true > upper)).mean((0, 1)).tolist(),
              'reference_units': scale.tolist(), 'historical_test_evaluations': 0}
    atomic_json(OUTPUT / 'results.json', result)
    print({k: (v['metrics']['selection_score'], v['paired']['composite_percentage_points']) for k,v in out.items()},
          'range diagnostic', result['available_interval_truth_diagnostic']['selection_score'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
