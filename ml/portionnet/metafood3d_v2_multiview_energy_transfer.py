"""Test small energy corrections from joint RGB fusion on the existing three-view baseline."""

import argparse

import numpy as np

from . import metafood3d_v2_multiview_energy as study
from . import metafood3d_v2_phase11_multiview as reference
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = study.OUTPUT / 'transfer'
STEPS = (.125, .25, .5)


def updates(result):
    single, triple = result
    average = study.group(single).mean(2)
    gap = np.log(triple / average)
    mass, density, direct = gap.transpose(2, 0, 1)
    both = mass + density
    agree = np.where(both * direct > 0., np.sign(both) * np.minimum(abs(both), abs(direct)), 0.)
    return {k: v.clip(-.35, .35) for k, v in
            {'mass': mass, 'density': density, 'both': both, 'direct': direct, 'agreement': agree}.items()}


def screen(data, assets, labels, spec):
    base, slots, archive = reference.train_reference(data)
    base = study.group(base[..., 1]).mean(2)
    signed = np.arange(len(slots))[:, None], slots
    truth = labels[:, 2:3]
    high = truth[:, 0] >= np.quantile(truth, .75)
    error = abs(base - truth)
    candidates = {}
    for seed_folds in spec['folds']:
        oof = np.full((2, len(data.train), VIEWS, len(study.ENDPOINTS)), np.nan)
        folds = []
        for fold in seed_folds:
            fit, held = (np.array(fold[key]) for key in ('fit', 'held'))
            fit_rows, held_rows = (np.searchsorted(data.train, ids) for ids in (fit, held))
            oof[:, held_rows], _ = study.predict(study.make_kernels(assets, fit, held), labels[fit_rows], spec['penalties'])
            folds.append(held_rows)
        if not np.isfinite(oof).all():
            raise ValueError('Incomplete held-specimen results.')
        for mode, change in updates(oof).items():
            for strength in STEPS:
                delta = abs(base * np.exp(strength * change) - truth) - error
                trials = []
                for cohort in (delta, delta[signed]):
                    means = cohort.mean(1)
                    trials.append({'delta_kcal': float(means.mean()),
                                   'high_delta_kcal': float(means[high].mean()),
                                   'delta_without_largest_win': float(np.sort(means)[1:].mean()),
                                   'fold_delta_kcal': [float(means[h].mean()) for h in folds]})
                candidates.setdefault((mode, strength), []).extend(trials)
    ranked = []
    for (mode, strength), trials in candidates.items():
        eligible = all(t['delta_kcal'] < 0. and t['delta_without_largest_win'] < 0.
                       and t['high_delta_kcal'] <= 0. and sum(x < 0. for x in t['fold_delta_kcal']) >= 4
                       for t in trials)
        ranked.append({'mode': mode, 'strength': strength, 'eligible': eligible,
                       'worst_delta_kcal': max(t['delta_kcal'] for t in trials), 'trials': trials})
    best = min(ranked, key=lambda x: x['worst_delta_kcal'])
    selected = min((x for x in ranked if x['eligible']), key=lambda x: x['worst_delta_kcal'], default=None)
    return {'archived_phase7_oof_sha256': archive, 'signed_first_view_slots': slots.tolist(),
            'selected': selected, 'best_nonzero': best, 'trials': ranked}


def run(stage):
    data = Development.load(PREPARED)
    model_lock = study.OUTPUT / 'training-lock.json'
    spec = read_json(model_lock)
    assets = study.inputs(data)
    if assets[-1] != spec['inputs'] or data.fingerprint != spec['dataset'] or sha256(study.__file__) != spec['source_sha256']:
        raise ValueError('The matched four-arm inputs changed.')
    workbook, _, workbook_hash = study.workbook(data, data.train)
    train = study.targets_from(workbook)
    proof = {'source_sha256': sha256(__file__), 'model_lock_sha256': sha256(model_lock),
             'workbook_sha256': workbook_hash, 'dataset': data.fingerprint, 'historical_test_evaluations': 0}
    lock = OUTPUT / 'training-lock.json'
    if stage == 'train':
        atomic_json(lock, {**proof, **screen(data, assets, train, spec), 'development_labels_used_in_selection': 0})
        return
    selection = read_json(lock)
    if any(selection[k] != v for k, v in proof.items()):
        raise ValueError('Transfer inputs diverged from the training lock.')
    scorecard = read_json(study.OUTPUT / 'results.json')
    if sha256(study.SINGLE) != scorecard['single_reference_sha256'] or sha256(study.TRIPLE) != scorecard['triple_reference_sha256']:
        raise ValueError('A baseline prediction ledger changed.')
    base = open_ledger(study.TRIPLE, data)
    current = study.group(open_ledger(study.SINGLE, data)).mean(2)
    result, _ = study.predict(study.make_kernels(assets, data.train, data.val), train, spec['penalties'])
    proposals = updates(result)
    truth = data.targets[data.val, 1:2].astype(np.float64)
    high = truth[:, 0] >= np.quantile(train[:, 2], .75)
    draw = np.random.default_rng(67).integers(len(data.val), size=(10000, len(data.val)))
    scores = {}
    for label, baseline in (('prior-three', base), ('current-three', current)):
        for which in ('base', 'selected', 'best_nonzero'):
            candidate = None if which == 'base' else selection[which]
            estimate = baseline.copy()
            if candidate:
                estimate[..., 1] *= np.exp(candidate['strength'] * proposals[candidate['mode']])
            diff = estimate[..., 1] - truth
            path = OUTPUT / f'{label}-{which}.csv'
            save_predictions(path, data, estimate, data.val)
            np.testing.assert_array_equal(open_ledger(path, data), estimate)
            scores[f'{label}-{which}'] = {'metrics': metrics(data, estimate, data.val),
                                          'paired': study.comparison(diff, baseline[..., 1] - truth, draw),
                                          'high_kcal_mae': float(abs(diff[high]).mean()),
                                          'ledger_sha256': sha256(path)}
    atomic_json(OUTPUT / 'results.json', {**proof, 'training_lock_sha256': sha256(lock), 'scores': scores})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
