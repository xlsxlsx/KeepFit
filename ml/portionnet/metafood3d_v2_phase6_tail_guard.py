"""Check whether one-sided portion transport preserves large incumbent estimates."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase6_tail as transport
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = transport.features.common.ROOT / 'metafood3d-v2-phase6-tail-guard-v1'


def shifts(reference, model):
    plain, scaled, agreed, support = np.moveaxis(model, -1, 0)
    base = np.log1p(reference)
    rise = (agreed - base).clip(0., .6)
    evidence = (scaled - plain).clip(0., .6)
    # A larger measured neighbor alone and an increased geometric quantity are different signals.
    candidate = np.minimum(rise, evidence)
    above_median = np.minimum(rise, (agreed - plain).clip(0., .6))
    down = np.minimum(scaled - base, 0.).clip(-.6, 0.)
    # Allow decreases among normal estimates only when the local distribution gives a narrow upper bound.
    low_range = ((base < support) & (support - plain < .6) & (scaled < plain))
    return {'upward': rise, 'positive_geometry': candidate, 'positive_consensus': above_median,
            'upward_with_low_scale_downward': rise + down * low_range}


def select(data, reference, models, folds):
    y = data.targets[data.train, None]
    rows = [np.searchsorted(data.train, query) for _, query in folds]
    group_masks = {name: np.zeros((len(data.train), 2), dtype=bool) for name in transport.tail_masks(data, *folds[0])}
    for (fit, query), row in zip(folds, rows, strict=True):
        for name, values in transport.tail_masks(data, fit, query).items():
            group_masks[name][row] = values
    trials = [[{'model': None, 'arm': None, 'strength': 0., 'eligible': True, 'tail_change': 0., 'mean_change': 0.}]
              for _ in range(2)]
    for name, model in models.items():
        for arm, shift in shifts(reference, model).items():
            for strength in transport.STRENGTHS:
                estimate = transport.apply(reference, shift, strength)
                delta = (np.abs(estimate - y) - np.abs(reference - y)).mean(1)
                for dim in range(2):
                    fold_change = [float(delta[row, dim].mean()) for row in rows]
                    tail_change = {k: float(delta[v[:, dim], dim].mean()) for k, v in group_masks.items()}
                    pooled = float(delta[:, dim].mean())
                    wins = sum(change < 0. for change in fold_change)
                    encourage = tail_change['above_class_training_max']
                    eligible = pooled < 0. and wins >= 4 and max(tail_change.values()) < 0.
                    trials[dim].append({'model': name, 'arm': arm, 'strength': strength, 'eligible': eligible,
                                        'tail_change': encourage, 'tail_changes': tail_change, 'mean_change': pooled,
                                        'fold_change': fold_change, 'wins': wins})
    choices = [min((x for x in arm if x['eligible']), key=lambda x: (x['tail_change'], x['mean_change'])) for arm in trials]
    return choices, trials


def run(stage, output):
    torch.set_num_threads(2)
    data = Development.load(transport.features.common.PREPARED)
    fold = data.folds(transport.features.common.SEED)
    strong, slots, energy = transport.incumbent.updated_reference(data)
    strong = strong[np.arange(len(slots))[:, None], slots].copy()
    strong[..., 1] = energy
    prior = transport.OUTPUT / 'training-lock.json'
    evidence = read_json(prior)
    archive = transport.OUTPUT / 'training-oof.npz'
    prior_plan = transport.OUTPUT / 'plan.json'
    if (evidence['oof_sha256'] != sha256(archive) or evidence['plan_sha256'] != sha256(prior_plan)
            or read_json(prior_plan)['source_sha256'] != sha256(transport.__file__)):
        raise ValueError('The first-round training evidence differs from its original lock.')
    with np.load(archive, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['ids'], data.train)
        np.testing.assert_array_equal(stored['slots'], slots)
        models = {key: stored[key] for key in stored.files if '/' in key}
    choices, attempts = select(data, strong, models, fold)
    sign = output / 'training-lock.json'
    receipt = {'source_sha256': sha256(__file__), 'parent_oof_sha256': sha256(archive),
               'parent_training_lock_sha256': sha256(prior), 'choices': choices, 'trials': attempts,
               'images_per_prediction': 1, 'test_evaluations': 0, 'development_evaluations': 0,
               'design': 'Round two followed the observed first-round development degradation. New choices use only training '
                         'objects and prioritize error on specimens larger than their own class training support.'}
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(sign, receipt)
        print('Locked', choices, flush=True)
        return
    if read_json(sign) != receipt:
        raise ValueError('Training-only decision changed.')
    if not any(x['strength'] for x in choices):
        print('All strengths zero. Development skipped.', flush=True)
        return
    bank, _ = transport.features.inputs(data)
    tr, _ = transport.features.read_features(data, 'train', data.train, slots)
    dev_slots = np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS))
    dv, _ = transport.features.read_features(data, 'dev', data.val, dev_slots)
    forecasts = transport.forecast(data, data.train, data.val, transport.gather(bank, data.train, slots, tr),
                                   transport.gather(bank, data.val, dev_slots, dv),
                                   {x['model'] for x in choices if x['strength']})
    base = open_ledger(transport.incumbent.ANCHOR, data)
    result = base.copy()
    for dim, choice in enumerate(choices):
        if choice['strength']:
            shift = shifts(base, forecasts[choice['model']])[choice['arm']][..., dim]
            result[..., dim] = transport.apply(base[..., dim], shift, choice['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    report = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, result, data.val),
              'paired': paired(data, base, result), 'tail': transport.stress_score(data, base, result),
              'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(sign), 'choices': choices,
              'learning_round': 2, 'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(output / 'results.json', report)
    print(f'Development composite {report["candidate"]["selection_score"]:.8%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    options = parser.parse_args()
    run(options.stage, options.output)
