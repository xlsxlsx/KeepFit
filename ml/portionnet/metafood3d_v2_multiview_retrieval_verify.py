"""Check held-object errors and direction offsets for the frozen profile retrieval."""

import numpy as np

from . import metafood3d_v2_multiview_retrieval as experiment
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics


def predict(known, held, truth, slots, rules):
    requested = {tuple(row['key'][:-1]) for row in rules if row}
    proposals = dict(experiment.estimators(known, held, truth, slots, requested)) if requested else {}
    prediction = held[0].copy()
    for j, rule in enumerate(rules):
        if rule:
            method, size, field, strength = rule['key']
            prediction[..., j] = experiment.apply(held[0][..., j], proposals[(method, size, field)][..., j], strength, field)
    return prediction


def groups(data, anchor, prediction):
    train_targets, truth = data.targets[data.train].astype(float), data.targets[data.val].astype(float)
    train_classes, val_classes = data.classes[data.train], data.classes[data.val]
    high = np.stack([train_targets[train_classes == cls].max(0) for cls in val_classes])
    above = truth > high
    difference = np.abs(prediction - truth[:, None]).mean(1) - np.abs(anchor - truth[:, None]).mean(1)
    object_change = (difference / train_targets.mean(0)).mean(1) * 100.
    highest = int(np.argmax(np.abs(object_change)))
    in_order = np.argsort(object_change)
    restricted = []
    for j in range(2):
        ok = ~above[:, j]
        restricted.append({'above_class_max_count': int(above[:, j].sum()),
                           'inside_mae_delta': float(difference[ok, j].mean()),
                           'above_mae_delta': float(difference[~ok, j].mean())})
    return {'improved_objects': int((object_change < 0).sum()), 'worsened_objects': int((object_change > 0).sum()),
            'largest_absolute_change': {'object_id': data.objects[data.val[highest]]['object_id'],
                                        'signed_delta_pp': float(object_change[highest]),
                                        'after_removal_delta_pp': float(np.delete(object_change, highest).mean())},
            'after_removing_two_most_improved_delta_pp': float(object_change[in_order[2:]].mean()),
            'by_endpoint': restricted}


def target_summary(data, prediction, bootstrap):
    train_mean = data.targets[data.train].astype(float).mean(0)
    target = data.targets[data.val, None].astype(float)
    error = np.abs(prediction - target) / train_mean
    samples = error.mean((1, 2))[bootstrap].mean(1) * 100.
    cohort = error.mean((0, 2)) * 100.
    return {'bootstrap95_pct': np.quantile(samples, [.025, .975]).tolist(),
            'first_angle_scores_pct': cohort.tolist(), 'first_angle_cohorts_below_25': int((cohort < 25).sum()),
            'bootstrap_fraction_below_25': float((samples < 25.).mean())}


def main():
    data = Development.load(PREPARED)
    experiment.multi.verify_order(data)
    output = experiment.OUTPUT
    source = open_ledger(experiment.phase6.REFERENCE, data)
    lock_path, result_path = (output / name for name in ('training-lock.json', 'results.json'))
    lock, result = read_json(lock_path), read_json(result_path)
    if result['training_lock_sha256'] != sha256(lock_path) or lock['source_sha256'] != sha256(experiment.__file__):
        raise ValueError('Training lock changed after development replay.')
    bank, feature_hashes = experiment.bank_reader.inputs(data)
    if any(lock[k] != v for k, v in feature_hashes.items()):
        raise ValueError('Feature bank differs from the training lock.')
    base, slots, _ = experiment.multi.train_reference(data)
    precise, signed = experiment.phase6.base_oof(data)
    np.testing.assert_array_equal(slots, signed)
    base[np.arange(len(slots))[:, None], slots, 0] = precise
    training, development = [tuple([x[split] for x in v] if isinstance(v, list) else v[split] for v in bank)
                             for split in (data.train, data.val)]
    truth = data.targets[data.train].astype(float)
    bootstrap = np.random.default_rng(7).integers(0, len(data.val), (10000, len(data.val)))
    outcomes = {}
    for plan in experiment.PLANS:
        key = '-'.join(map(str, plan))
        rules = lock['choices'][key]
        known = experiment.descriptors(base, training, plan)
        ledger = output / f'{key}-predictions.csv'
        signed = open_ledger(ledger, data)
        if sha256(ledger) != result['scores'][key]['ledger_sha256']:
            raise ValueError(f'Prediction ledger changed for {key}.')
        scenarios = {'nominal': plan}
        for n in (-3, -2, -1, 1, 2, 3):
            scenarios[f'all_supplemental_{n:+d}'] = (0, *((i + n) % VIEWS for i in plan[1:]))
        scenarios['compounded'] = (0, *((i + 2 * (-1) ** n) % VIEWS for n, i in enumerate(plan[1:])))
        checks = {}
        for name, offsets in scenarios.items():
            if len(offsets) != len(set(offsets)):
                continue
            held = experiment.descriptors(source, development, offsets)
            prediction = predict(known, held, truth, slots, rules)
            checks[name] = {'offsets': offsets, 'average': metrics(data, held[0], data.val),
                            'retrieval': metrics(data, prediction, data.val),
                            'paired_against_single': paired(data, source, prediction)}
            if name == 'nominal':
                np.testing.assert_array_equal(signed, prediction)
                checks[name].update(target_summary(data, prediction, bootstrap))
                checks[name]['groups_against_average'] = groups(data, held[0], prediction)
        outcomes[key] = checks
        print(key, {name: f'{item["retrieval"]["selection_score"]:.4%}' for name, item in checks.items()}, flush=True)
    atomic_json(output / 'verification.json', {'data': data.fingerprint, 'checks': outcomes,
                'results_sha256': sha256(result_path), 'training_lock_sha256': sha256(lock_path), 'historical_test_evaluations': 0})


if __name__ == '__main__':
    main()
