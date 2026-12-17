"""Evaluate a seed-7 class-consensus kcal/g correction with RGB mass kept fixed."""

import argparse
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_full_crossfit import OUTPUT as FULL
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_mass_density import OUTPUT, ROOT, SEED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


PHYSICAL = ROOT / 'metafood3d-v2-seed7-physical-archive-v1'
ANCHOR = ROOT / 'metafood3d-v2-break25-same-rgb-v1/rotate.csv'
EXPERTS = ('base', 'large', 'full')
TEMPERATURES = ((3., 6., 12., 24., 48.), (3., 6., 12., 24., 48.), (.25, .5, 1., 2., 4.))
SOURCES = {'full': (2,), 'frozen': (0, 1), 'consensus': (0, 1, 2)}
GATES = ('confidence', 'agree')
RULES = ('median', 'interval')
STRENGTH = (.25, .5, 1.)
MAX_DELTA = .50
AGREEMENT_BAND = .40
MIN_FOLDS_IMPROVED = 4
LOG_COLUMNS = ['mL', 'direct_kcal', 'grams', 'kcal_per_gram', 'mass_times_kcal_per_gram']


def inputs(data, bank, physical):
    bank_path = bank / 'class-banks.npz'
    physical_path = physical / 'physical.npz'
    bank_meta = read_json(bank / 'class-banks.json')
    physical_meta = read_json(physical / 'manifest.json')
    original = read_json(FULL / 'results.json')
    folds = data.folds(SEED)
    expected = [{'fit_ids': fit.tolist(), 'held_ids': held.tolist()} for fit, held in folds]
    for path, stamp, key in ((bank_path, bank_meta, 'archive_sha256'), (physical_path, physical_meta, 'sha256')):
        if (stamp['dataset'] != data.fingerprint or stamp['seed'] != SEED or stamp['images_per_prediction'] != 1
                or stamp['test_evaluations'] != 0 or stamp[key] != sha256(path)
                or [{name: f[name] for name in ('fit_ids', 'held_ids')} for f in stamp['folds']] != expected):
            raise ValueError(f'{path} has different seed, identities, or original held-object folds.')
    if (physical_meta['fold_archive_sha256'] != original['archive_sha256']
            or original['archive_sha256'] != sha256(FULL / 'paired-predictions.npz')
            or physical_meta['log_amount_columns'] != LOG_COLUMNS or bank_meta['banks'] != list(EXPERTS[:2])):
        raise ValueError('Unexpected class banks, quantity columns, or physical source archive.')
    for idx, fold in enumerate(physical_meta['folds'], 1):
        check = read_json(FULL / f'fold-{idx}' / 'complete.json')
        if (fold['checkpoint_sha256'] != check['checkpoint_sha256']
                or check['protocol'] != {**original['protocol'], 'fit_training_objects': fold['fit_ids'],
                                         'held_training_objects': fold['held_ids']}):
            raise ValueError('The physical cache does not share the original fold checkpoint provenance.')
    with np.load(bank_path, allow_pickle=False) as ref, np.load(physical_path, allow_pickle=False) as net:
        for store in (ref, net):
            if not np.array_equal(store['train_ids'], data.train) or not np.array_equal(store['dev_ids'], data.val):
                raise ValueError('A forecast archive changed the original object ordering.')
        if ref['label_names'].tolist() != data.labels:
            raise ValueError('A class archive changed the original class ordering.')
        train_score = np.concatenate((ref['train'], net['train_class_logits'][None]), axis=0)
        dev_score = np.concatenate((ref['development'], net['dev_class_logits_by_fold'][None]), axis=0)
        train_amount = net['train_log_amount'].astype(np.float64)
        dev_amount = net['dev_log_amount_by_fold'].astype(np.float64)
    if (train_score.shape != (3, len(data.train), VIEWS, len(data.labels))
            or dev_score.shape != (3, 5, len(data.val), VIEWS, len(data.labels))
            or train_amount.shape != (len(data.train), VIEWS, 5) or dev_amount.shape != (5, len(data.val), VIEWS, 5)
            or not all(np.isfinite(x).all() for x in (train_score, dev_score, train_amount, dev_amount))):
        raise ValueError('The keys do not contain finite one-image predictions for all original rows.')
    return train_score, dev_score, train_amount, dev_amount, bank_meta, physical_meta


def probabilities(scores, allowed, inverse_temperature):
    scaled = np.where(allowed, np.asarray(scores, dtype=np.float64) * inverse_temperature, -np.inf)
    exp = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def tune_temperatures(scores, allowed, labels):
    chosen = []
    for bank, candidates in zip(scores, TEMPERATURES, strict=True):
        losses = []
        for step in candidates:
            scores_ = probabilities(bank, allowed[:, None], step)
            observed = np.take_along_axis(scores_, labels[:, None, None], axis=-1)
            losses.append(-np.log(observed.clip(1.e-12)).mean())
        chosen.append(candidates[int(np.argmin(losses))])
    return chosen


def density_percentiles(posterior, labels, reference, counts):
    rows = np.argsort(reference, kind='stable')
    label = labels[rows]
    weights = posterior[..., label] / counts[label]
    cumulative = weights.cumsum(axis=-1)
    total = cumulative[..., -1:]
    quantiles = [np.clip((cumulative < q * total).sum(-1), 0, len(reference) - 1) for q in (.25, .50, .75)]
    return [reference[rows[q]] for q in quantiles]


def correction_candidates(scores, amounts, fit_labels, fit_density, temperatures, choices):
    if amounts.shape[-1] != len(LOG_COLUMNS) or scores.shape[1:-1] != amounts.shape[:-1]:
        raise ValueError('Energy scores and mass estimates must correspond to the same individual image.')
    counts = np.bincount(fit_labels, minlength=scores.shape[-1])
    settings = [probabilities(p, counts > 0, temperature) for p, temperature in zip(scores, temperatures, strict=True)]
    responses = {}
    # The exposed factor can be clipped independently of the log-mass and log-density heads.
    original_density = amounts[..., 4] - amounts[..., 2]
    for source in {case[0] for case in choices}:
        selected = np.stack([settings[i] for i in SOURCES[source]])
        belief = selected.mean(0)
        confidence = ((belief.max(-1) - .18) / .55).clip(0., 1.)
        support = belief @ (counts / (counts + 2.))
        consensus = np.all(selected.argmax(-1) == selected[0].argmax(-1)[None], axis=0)
        lower, median, upper = density_percentiles(belief, fit_labels, fit_density, counts)
        deltas = {'median': median - original_density, 'interval': np.clip(original_density, lower, upper) - original_density}
        for case in choices:
            if case[0] != source:
                continue
            _, gate, rule, strength = case
            gate_value = confidence * support if gate == 'confidence' else confidence * support * consensus
            responses[case] = strength * gate_value * deltas[rule].clip(-MAX_DELTA, MAX_DELTA)
    return responses


def energy(amounts, delta=0.):
    return np.exp(amounts[..., 4] + delta)


def train_selection(data, scores, amounts, mass):
    ceiling = data.targets[data.train].astype(np.float64)
    true_energy = ceiling[:, None, 1]
    reference_density = np.log(ceiling[:, 1].clip(1.e-5) / mass[data.train])
    baseline = np.abs(energy(amounts) - true_energy).mean(1)
    choices = [(source, gate, rule, strength) for source in SOURCES for gate in GATES for rule in RULES for strength in STRENGTH
               if source != 'full' or gate == 'confidence']
    estimates = {case: np.full(amounts.shape[:2], np.nan) for case in choices}
    allowed = np.zeros((len(data.train), len(data.labels)), dtype=bool)
    folds = data.folds(SEED)
    for fit, held in folds:
        allowed[np.searchsorted(data.train, held)] = np.bincount(data.classes[fit], minlength=len(data.labels)) > 0
    fold_temps = []
    for fit, held in folds:
        fi = np.searchsorted(data.train, fit)
        hi = np.searchsorted(data.train, held)
        temps = tune_temperatures(scores[:, fi], allowed[fi], data.classes[fit])
        fold_temps.append(temps)
        candidates = correction_candidates(scores[:, hi], amounts[hi], data.classes[fit], reference_density[fi], temps, choices)
        for case, value in candidates.items():
            estimates[case][hi] = energy(amounts[hi], value)
    if any(not np.isfinite(value).all() for value in estimates.values()):
        raise ValueError('Missing held-object density calibration.')
    flat = []
    for case, predictions in estimates.items():
        error = np.abs(predictions - true_energy).mean(1)
        changes = [float((error - baseline)[np.searchsorted(data.train, held)].mean()) for _, held in folds]
        flat.append({'recipe': list(case), 'energy_mae': float(error.mean()), 'fold_changes_kcal': changes,
                     'objective': float(error.mean() + .40 * np.std(changes)),
                     'folds_improved': int(np.count_nonzero(np.asarray(changes) < 0.))})
    best = min(flat, key=lambda record: record['objective'])
    deploy = best['folds_improved'] >= MIN_FOLDS_IMPROVED and best['objective'] < baseline.mean()
    temperatures = tune_temperatures(scores, allowed, data.classes[data.train])
    known_density = np.exp(amounts[..., 2] + reference_density[:, None])
    known_mass = np.exp(amounts[..., 4] - amounts[..., 2]) * mass[data.train, None]
    diagnostics = {'raw_energy_mae': float(baseline.mean()),
                   'energy_direct_mae': float(np.abs(np.exp(amounts[..., 1]) - true_energy).mean()),
                   'true_kcal_per_gram_energy_mae': float(np.abs(known_density - true_energy).mean()),
                   'true_mass_energy_mae': float(np.abs(known_mass - true_energy).mean()),
                   'rgb_mass_mae': float(np.abs(np.exp(amounts[..., 2]) - mass[data.train, None]).mean()),
                   'raw_class_top1': dict(zip(EXPERTS, (np.where(allowed[None, :, None], scores, -np.inf).argmax(-1)
                                                == data.classes[data.train][None, :, None]).mean((1, 2)).tolist()))}
    return best, deploy, temperatures, fold_temps, reference_density, flat, diagnostics, estimates[tuple(best['recipe'])]


def run(args):
    data = Development.load(PREPARED)
    scores, dev_scores, amounts, dev_amounts, banks, physical = inputs(data, args.banks, args.physical)
    mass = training_mass(data).astype(np.float64)
    args.output.mkdir(parents=True, exist_ok=True)
    stamp = read_json(args.anchor.with_name('results.json'))
    anchor_sha = sha256(args.anchor)
    if (stamp['protocol']['dataset'] != data.fingerprint or stamp['protocol']['seed'] != SEED
            or stamp['results'][args.anchor.stem]['ledger_sha256'] != anchor_sha):
        raise ValueError('The development anchor is not the original seed-7 RGB experiment.')
    route = {'seed': SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
             'source_sha256': sha256(Path(__file__)), 'bank_sha256': banks['archive_sha256'],
             'physical_sha256': physical['sha256'], 'anchor_sha256': anchor_sha,
             'min_folds_improved_for_transfer': MIN_FOLDS_IMPROVED, 'max_log_delta': MAX_DELTA,
             'transfer_agreement_band': AGREEMENT_BAND,
             'nutrition_workbook_sha256': read_json(data.root / 'dataset.json')['audit']['workbook_sha256']}
    best, deploy, temperatures, fold_temps, reference_density, flat, diagnostics, selected = train_selection(data, scores, amounts, mass)
    np.savez(args.output / 'calibration-oof.npz', ids=data.train, mass=np.exp(amounts[..., 2]),
             energy=energy(amounts), calibrated_energy=selected)
    atomic_json(args.output / 'training-lock.json', {'protocol': route, 'winner': best, 'transfer_selected': bool(deploy),
                'temperature_candidates': TEMPERATURES, 'fold_fit_temperatures': fold_temps, 'final_temperatures': temperatures,
                'all_candidates': flat, 'training_diagnostics': diagnostics})
    baseline_by_fold = energy(dev_amounts)
    pair_baseline = np.stack((np.exp(dev_amounts[..., 0]).mean(0), baseline_by_fold.mean(0)), -1)
    matched = []
    key = tuple(best['recipe'])
    bank_labels = data.classes[data.train]
    for fold in range(5):
        updates = correction_candidates(dev_scores[:, fold], dev_amounts[fold], bank_labels, reference_density, temperatures, [key])
        matched.append(energy(dev_amounts[fold], updates[key]))
    pair_calibrated = pair_baseline.copy()
    pair_calibrated[..., 1] = np.mean(matched, axis=0)
    incumbent = open_ledger(args.anchor, data)
    transfer_estimate = incumbent.copy()
    if deploy:
        original = np.log(incumbent[..., 1].clip(1.e-5))
        matched = np.log(pair_baseline[..., 1].clip(1.e-5))
        delta = np.log(pair_calibrated[..., 1].clip(1.e-5)) - matched
        confidence = np.exp(-.5 * ((original - matched) / AGREEMENT_BAND) ** 2)
        transfer_estimate[..., 1] = incumbent[..., 1] * np.exp(confidence * delta)
    developed = {'protocol': route, 'winner': best, 'transfer_selected': bool(deploy), 'training_diagnostics': diagnostics, 'scores': {}}
    modes = [('matched', pair_baseline, pair_baseline), ('matched-calibrated', pair_calibrated, pair_baseline),
             ('incumbent', incumbent, incumbent), ('incumbent-transferred', transfer_estimate, incumbent)]
    for name, prediction, reference in modes:
        if not np.array_equal(reference[..., 0], prediction[..., 0]):
            raise ValueError('Volume changed in an energy-only calibration.')
        path = args.output / f'{name}.csv'
        save_predictions(path, data, prediction, data.val)
        developed['scores'][name] = {'metrics': metrics(data, prediction, data.val), 'sha256': sha256(path),
                                      'paired_vs_reference': paired(data, reference, prediction)}
        print(name, developed['scores'][name]['metrics'], flush=True)
    atomic_json(args.output / 'summary.json', developed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--banks', type=Path, default=OUTPUT)
    parser.add_argument('--physical', type=Path, default=PHYSICAL)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--anchor', type=Path, default=ANCHOR)
    run(parser.parse_args())
