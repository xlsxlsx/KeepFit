"""Test whether predicted food category can recover the heat-density diagnostic gap."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import metafood3d_v2_paper_transfer as base
from . import metafood3d_v2_phase4_member as states
from .common import atomic_json, read_json, sha256


OUTPUT = base.kernels.ROOT / 'portionnet-deep-transfer-category-v1'
METHODS = ('dino', 'recipe', 'combined')
ESTIMATES = ('top1-density', 'posterior-density', 'anchor-guided-density')
MIN_CONFIDENCE = (0., .55, .75)
STRENGTHS = (.125, .25, .5, .75, 1.)


def fit(data, descriptors, mass, fitted, excluded):
    if not np.isin(fitted, data.train).all() or np.intersect1d(fitted, excluded).size:
        raise ValueError('Category densities require disjoint original training specimens.')
    categories, design, support = states.one_hot(data.classes[fitted])
    volume, energy = data.targets[fitted].astype(np.float64).T
    targets = np.column_stack((energy, energy / volume.clip(base.EPSILON), energy / mass[fitted]))
    medians = np.asarray([np.median(targets[members > 0], axis=0) for members in design.T])
    raw = []
    for rgb in descriptors:
        gram, cross = base.kernels.visual_kernel(rgb, fitted, excluded)
        raw.append(cross @ np.linalg.solve(gram.astype(np.float64) + .14 * np.eye(len(gram)), design))
    raw.append(np.mean(raw, axis=0))
    posterior = {name: states.posterior(scores, True, 12.).reshape(len(excluded), base.VIEWS, -1)
                 for name, scores in zip(METHODS, raw, strict=True)}
    return categories, medians, support, posterior


def options(anchor, categories, medians, posterior):
    volume = anchor[..., 0]
    category_energy = volume[..., None] * medians[:, 1]
    estimates = {}
    for method, model in posterior.items():
        recognized = model.argmax(-1)
        confidence = model.max(-1)
        guess = states.weighted_median(model.reshape(-1, len(categories)), medians[:, 1]).reshape(volume.shape)
        excess = (np.log1p(category_energy) - np.log1p(anchor[..., 1, None])) / .8
        guided = model * np.exp(-.5 * np.square(excess))
        guided /= guided.sum(-1, keepdims=True)
        robust = states.weighted_median(guided.reshape(-1, len(categories)), medians[:, 1]).reshape(volume.shape)
        estimates[method] = {'top1-density': volume * medians[recognized, 1], 'posterior-density': volume * guess,
                             'anchor-guided-density': volume * robust, 'confidence': confidence,
                             'class': categories[recognized]}
    return estimates


def modify(anchor, options, trial):
    if not trial['strength']:
        return anchor.copy()
    proposal = options[trial['model']]
    shift = (np.log1p(proposal[trial['arm']]) - np.log1p(anchor)).clip(-.6, .6)
    if trial['positive_only']:
        shift = shift.clip(0.)
    allowed = proposal['confidence'] >= trial['confidence']
    return base.transport.apply(anchor, shift * allowed, trial['strength'])


def select(data, folds, anchor, oof):
    scores = [{'model': None, 'strength': 0., 'eligible': True, 'mean_change': 0.}]
    truth = data.targets[data.train, 1].astype(np.float64)
    positive = truth > 0.
    prior = np.abs(anchor - truth[:, None])
    groups = [np.searchsorted(data.train, query) for _, query in folds]
    masks = {name: np.zeros(len(truth), np.bool_) for name in base.transport.tail_masks(data, *folds[0])}
    for row, (fit_ids, query) in zip(groups, folds, strict=True):
        for name, condition in base.transport.tail_masks(data, fit_ids, query).items():
            masks[name][row] = condition[:, 1]
    masks['within_or_below_class_max'] = ~masks['above_class_training_max']
    for model in METHODS:
        for arm in ESTIMATES:
            for confidence in MIN_CONFIDENCE:
                for positive_only in (False, True):
                    for strength in STRENGTHS:
                        rule = {'model': model, 'arm': arm, 'strength': strength, 'confidence': confidence,
                                'positive_only': positive_only}
                        estimate = modify(anchor, oof, rule)
                        change = (np.abs(estimate - truth[:, None]) - prior).mean(1)
                        group_changes = {name: float(change[mask].mean()) for name, mask in masks.items()}
                        by_fold = [float(change[row].mean()) for row in groups]
                        pooled = float(change.mean())
                        mape_change = float(100. * np.mean(change[positive] / truth[positive]))
                        wins = sum(value < 0. for value in by_fold)
                        eligible = wins >= 4 and pooled < 0. and max(group_changes.values()) <= 0. and mape_change <= 0.
                        scores.append({**rule, 'eligible': eligible, 'mean_change': pooled, 'fold_wins': wins,
                                       'by_fold': by_fold, 'group_changes': group_changes, 'mape_change_pp': mape_change})
    return min((x for x in scores if x['eligible']), key=lambda x: x['mean_change']), scores


def run(output):
    data = base.Development.load(base.kernels.PREPARED)
    source = read_json(base.OUTPUT / 'results.json')
    previous = base.OUTPUT / 'train-oof.npz'
    lock = base.OUTPUT / 'training-lock.json'
    if sha256(lock) != source['training_lock_sha256'] or sha256(previous) != read_json(lock)['oof_sha256']:
        raise ValueError('Expected completed, locked Phase 6 factorization comparison.')
    visual, _, digest = base.kernels.rgb_inputs(data)
    recipe, receipt = states.irclip.verify_features(data, states.irclip.IR_FEATURES, 768,
                                                   ['recipe_crop', 'recipe_full', 'recipe_parts'])
    mass = base.training_mass(data).astype(np.float64)
    with np.load(previous, allow_pickle=False) as archive:
        anchor_oof, slots = archive['incumbent'], archive['slots']
        np.testing.assert_array_equal(archive['train_ids'], data.train)
    output.mkdir(parents=True, exist_ok=False)
    plan_path = output / 'plan.json'
    atomic_json(plan_path, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'dino_features_sha256': digest,
                           'recipe_features_sha256': receipt['sha256'], 'phase6_ledger_sha256': sha256(base.PARENT),
                           'upstream_oof_sha256': sha256(previous), 'methods': list(METHODS), 'estimates': list(ESTIMATES),
                           'minimum_confidence': list(MIN_CONFIDENCE), 'strengths': list(STRENGTHS),
                           'seed': 7, 'uses_prior_dev_oracle_to_motivate_design': True, 'test_evaluations': 0})
    folds = data.folds(7)
    oof = {method: {name: np.full(anchor_oof.shape[:2], np.nan) for name in (*ESTIMATES, 'confidence', 'class')}
           for method in METHODS}
    for fit_ids, held in folds:
        row = np.searchsorted(data.train, held)
        classes, medians, _, full = fit(data, (visual, recipe), mass, fit_ids, held)
        local = {name: value[np.arange(len(row))[:, None], slots[row]] for name, value in full.items()}
        results = options(anchor_oof[row], classes, medians, local)
        for method, estimates in results.items():
            for arm, estimate in estimates.items():
                oof[method][arm][row] = estimate
    if not all(np.isfinite(x).all() for results in oof.values() for x in results.values()):
        raise ValueError('The grouped class predictions are incomplete.')
    choice, candidates = select(data, folds, anchor_oof[..., 1], oof)
    oof_path = output / 'train-oof.npz'
    np.savez_compressed(oof_path, ids=data.train, slots=slots,
                        **{f'{method}-{name}': v for method, arms in oof.items() for name, v in arms.items()})
    training_lock = output / 'training-lock.json'
    atomic_json(training_lock, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(oof_path), 'choice': choice,
                                'trials': candidates, 'development_evaluations': 0})
    print('Choice', choice, flush=True)

    anchor = base.open_ledger(base.PARENT, data)
    classes, medians, support, fitted = fit(data, (visual, recipe), mass, data.train, data.val)
    estimates = options(anchor, classes, medians, fitted)
    changed = anchor.copy()
    changed[..., 1] = modify(anchor[..., 1], estimates, choice)
    np.testing.assert_array_equal(anchor[..., 0], changed[..., 0])
    ledger = output / 'locked-predictions.csv'
    base.save_predictions(ledger, data, changed, data.val)
    np.testing.assert_array_equal(base.open_ledger(ledger, data), changed)
    dev_bank = output / 'dev-predictions.npz'
    np.savez_compressed(dev_bank, ids=data.val, **{f'{method}-{name}': v for method, arms in estimates.items() for name, v in arms.items()})

    truth = data.targets[data.val, 1].astype(np.float64)
    group_masks = base.scoring_masks(data)
    actual_class = data.classes[data.val]
    where = np.searchsorted(classes, actual_class)
    np.testing.assert_array_equal(classes[where], actual_class)
    cls_truth = actual_class[:, None]
    categories = {method: {'top1_pct': float(100. * (guess['class'] == cls_truth).mean()),
                           'high_confidence_images': int((guess['confidence'] >= .75).sum())}
                  for method, guess in estimates.items()}
    dev_mass = base.training_mass(replace(data, train=data.val))[data.val].astype(np.float64)
    classifier_oracles = {'known-class-median-kcal': np.broadcast_to(medians[where, :1], anchor.shape[:2]),
                          'known-class-density-phase6-volume': anchor[..., 0] * medians[where, 1, None],
                          'known-class-density-measured-grams': np.broadcast_to(
                              (dev_mass * medians[where, 2])[:, None], anchor.shape[:2])}
    energy = {'phase6': anchor[..., 1], 'locked': changed[..., 1],
              **{f'{model}-{arm}': values[arm] for model, values in estimates.items() for arm in ESTIMATES}}
    energy = {name: base.energy_scores(truth, v, group_masks) for name, v in energy.items()}
    oracles = {name: base.energy_scores(truth, v, group_masks) for name, v in classifier_oracles.items()}
    outcome = {'choice': choice, 'ledger_sha256': sha256(ledger), 'dev_archive_sha256': sha256(dev_bank),
               'training_lock_sha256': sha256(training_lock), 'classifier': categories, 'single_rgb': energy,
               'diagnostic_extra_information': oracles, 'min_train_same_category': int(support[where].min()),
               'locked_metrics': base.metrics(data, changed, data.val), 'locked_paired': base.paired(data, anchor, changed),
               'changed_energy_images': int(np.count_nonzero(changed[..., 1] != anchor[..., 1])),
               'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(output / 'results.json', outcome)
    print('RGB', {name: round(scores['mae'], 3) for name, scores in energy.items()}, flush=True)
    print('Diagnostic', {name: round(scores['mae'], 3) for name, scores in oracles.items()}, categories, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
