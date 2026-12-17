"""Cross-fit a bounded one-image gate around the fixed MoGe-3 geometry correction."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import metafood3d_v2_seed7_moge3_dense_compare as prior
from . import metafood3d_v2_seed7_moge_capacity as matched
from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_dino_large_compare import ledger_arrays
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = matched.ROOT / 'metafood3d-v2-seed7-moge3-gate-v1'
ANCHOR = matched.ROOT / 'metafood3d-v2-seed7-area-shape-slopes-v1/shape-conditioned.csv'
BASE = 'moge2-base-400'
DENSE = 'moge3-dense-1225'
SOURCE_KEYS = ('moge2-small', 'moge2-base')
FIXED = np.array([.50, .25])
LIMIT = np.array([.375, .25])
CASES = [('constant', .025), ('coverage', .025), ('coverage', .25), ('geometry', .025), ('geometry', .25)]
STRENGTHS = (0., .25, .5, 1.)
FOLDS_TO_TRANSFER = 4
FOLD_VARIATION = .4


def correction(forecasts):
    return (np.log1p(forecasts[DENSE]) - np.log1p(forecasts[BASE])).clip(-.5, .5)


def features(caches, delta):
    base, dense = caches
    coverage = np.stack((np.minimum(base[..., 0], dense[..., 0]), base[..., 1], dense[..., 1],
                         dense[..., 1] - base[..., 1], np.abs(dense[..., 1] - base[..., 1])), axis=-1)
    area = dense[..., 19] - base[..., 19]
    form_base = base[..., 17] - base[..., 15]
    form_dense = dense[..., 17] - dense[..., 15]
    compact = form_dense - form_base
    relief = (dense[..., 20] - dense[..., 18]) - (base[..., 20] - base[..., 18])
    agreement = np.stack((area, np.abs(area), dense[..., 19], form_dense, compact, np.abs(compact), relief), axis=-1)
    return {'constant': np.ones((*delta.shape[:2], 1), dtype=np.float64), 'coverage': coverage.astype(np.float64),
            'geometry': np.concatenate((coverage, agreement, np.abs(delta)), axis=-1).astype(np.float64)}


def input_matrix(value, center, spread):
    return ((value.reshape(-1, value.shape[-1]) - center) / spread).clip(-4., 4.)


def fit_gate(value, before, travel, targets, scale, case):
    seed_everything(matched.SEED)
    name, regularization = case
    raw = value.reshape(-1, value.shape[-1])
    center = raw.mean(0) if name != 'constant' else np.zeros(1)
    spread = raw.std(0).clip(.025) if name != 'constant' else np.ones(1)
    x = torch.from_numpy(input_matrix(value, center, spread))
    current = torch.from_numpy(before.reshape(-1, 2))
    delta = torch.from_numpy(travel.reshape(-1, 2))
    expected = torch.from_numpy(np.repeat(targets, VIEWS, axis=0))
    normal = torch.from_numpy(scale)
    fixed = torch.from_numpy(FIXED)
    limit = torch.from_numpy(LIMIT)
    beta = torch.zeros((x.shape[1], 2), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([beta], lr=.7, max_iter=60, tolerance_grad=1.e-9, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        gate = fixed + limit * (x @ beta).tanh()
        prediction = (current + delta * gate).expm1().clamp_min(0.)
        error = F.smooth_l1_loss(prediction / normal, expected / normal, beta=.08)
        loss = error + regularization * beta.square().mean()
        loss.backward()
        return loss

    opt.step(closure)
    return {'center': center.tolist(), 'spread': spread.tolist(), 'beta': beta.detach().numpy().tolist()}


def gate_delta(model, value):
    matrix = input_matrix(value, np.asarray(model['center']), np.asarray(model['spread']))
    effect = (LIMIT * np.tanh(matrix @ np.asarray(model['beta']))).reshape(*value.shape[:2], 2)
    if ((FIXED + effect < -1.e-12) | (FIXED + effect > 1. + 1.e-12)).any():
        raise ValueError('Learned geometry gate exceeded its locked range.')
    return effect


def regenerate(data, rgb, outline, geometry, expected):
    target = np.zeros_like(data.targets, dtype=np.float64)
    target[data.train] = np.log1p(data.targets[data.train])
    vals = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in (BASE, DENSE)}
    for (fit, held), old in zip(data.folds(matched.SEED), expected, strict=True):
        if old != {'fit_objects': fit.tolist(), 'held_objects': held.tolist()}:
            raise ValueError('MoGe-3 prior used another seed-7 object fold ordering.')
        idx = np.searchsorted(data.train, held)
        forecast = matched.forecast(data, rgb, outline, geometry, fit, held, target)
        for key, name in zip(SOURCE_KEYS, (BASE, DENSE), strict=True):
            if np.isfinite(vals[name][idx]).any():
                raise ValueError('The source regeneration contained duplicate OOF object predictions.')
            vals[name][idx] = forecast[key]
        print(f'Regenerated original MoGe pair on held-object fold {sum(np.isfinite(vals[BASE][:, 0, 0]) > 0)}/{len(data.train)}.', flush=True)
    for key, arr in vals.items():
        archived = ledger_arrays(data, prior.OUTPUT / f'{key}-oof.csv', data.train)
        if not np.array_equal(arr, archived):
            raise ValueError(f'{key} OOF predictions differ from the original run.')
    return vals


def select(data, forecasts, geometry):
    delta = correction(forecasts)
    context = features(tuple(x[data.train] for x in geometry), delta)
    original = np.log1p(forecasts[BASE])
    fixed = np.expm1(original + delta * FIXED).clip(0.)
    truth = data.targets[data.train].astype(np.float64)
    scale = truth.mean(0)
    error = np.abs(fixed - truth[:, None]).mean(1)
    estimates = {case: np.full(fixed.shape, np.nan) for case in CASES}
    folds = data.folds(matched.SEED)
    for number, (fit, held) in enumerate(folds, 1):
        fi = np.searchsorted(data.train, fit)
        hi = np.searchsorted(data.train, held)
        for case in CASES:
            mode, _ = case
            model = fit_gate(context[mode][fi], original[fi], delta[fi], truth[fi], scale, case)
            estimates[case][hi] = gate_delta(model, context[mode][hi])
        print(f'Fitted gate candidates on seed-7 grouped fold {number}/5.', flush=True)
    if any(not np.isfinite(x).all() for x in estimates.values()):
        raise ValueError('An OOF gate did not predict the original complete training split.')
    candidates = []
    fixed_objective = float((error.mean(0) / scale).mean())
    for case, offsets in estimates.items():
        grid = []
        accepted = []
        for intensity in STRENGTHS:
            predicted = np.expm1(original + (FIXED + intensity * offsets) * delta).clip(0.)
            losses = np.abs(predicted - truth[:, None]).mean(1)
            fold_changes = np.stack([(losses - error)[np.searchsorted(data.train, valid)].mean(0) for _, valid in folds])
            fold_wins = (fold_changes < 0.).sum(0)
            base = losses.mean(0)
            objective = base + FOLD_VARIATION * fold_changes.std(0)
            allowed = (fold_wins >= FOLDS_TO_TRANSFER) | (intensity == 0.)
            accepted.append(np.where(allowed, objective, np.inf))
            grid.append({'strength': intensity, 'paired_fold_mae_changes': fold_changes.tolist(), 'mae': base.tolist(),
                         'objective': objective.tolist(), 'fold_wins': fold_wins.tolist()})
        eligible = np.stack(accepted)
        a = eligible.argmin(0)
        candidates.append({'mode': case[0], 'regularization': case[1], 'strength': [STRENGTHS[q] for q in a],
                           'score': float((eligible.min(0) / scale).mean()), 'grid': grid})
    best = min((entry for entry in candidates if entry['mode'] != 'constant'), key=lambda row: row['score'])
    deploy = best['score'] < fixed_objective and any(best['strength'])
    return best, bool(deploy), candidates, fixed, estimates, context, {'mae': error.mean(0).tolist(), 'score': fixed_objective}


def run(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = Development.load(matched.PREPARED)
    report = read_json(prior.OUTPUT / 'results.json')
    stamp = prior.OUTPUT / 'training-lock.json'
    reference = read_json(stamp)
    if (report['training_lock_sha256'] != sha256(stamp) or reference['dataset'] != data.fingerprint
            or reference['seed'] != matched.SEED or reference['test_evaluations'] != 0
            or reference['oof_locked_strengths']['dense3-over-base2'] != FIXED.tolist()):
        raise ValueError('The base and dense predictions must match the original fixed transfer protocol.')
    anchor_info = read_json(ANCHOR.with_name('results.json'))
    if (anchor_info['ledger_sha256'] != sha256(ANCHOR)
            or anchor_info['training_lock_sha256'] != sha256(ANCHOR.with_name('training-lock.json'))):
        raise ValueError('The fixed shape-conditioned anchor changed since it was selected.')
    rgb, outline, dino_sha = matched.rgb_inputs(data)
    geometry, base, dense, _ = prior.geometry(data, matched.BASE, prior.DENSE)
    if (base != reference['moge2_base'] or dense != reference['moge3_dense'] or dino_sha != reference['matched_dino_sha256']
            or sha256(matched.FOREGROUND) != reference['shared_rgb_outline_sha256']):
        raise ValueError('The MoGe or RGB covariates changed since the reference comparison.')
    args.output.mkdir(parents=True, exist_ok=False)
    forecast = regenerate(data, rgb, outline, geometry, reference['folds'])
    best, deploy, study, fixed, offsets, context, baseline = select(data, forecast, geometry)
    case = (best['mode'], best['regularization'])
    winner = fit_gate(context[case[0]], np.log1p(forecast[BASE]), correction(forecast), data.targets[data.train].astype(np.float64),
                      data.targets[data.train].astype(np.float64).mean(0), case)
    oof_file = args.output / 'training-oof.npz'
    np.savez(oof_file, ids=data.train, fixed=fixed, offset=offsets[case], **forecast)
    lock = {'dataset': data.fingerprint, 'seed': matched.SEED, 'source_sha256': sha256(Path(__file__)),
            'base_geometry_sha256': base['features_sha256'], 'dense_geometry_sha256': dense['features_sha256'],
            'prior_protocol_sha256': sha256(stamp), 'fixed_weights': FIXED.tolist(), 'gate_limits': LIMIT.tolist(),
            'images_per_prediction': 1, 'test_evaluations': 0, 'fold_wins_required': FOLDS_TO_TRANSFER,
            'baseline': baseline, 'candidates': study, 'winner': best, 'trained_gate': winner, 'deploy': deploy,
            'training_oof_sha256': sha256(oof_file), 'anchor_sha256': sha256(ANCHOR)}
    lock_path = args.output / 'training-lock.json'
    atomic_json(lock_path, lock)
    dev = {}
    for key in (BASE, DENSE):
        path = prior.OUTPUT / f'{key}.csv'
        if sha256(path) != report['candidates'][key]['ledger_sha256']:
            raise ValueError('Original development-only geometry prediction ledger changed.')
        dev[key] = open_ledger(path, data)
    gap = correction(dev)
    value = features(tuple(x[data.val] for x in geometry), gap)[case[0]]
    changes = gate_delta(winner, value) * gap
    control = np.expm1(np.log1p(dev[BASE]) + FIXED * gap).clip(0.)
    original = open_ledger(ANCHOR, data)
    routed = np.expm1(np.log1p(control) + changes * best['strength']).clip(0.) if deploy else control.copy()
    transmitted = np.expm1(np.log1p(original) + changes * best['strength']).clip(0.) if deploy else original.copy()
    variants = {'fixed': (control, control), 'matched-locked': (routed, control),
                'anchor': (original, original), 'anchor-locked': (transmitted, original)}
    outcome = {}
    for name, (est, base_values) in variants.items():
        path = args.output / f'{name}.csv'
        save_predictions(path, data, est, data.val)
        score = metrics(data, est, data.val)
        outcome[name] = {'metrics': score, 'ledger_sha256': sha256(path), 'paired': paired(data, base_values, est)}
        print(f'{name}: {score["selection_score"]:.8%}', flush=True)
    atomic_json(args.output / 'results.json', {'training_lock_sha256': sha256(lock_path), 'dataset': data.fingerprint,
                'seed': matched.SEED, 'test_evaluations': 0, 'images_per_prediction': 1,
                'winner': best, 'deploy': deploy, 'candidates': outcome})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
