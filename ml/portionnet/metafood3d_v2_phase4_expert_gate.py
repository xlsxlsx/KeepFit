"""Route complementary signed quantity forecasts using same-image disagreement."""

import argparse

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import metafood3d_v2_phase4_distribution as distribution
from . import metafood3d_v2_phase4_residual as residual
from . import metafood3d_v2_phase4_shape_surface as shape
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_phase3_view_kernel import ANCHOR as ORIGINAL_ANCHOR
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-expert-gate-v1'
CONFIGS = (('static', .01), ('disagreement', .015), ('geometry', .04), ('geometry', .12))
STRENGTHS = (0., .25, .50, .75, 1.)


def sources(data, stage, strong):
    path = distribution.OUTPUT / 'training-oof.npz'
    lock = read_json(distribution.OUTPUT / 'training-lock.json')
    score = read_json(distribution.OUTPUT / 'results.json')
    dev_path = distribution.OUTPUT / 'locked-predictions.csv'
    if lock['oof_sha256'] != sha256(path) or score['ledger_sha256'] != sha256(dev_path):
        raise ValueError('The distribution candidate and its held predictions changed.')
    if any(not r['blend'] or r['strength'] <= 0 for r in lock['chosen']):
        raise ValueError('Cannot recover this signed component from the archived convex blends.')
    with np.load(path, allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank['ids'], data.train)
        np.testing.assert_array_equal(bank['frames'], data.view_indices[data.train])
        readers = np.stack([bank[r['arm']][..., j] for j, r in enumerate(lock['chosen'])], -1)

    prior_lock = read_json(residual.OUTPUT / 'training-lock.json')
    tracking = residual.OUTPUT / 'training-oof.npz'
    proof = read_json(residual.OUTPUT / 'results.json')
    correction_path = residual.OUTPUT / 'locked-predictions.csv'
    if prior_lock['oof_sha256'] != sha256(tracking) or proof['ledger_sha256'] != sha256(correction_path):
        raise ValueError('The signed residual correction changed.')
    with np.load(tracking, allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank['ids'], data.train)
        np.testing.assert_array_equal(bank['frames'], data.view_indices[data.train])
        np.testing.assert_array_equal(bank['strong'], strong)
        corrected = []
        for j, rule in enumerate(prior_lock['chosen']):
            signal = bank[f"{rule['mode']}-{rule['penalty']}"][..., j]
            corrected.append(residual.adjusted(strong[..., j], signal, rule['strength']))
        correction = np.stack(corrected, -1)
    references = {'distribution_oof_sha256': sha256(path), 'distribution_ledger_sha256': sha256(dev_path),
                  'sparse_residual_oof_sha256': sha256(tracking), 'sparse_residual_ledger_sha256': sha256(correction_path)}
    if stage == 'train':
        return (readers, correction), None, references

    teacher = open_ledger(dev_path, data)
    original = open_ledger(ORIGINAL_ANCHOR, data)
    ratio = np.asarray([r['strength'] for r in lock['chosen']])
    recovered = (teacher - (1. - ratio) * original) / ratio
    if recovered.min() < -1.e-8:
        raise ValueError('Expected physically nonnegative base forecasts after blend inversion.')
    check = open_ledger(correction_path, data)
    return (readers, correction), (recovered.clip(0.), check), references


def build_features(base, readers, outline, geometry):
    log_base = np.log1p(base)
    change = np.log1p(readers[0]) - log_base
    disagreement = np.concatenate((log_base, log_base[..., 1:2] - log_base[..., :1], change, np.abs(change)), axis=-1)
    context = np.stack((outline[..., 0], outline[..., 3], outline[..., 5], geometry[..., 10], geometry[..., 19],
                        geometry[..., 20] - 1.5 * geometry[..., 19]), axis=-1)
    return {'disagreement': disagreement, 'geometry': np.concatenate((disagreement, context), -1)}


def train_gate(training, query, base, candidates, labels, mode, penalty, dims):
    present = build_features(*training).get(mode)
    if present is None:
        known = np.ones((base.size, 1))
        held = np.ones((query[0].shape[0] * VIEWS, 1))
    else:
        width = present.shape[-1]
        sample = present.reshape(-1, width)
        center, spread = np.median(sample, axis=0), sample.std(0).clip(.05)

        def design(values):
            return np.column_stack((np.ones(len(values)), ((values - center) / spread).clip(-4., 4.)))

        known = design(sample)
        held = design(build_features(*query)[mode].reshape(-1, width))
    sibling_count = 2 if dims == 0 else 1
    train_diff = np.stack([c[..., dims] - base for c in candidates[:sibling_count]], axis=-1).reshape(-1, sibling_count)
    truth = np.broadcast_to(labels, base.shape).ravel()
    scale = truth.mean()
    residual = (base.ravel() - truth) / scale
    movement = train_diff / scale
    strength_cap = .55 / sibling_count

    def objective(flat):
        coef = flat.reshape(known.shape[-1], sibling_count)
        fraction = expit(known @ coef)
        error = residual + strength_cap * (movement * fraction).sum(1)
        smoothed = np.sqrt(error ** 2 + .025 ** 2)
        prior = coef.copy()
        prior[0] += 2.
        gradient = known.T @ ((error / smoothed)[:, None] * movement * fraction * (1. - fraction))
        return float(smoothed.mean() + .5 * penalty * np.square(prior).sum()), (
            strength_cap * gradient / len(error) + penalty * prior).ravel()
    initial = np.zeros((known.shape[-1], sibling_count))
    initial[0] = -2.
    solved = minimize(objective, initial.ravel(), jac=True, method='L-BFGS-B', options={'maxiter': 70})
    if not solved.success or not np.isfinite(solved.x).all():
        raise ValueError(f'Expert routing fit failed: {solved.message}')
    weights = strength_cap * expit(held @ solved.x.reshape(known.shape[-1], sibling_count))
    query_base = query[0][..., dims]
    displacement = np.stack([value[..., dims] - query_base for value in query[1][:sibling_count]], axis=-1)
    return (weights.reshape(*query_base.shape, sibling_count) * displacement).sum(-1)


def fit_inputs(anchor, members, sil, geom, ids):
    return anchor[ids], tuple(x[ids] for x in members), sil[ids], geom[ids]


def run(args):
    data = Development.load(common.PREPARED)
    strong, slots, energy = shape.updated_reference(data)
    a, dev, proof = sources(data, args.stage, strong)
    geometry, source = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    with np.load(common.FOREGROUND, allow_pickle=False) as store:
        outline = store['features']
    sil, geom = outline[data.train], geometry[data.train]
    truth = data.targets[data.train, None].astype(np.float64)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'source_sha256': sha256(__file__), 'seed': common.SEED, 'dataset': data.fingerprint, 'sources': proof,
            'outline_sha256': sha256(common.FOREGROUND), 'geometry_sha256': source['features_sha256'],
            'anchor_sha256': sha256(shape.PARENT), 'images_per_prediction': 1, 'test_evaluations': 0,
            'configs': [list(k) for k in CONFIGS], 'strengths': list(STRENGTHS),
            'nested_limitation': 'Second-level grouping uses first-level OOF archives whose fitting sets overlap.'}
    plan_path, output_lock, parts = (output / name for name in ('plan.json', 'training-lock.json', 'oof-shifts.npz'))
    if args.stage == 'train':
        if output_lock.exists():
            raise FileExistsError(output_lock)
        atomic_json(plan_path, plan)
        groups = [(np.searchsorted(data.train, fit), np.searchsorted(data.train, held)) for fit, held in data.folds(common.SEED)]
        archive = {}
        chosen, trials = [], []
        for j in (0, 1):
            decisions = []
            for mode, penalty in CONFIGS:
                shift = np.full(strong.shape[:2], np.nan)
                for fit, held in groups:
                    training, query = (fit_inputs(strong, a, sil, geom, x) for x in (fit, held))
                    shift[held] = train_gate(training, query, strong[fit, :, j], training[1], truth[fit, :, j], mode, penalty, j)
                if not np.isfinite(shift).all():
                    raise ValueError('Expert OOF is incomplete.')
                archive[f'{j}-{mode}-{penalty}'] = shift
                for strength in STRENGTHS:
                    checks = [(strong[..., j], shift)]
                    if j == 1:
                        checks.append((energy, shift[np.arange(len(slots))[:, None], slots]))
                    evidence = []
                    for base, move in checks:
                        difference = (np.abs((base + strength * move).clip(0.) - truth[..., j]) - np.abs(base - truth[..., j])).mean(1)
                        folds = [float(difference[k].mean()) for _, k in groups]
                        evidence.append({'delta': float(difference.mean()), 'fold_wins': sum(v < 0 for v in folds), 'folds': folds})
                    eligible = strength == 0. or all(x['fold_wins'] >= 4 and x['delta'] < 0 for x in evidence)
                    decisions.append({'mode': mode, 'penalty': penalty, 'strength': strength, 'evidence': evidence,
                                      'eligible': eligible, 'worst': max(x['delta'] for x in evidence)})
            chosen.append(min((x for x in decisions if x['eligible']), key=lambda x: x['worst']))
            trials.append(decisions)
            print(f'Grouped expert gate endpoint {j + 1}/2 complete.', flush=True)
        np.savez_compressed(parts, ids=data.train, frames=data.view_indices[data.train], **archive)
        atomic_json(output_lock, {'plan_sha256': sha256(plan_path), 'archive_sha256': sha256(parts), 'choices': chosen,
                                  'trials': trials, 'development_evaluations': 0, 'test_evaluations': 0})
        print('Expert gate locked:', [(r['mode'], r['strength']) for r in chosen], flush=True)
        return

    lock = read_json(output_lock)
    if read_json(plan_path) != plan or lock['plan_sha256'] != sha256(plan_path) or lock['archive_sha256'] != sha256(parts):
        raise ValueError('Expert gate training selection changed.')
    if not any(r['strength'] for r in lock['choices']):
        print('OOF selection kept the incumbent.', flush=True)
        return
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    base = open_ledger(shape.PARENT, data)
    training, query = (strong, a, sil, geom), (base, dev, outline[data.val], geometry[data.val])
    result = base.copy()
    for j, rule in enumerate(lock['choices']):
        if rule['strength']:
            drift = train_gate(training, query, strong[..., j], a, truth[..., j], rule['mode'], rule['penalty'], j)
            result[..., j] = (base[..., j] + rule['strength'] * drift).clip(0.)
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    scores = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, result, data.val),
              'paired': paired(data, base, result), 'test_evaluations': 0, 'development_evaluations': 1,
              'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(output_lock)}
    atomic_json(result_path, scores)
    print(f"Locked expert gate development {scores['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(p.parse_args())
