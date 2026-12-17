"""Fit cubic amount differences from paired training renders in a kernel readout."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase3_view_kernel as reference
from . import metafood3d_v2_seed7_paired_rgb_wide as wide
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


COMMON = wide.prior.common
OUTPUT = COMMON.ROOT / 'metafood3d-v2-phase4-synthetic-secant-v1'
MID = 'original-only'
PAIR_WEIGHTS = (.05, .2, .8, 3.2)
STRENGTHS = (0., .125, .25, .5, .75, 1.)
VARIANTS = ('geometry-secants', 'aligned-rgb-secants')


def arm_name(kind, weight):
    return f'{kind}-{weight:g}'


def physical_geometry(geometry, shifts, fit, held, member):
    train = geometry[fit]
    q = np.quantile(train.reshape(-1, train.shape[-1]), (.05, .5, .95), axis=0).astype(np.float32)
    spread = ((q[2] - q[0]) / 3.2897).clip(.025)

    def standardize(x):
        return ((x - q[1]) / spread).clip(-5., 5.)

    base = np.median(standardize(train), axis=1)
    altered = np.median(train[member], axis=1)[:, None, :] + shifts
    altered[..., :2] = altered[..., :2].clip(0., 1.)
    altered[..., 2:4] = altered[..., 2:4].clip(.001)
    fit_values = np.concatenate((base, standardize(altered).reshape(-1, train.shape[-1])))
    held_values = standardize(geometry[held]).reshape(len(held) * VIEWS, -1)
    kernel = wide.prior.virtual.geometry_kernel
    return COMMON.GEO_WEIGHT * kernel(fit_values, fit_values), COMMON.GEO_WEIGHT * kernel(held_values, fit_values)


def kernel_panels(sources, shifts, fit, held):
    ordered = sources['eligible']
    present = np.isin(ordered, fit)
    owners = ordered[present]
    positions = np.searchsorted(fit, owners)
    nx = len(fit)
    if not np.array_equal(fit[positions], owners) or np.intersect1d(owners, held).size:
        raise ValueError('All original and virtual views of a specimen must stay in one fold.')
    template = positions.repeat(2)
    support = np.r_[np.arange(nx), template]
    outline, held_outline = COMMON.physical_kernel(sources['outline'], fit, held)
    geometry, held_geometry = physical_geometry(sources['geometry'], sources['geo_wider'][present], fit, held, positions)
    contribution = .4 * outline[np.ix_(support, support)] + geometry
    held_contribution = .4 * held_outline[:, support] + held_geometry
    appearance, held_appearance = COMMON.visual_kernel(sources['rgb'], fit, held)
    shifted, held_shifted = wide.prior.moved_visual(sources['rgb'], shifts, fit, held, present, template, 1.)
    control = (appearance[np.ix_(support, support)] + contribution, held_appearance[:, support] + held_contribution)
    aligned = (shifted + contribution, held_shifted + held_contribution)
    return dict(zip(VARIANTS, (control, aligned), strict=True)), owners, positions


def contrast_matrix(nfit, positions):
    """One observation at each real object plus lower and upper log-quantity differences."""
    total = nfit + 2 * len(positions)
    operator = np.eye(total, dtype=np.float64)
    altered = np.arange(nfit, total)
    operator[altered, positions.repeat(2)] = -1.
    return operator


def readout(gram, cross, observations, offset, penalty, shape):
    penalized = gram.copy()
    penalized.flat[::len(gram) + 1] += penalty
    coefficients = np.linalg.solve(penalized, observations)
    return np.expm1((cross @ coefficients + offset).clip(0., 9.3)).reshape(shape)


def forecast(data, sources, shifts, fit, held):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('Paired physical constraints are fitted on disjoint original training specimens.')
    bank, owners, positions = kernel_panels(sources, shifts, fit, held)
    shape = (len(held), VIEWS, 2)
    target = data.targets[fit].astype(np.float64)
    real = np.log1p(target)
    center = real.mean(0)
    fit_size = len(fit)
    transport = contrast_matrix(fit_size, positions)
    target_secants = np.log1p(target[positions, None, :] * sources['wider_scales'][None, :, None] ** 3) - real[positions, None, :]
    y = np.concatenate((real - center, target_secants.reshape(-1, 2)))
    gram0, cross0 = bank[VARIANTS[0]]
    predictions = {MID: readout(gram0[:fit_size, :fit_size].astype(np.float64), cross0[:, :fit_size], real - center,
                                center, COMMON.PENALTY, shape)}
    for arm, (gram, cross) in bank.items():
        transformed_gram = transport @ gram @ transport.T
        transformed_cross = cross @ transport.T
        for weight in PAIR_WEIGHTS:
            # Synthetic observations constrain changes at a parent only. They never add absolute auxiliary labels.
            field = np.r_[np.ones(fit_size), np.full(len(target_secants) * 2, weight)]
            predictions[arm_name(arm, weight)] = readout(transformed_gram, transformed_cross, y, center,
                                                         COMMON.PENALTY / field, shape)
    return predictions, owners.tolist()


def transfer_candidates(data, oof, strong, slots, energy):
    truth = data.targets[data.train, None].astype(np.float64)
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(COMMON.SEED)]
    own = oof[MID]
    same_rgb = np.arange(len(slots))[:, None], slots
    choices, trials = [], []
    for endpoint in range(2):
        candidates = []
        for arm, values in oof.items():
            if arm == MID:
                continue
            base, alt = own[..., endpoint], values[..., endpoint]
            pairs = [('matched', base, base, alt), ('strong-20', strong[..., endpoint], base, alt)]
            if endpoint == 1:
                pairs += [('strong-3', energy, base[same_rgb], alt[same_rgb])]
            for strength in STRENGTHS:
                evidence = {}
                for label, anchor, older, newer in pairs:
                    shifted = COMMON.transfer(anchor, older, newer, strength) if strength else anchor
                    delta = (np.abs(shifted - truth[..., endpoint]) - np.abs(anchor - truth[..., endpoint])).mean(1)
                    fold_change = [float(delta[indices].mean()) for indices in folds]
                    evidence[label] = {'mae_change': float(delta.mean()), 'fold_changes': fold_change,
                                       'fold_wins': sum(value < 0. for value in fold_change)}
                eligible = strength == 0. or all(row['mae_change'] < 0. and row['fold_wins'] >= 4 for row in evidence.values())
                limiting = max(row['mae_change'] for row in evidence.values())
                candidates.append({'arm': arm, 'strength': strength, 'eligible': eligible, 'evidence': evidence,
                                   'limiting_mae_change': limiting})
        choices.append(min((row for row in candidates if row['eligible']), key=lambda row: row['limiting_mae_change']))
        trials.append(candidates)
    return choices, trials


def source_data(data):
    sources = wide.load_sources(data)
    original_plan = wide.OUTPUT / 'experiment-plan.json'
    base, shifts, proof = wide.prepare_movements(data, sources, wide.OUTPUT, sha256(original_plan))
    if not np.array_equal(sources['wider_scales'], [.82, 1.32]):
        np.testing.assert_allclose(sources['wider_scales'], [.82, 1.32])
    anchor_sha = sha256(reference.ANCHOR)
    frozen = read_json(reference.ANCHOR.parent / 'positive-gate-results.json')
    if frozen['dataset'] != data.fingerprint or frozen['prediction_ledger_sha256'] != anchor_sha or frozen['test_evaluations'] != 0:
        raise ValueError('The previously verified full-data baseline changed.')
    protocol = {'dataset': data.fingerprint, 'seed': COMMON.SEED, 'source_sha256': sha256(__file__),
                'original_wide_experiment_sha256': sha256(original_plan), 'pair_sources': sources['source'],
                'wide_rgb_weights_sha256': proof['sha256'], 'anchor_sha256': anchor_sha, 'training_only_paired_sources': True,
                'paired_parent_ids': sources['eligible'].tolist(), 'scales': sources['wider_scales'].tolist(),
                'pair_observations': 'log1p(measured amount * scale^3) - log1p(measured amount) at the same original object',
                'single_rgb_per_prediction': 1, 'historical_evaluations': 0, 'pair_weights': list(PAIR_WEIGHTS),
                'strengths': list(STRENGTHS), 'gate': 'pooled MAE improves and four of five folds improve on both references'}
    return sources, shifts, protocol


def run(stage, output):
    data = Development.load(COMMON.PREPARED)
    sources, shifts, protocol = source_data(data)
    output.mkdir(parents=True, exist_ok=True)
    plan, fitted, archive = [output / name for name in ('protocol.json', 'training-lock.json', 'training-oof.npz')]
    if not plan.exists():
        atomic_json(plan, protocol)
    if read_json(plan) != protocol:
        raise ValueError('Source, splits or paired experiment protocol changed.')
    if stage == 'train':
        if fitted.exists():
            raise FileExistsError(fitted)
        arms = [MID] + [arm_name(kind, weight) for kind in VARIANTS for weight in PAIR_WEIGHTS]
        oof = {arm: np.full((len(data.train), VIEWS, 2), np.nan) for arm in arms}
        proof = []
        for fold, (fit, held) in enumerate(data.folds(COMMON.SEED), 1):
            predictions, parents = forecast(data, sources, shifts, fit, held)
            ids = np.searchsorted(data.train, held)
            for arm, values in predictions.items():
                oof[arm][ids] = values
            proof.append({'fit': fit.tolist(), 'query': held.tolist(), 'matched_render_training_ids': parents})
            print(f'Paired secant OOF fold {fold}/5 complete, {len(parents)} training mesh parents.', flush=True)
        if not all(np.isfinite(values).all() for values in oof.values()):
            raise ValueError('Missing original training predictions.')
        strong, slots, energy, provenance = reference.strong_reference(data)
        choices, trials = transfer_candidates(data, oof, strong, slots, energy)
        np.savez_compressed(archive, object_ids=data.train, source_frames=data.view_indices[data.train], **oof)
        lock = {'protocol_sha256': sha256(plan), 'oof_sha256': sha256(archive), 'strong_references': provenance,
                'choices': choices, 'trials': trials, 'folds': proof, 'development_evaluations': 0, 'test_evaluations': 0,
                'metrics': {name: metrics(data, values, data.train) for name, values in oof.items()}}
        atomic_json(fitted, lock)
        print('Training-only choices:', [(x['arm'], x['strength']) for x in choices], flush=True)
        return

    lock = read_json(fitted)
    if lock['protocol_sha256'] != sha256(plan) or lock['oof_sha256'] != sha256(archive):
        raise ValueError('The signed training predictions changed.')
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    if not any(x['strength'] for x in lock['choices']):
        atomic_json(result_path, {'development_evaluations': 0, 'test_evaluations': 0, 'training_lock_sha256': sha256(fitted),
                                  'anchor_sha256': protocol['anchor_sha256'], 'status': 'training thresholds not met'})
        print('No eligible nonzero transfer. Development stayed sealed for this experiment.', flush=True)
        return
    estimates, _ = forecast(data, sources, shifts, data.train, data.val)
    before = open_ledger(reference.ANCHOR, data)
    after = before.copy()
    for j, selected in enumerate(lock['choices']):
        if selected['strength']:
            after[..., j] = COMMON.transfer(before[..., j], estimates[MID][..., j], estimates[selected['arm']][..., j], selected['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, after, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), after)
    result = {'baseline': metrics(data, before, data.val), 'candidate': metrics(data, after, data.val),
              'paired': paired(data, before, after), 'test_evaluations': 0, 'development_evaluations': 1,
              'training_lock_sha256': sha256(fitted), 'prediction_ledger_sha256': sha256(ledger)}
    atomic_json(result_path, result)
    print(result['candidate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
