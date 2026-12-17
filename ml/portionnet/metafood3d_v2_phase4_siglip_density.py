"""Compare SigLIP2 calorie-density corrections with amount changes held fixed."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_siglip as siglip
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_seed7_area_mass import relative_geometry
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = siglip.OUTPUT / 'density'
STRENGTHS = (.125, .25, .5, .75, 1.)
ENCODERS = {'dino': 0., 'siglip-quarter': .25, 'equal': .5, 'siglip': 1.}
MODES = ('kcal-per-ml', 'kcal-per-gram', 'mean-density', 'physical-energy')
common = siglip.common


def calculate(data, old, new, outline, geometry, target, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Readout fitting and held specimen IDs must be disjoint.')
    a_gram, a_cross = common.visual_kernel(old, fit, held)
    b_gram, b_cross = common.visual_kernel(new, fit, held)
    absolute = common.physical_kernel(geometry, fit, held)
    shape = common.physical_kernel(relative_geometry(geometry), fit, held)
    profile = common.physical_kernel(outline[..., 3:], fit, held)
    results = {}
    for name, share in ENCODERS.items():
        gram = (1. - share) * a_gram + share * b_gram
        cross = (1. - share) * a_cross + share * b_cross
        amount, _ = common.readout(gram + .4 * absolute[0], cross + .4 * absolute[1], target[fit, :1])
        # Scale-free features can affect kcal/g and kcal/mL without a direct image-extent term.
        density, _ = common.readout(gram + .25 * shape[0] + .2 * profile[0], cross + .25 * shape[1] + .2 * profile[1], target[fit, 1:])
        results[name] = np.column_stack((amount, density)).reshape(len(held), VIEWS, 3)
    return results


def shifts(values, variant):
    delta = values[variant] - values['dino']
    return dict(zip(MODES, (delta[..., 1], delta[..., 2], delta[..., 1:].mean(-1), delta[..., 0] + delta[..., 2]), strict=True))


def rescore(base, change, strength):
    return np.expm1((np.log1p(base) + strength * change.clip(-.50, .50)).clip(0.)) if strength else base.copy()


def choose(data, values, strong, slots, energy):
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    rows = np.arange(len(data.train))[:, None], slots
    truth = data.targets[data.train, None, 1]
    predictions = values['dino']
    matched = np.exp((predictions[..., 0] + predictions[..., 2]).clip(-6., 9.3))
    control = {'encoder': 'dino', 'mode': 'identity', 'strength': 0., 'eligible': True, 'worst_change': 0.}
    options = [control]
    for variant in tuple(ENCODERS)[1:]:
        for mode, delta in shifts(values, variant).items():
            for strength in STRENGTHS:
                evidence = {}
                for branch, center, movement in (('matched', matched, delta), ('strong', strong[..., 1], delta),
                                                  ('exact_rgb', energy, delta[rows])):
                    adjusted = rescore(center, movement, strength)
                    error = (np.abs(adjusted - truth) - np.abs(center - truth)).mean(1)
                    folds = [float(error[group].mean()) for group in groups]
                    evidence[branch] = {'change': float(error.mean()), 'folds': folds, 'wins': sum(i < 0 for i in folds)}
                options.append({'encoder': variant, 'mode': mode, 'strength': strength, 'evidence': evidence,
                                'eligible': all(p['change'] < 0 and p['wins'] >= 4 for p in evidence.values()),
                                'worst_change': max(p['change'] for p in evidence.values())})
    return min((r for r in options if r['eligible']), key=lambda r: r['worst_change']), options


def run(args):
    data = Development.load(common.PREPARED)
    dino, outline, dino_hash = common.rgb_inputs(data)
    geom, geometry_stamp = common.checked_moge(siglip.dense.DENSE, data, siglip.dense.WEIGHT_SHA256)
    features = siglip.extract(data, data.train, args.weights, siglip.OUTPUT, args.batch)
    bank = [np.zeros((len(data.objects), VIEWS, siglip.WIDTH), dtype=np.float32) for _ in features]
    for dst, src in zip(bank, features, strict=True):
        dst[data.train] = src
    mass = training_mass(data)[data.train].astype(np.float64)
    y = np.maximum(data.targets[data.train].astype(np.float64), .001)
    targets = np.zeros((len(data.objects), 3), np.float64)
    targets[data.train] = np.log(np.column_stack((mass, y[:, 1] / y[:, 0], y[:, 1] / mass)))
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'code_sha256': sha256(__file__),
            'siglip_train_archive_sha256': sha256(siglip.OUTPUT / 'train-features.npz'), 'dino_sha256': dino_hash,
            'geometry_sha256': geometry_stamp['features_sha256'], 'anchor_sha256': sha256(siglip.surface.PARENT),
            'inference_images_per_row': 1, 'test_evaluations': 0}
    args.output.mkdir(parents=True, exist_ok=True)
    lock, archive = args.output / 'training-lock.json', args.output / 'training-oof.npz'
    if args.stage == 'train':
        if lock.exists() or archive.exists():
            raise FileExistsError('Training fold selection is complete.')
        looks = {encoder: np.full((len(data.train), VIEWS, 3), np.nan) for encoder in ENCODERS}
        groups = []
        for fit, held in data.folds(common.SEED):
            learned = calculate(data, dino, bank, outline, geom, targets, fit, held)
            for key, value in learned.items():
                looks[key][np.searchsorted(data.train, held)] = value
            groups.append({'fit': fit.tolist(), 'held': held.tolist()})
        if not all(np.isfinite(v).all() for v in looks.values()):
            raise ValueError('Missing training OOF predictions.')
        strong, slots, energy = siglip.surface.updated_reference(data)
        selected, records = choose(data, looks, strong, slots, energy)
        np.savez_compressed(archive, train_ids=data.train, frame_ids=data.view_indices[data.train], **looks)
        diagnostics = {key: {'kcal_per_ml_mae': float(np.abs(np.exp(v[..., 1].clip(-9., 6.)) - y[:, 1, None] / y[:, 0, None]).mean()),
                             'kcal_per_gram_mae': float(np.abs(np.exp(v[..., 2].clip(-9., 6.)) - y[:, 1, None] / mass[:, None]).mean())}
                       for key, v in looks.items()}
        atomic_json(lock, {'plan': plan, 'grouped_folds': groups, 'archive_sha256': sha256(archive),
                           'selected': selected, 'scanned': records, 'diagnostics': diagnostics, 'development_evaluations': 0})
        print('SigLIP2 density:', selected, diagnostics, flush=True)
        return

    decision = read_json(lock)
    if decision['plan'] != plan or decision['archive_sha256'] != sha256(archive):
        raise ValueError('Training lock differs from the current data or code.')
    selected = decision['selected']
    if not selected['strength']:
        print('No positive training transfer qualifies; development scoring skipped.', flush=True)
        return
    path = args.output / 'results.json'
    if path.exists():
        raise FileExistsError(path)
    for dst, src in zip(bank, siglip.extract(data, data.val, args.weights, siglip.OUTPUT, args.batch), strict=True):
        dst[data.val] = src
    values = calculate(data, dino, bank, outline, geom, targets, data.train, data.val)
    correction = shifts(values, selected['encoder'])[selected['mode']]
    baseline = open_ledger(siglip.surface.PARENT, data)
    candidate = baseline.copy()
    candidate[..., 1] = rescore(baseline[..., 1], correction, selected['strength'])
    ledger = args.output / 'locked-predictions.csv'
    save_predictions(ledger, data, candidate, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), candidate)
    atomic_json(path, {'baseline': metrics(data, baseline, data.val), 'candidate': metrics(data, candidate, data.val),
                       'paired': paired(data, baseline, candidate), 'ledger_sha256': sha256(ledger),
                       'training_lock_sha256': sha256(lock), 'development_evaluations': 1, 'test_evaluations': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--weights', type=Path, default=siglip.WEIGHTS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--batch', type=int, default=96)
    run(parser.parse_args())
