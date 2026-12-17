"""Separate visible filling cues from the container outline in one original RGB."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.special import expit, softmax

from . import metafood3d_v2_phase4_geo_mass_reference as current
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase5-container-v1'
STRENGTHS = (0., .125, .25, .5, .75, 1.)
GATES = ('all', 'soft-container', 'likely-container')
CONTAINER = ('(bowl)', 'applesauce', 'cottage cheese', 'fried_rice', 'guacamole', 'ice_cream',
             'mac', 'mashed_potato', 'pasta_mixed_dishes', 'rice', 'soup', 'tuna_salad', 'yogurt')


def filling(rgb):
    mask = (rgb.max(-1) > 2).astype(np.uint8)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    if mask.sum() < 24:
        return np.zeros(15, np.float32)
    inside = distance > 0.
    inner_dist = distance[inside]
    margin, center = np.quantile(inner_dist, (.30, .60))
    edge = inside & (distance <= margin)
    core = inside & (distance >= center)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.
    radial = lab[edge]
    origin = np.median(radial, axis=0)
    noise = np.median(np.abs(radial - origin), axis=0).clip(.025, .30)
    color_shift = np.linalg.norm(((lab - origin) / noise)[..., 1:3], axis=-1)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.
    local = np.abs(image - cv2.GaussianBlur(image, (0, 0), 1.8))
    condition = expit((color_shift - 2.0) * 1.5) * expit((local - np.quantile(local[edge], .6)) * 28.)
    values = condition[inside]
    # Equal-mass shell partitions keep the score comparable when the outline changes with view.
    rings = np.quantile(inner_dist, (.25, .50, .75))
    shell = np.digitize(inner_dist, rings)
    relative = np.bincount(shell, weights=values, minlength=4) / np.maximum(np.bincount(shell, minlength=4), 1)
    color_stats = np.quantile(color_shift[core], (.25, .50, .85))
    text_stats = np.quantile(local[core], (.25, .50, .85))
    return np.asarray((np.log1p(mask.sum()), np.log1p(values.sum()), values.mean(),
                       (lab[core].mean(0) - radial.mean(0))[0], (color_shift[core].mean() - color_shift[edge].mean()),
                       *relative, *color_stats, *text_stats), np.float32)


def extract(data, query, workers):
    raw = data.rgb_cache()
    rowids = data.view_indices[query]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        banks = np.stack(list(pool.map(lambda j: filling(raw[j]), rowids.ravel(), buffersize=128)))
    if not np.isfinite(banks).all():
        raise ValueError('Nonfinite single-image filling measurements.')
    return banks.reshape(*rowids.shape, -1)


def container_probability(data, visual, fit, held):
    score = 0.
    for x, weight in zip(visual, (.5, .25, .25), strict=True):
        prototypes = x[fit].mean(1)
        center = prototypes.mean(0)
        score = score + weight * (common.unit(x[held].reshape(len(held) * VIEWS, -1) - center) @
                                  common.unit(prototypes - center).T)
    exact = np.array([any(t in data.objects[i]['class_name'].lower() for t in CONTAINER) for i in fit])
    return (softmax(18. * score, axis=1) @ exact.astype(float)).reshape(len(held), VIEWS)


def model(data, bank, filling_rows, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Only original training specimens may fit a filling estimator.')
    visual, outline, geom = bank
    a, b = common.visual_kernel(visual, fit, held)
    for row, weight in ((outline, .4), (geom, common.GEO_WEIGHT)):
        g, v = common.physical_kernel(row, fit, held)
        a, b = a + weight * g, b + weight * v
    known, test = common.physical_kernel(filling_rows[..., 2:], fit, held)
    truth = np.log1p(data.targets[fit].astype(np.float64))
    prior = common.readout(a, b, truth)[0]
    proposal = common.readout(a + .4 * known, b + .4 * test, truth)[0]
    return (np.expm1(prior.clip(0., 9.3)).reshape(len(held), VIEWS, 2),
            np.expm1(proposal.clip(0., 9.3)).reshape(len(held), VIEWS, 2), container_probability(data, visual, fit, held))


def mask(name, probability):
    if name == 'all':
        return np.ones_like(probability)
    if name == 'soft-container':
        return probability
    return (probability >= .5).astype(float)


def choose(data, all_oof, strong, slots, exact_energy):
    base, value, probability = all_oof
    truth = data.targets[data.train, None]
    select = np.arange(len(slots))[:, None], slots
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    choices, tables = [], []
    for j in (0, 1):
        residual = (np.log1p(value[..., j]) - np.log1p(base[..., j])).clip(-.45, .45)
        options = []
        for mode in GATES:
            transformed = residual * mask(mode, probability)
            refs = {'matched': (base[..., j], transformed), 'strong': (strong[..., j], transformed)}
            if j == 1:
                refs['exact-energy'] = exact_energy, transformed[select]
            for w in STRENGTHS:
                proof = {}
                for key, (raw, shift) in refs.items():
                    u = np.expm1(np.log1p(raw) + w * shift).clip(0.) if w else raw
                    delta = (np.abs(u - truth[..., j]) - np.abs(raw - truth[..., j])).mean(1)
                    f = [float(delta[k].mean()) for k in folds]
                    proof[key] = {'change': float(delta.mean()), 'folds': f, 'wins': sum(x < 0 for x in f)}
                eligible = not w or all(x['wins'] >= 4 and x['change'] < 0 for x in proof.values())
                options.append({'mode': mode, 'strength': w, 'evidence': proof, 'eligible': eligible,
                                'worst': max(item['change'] for item in proof.values())})
        choices.append(min((row for row in options if row['eligible']), key=lambda row: row['worst']))
        tables.append(options)
    return choices, tables


def run(args):
    cv2.setNumThreads(1)
    data = Development.load(common.PREPARED)
    visual, outline, signature = common.rgb_inputs(data)
    geometry, geo = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    strong, slots, energy = current.updated_reference(data)
    bank = visual, outline, geometry
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(__file__), 'dino_sha256': signature, 'moge_sha256': geo['features_sha256'],
            'original_rgb_sha256': read_json(data.root / 'dataset.json')['cache_sha256']['rgb.npy'],
            'anchor_sha256': sha256(current.ANCHOR), 'container_name_terms': list(CONTAINER), 'gate': list(GATES),
            'opencv': cv2.__version__}
    protocol, lock, archive, features = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz', 'training-filling.npz'))
    if args.stage == 'train':
        if lock.exists() or (features.exists() and read_json(protocol) != plan):
            raise ValueError('Container experiment output has an existing protocol.')
        atomic_json(protocol, plan)
        if not features.exists():
            raw_train = extract(data, data.train, args.workers)
            np.savez_compressed(features, frames=data.view_indices[data.train], descriptors=raw_train)
            print(f'Extracted all {len(data.train) * VIEWS} training filling descriptors.', flush=True)
    else:
        signed = read_json(lock)
        if read_json(protocol) != plan or signed['plan_sha256'] != sha256(protocol) or signed['training_features_sha256'] != sha256(features) or signed['oof_sha256'] != sha256(archive):
            raise ValueError('Training filling descriptors or lock changed.')
        if not any(item['strength'] for item in signed['selected']):
            print('Training locked zero filling correction.', flush=True)
            return
    with np.load(features, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['frames'], data.view_indices[data.train])
        training = saved['descriptors']
    rows = np.zeros((len(data.objects), VIEWS, training.shape[-1]), np.float32)
    rows[data.train] = training
    if args.stage == 'train':
        shape = (len(data.train), VIEWS)
        held = [np.full((*shape, 2), np.nan), np.full((*shape, 2), np.nan), np.full(shape, np.nan)]
        evidence = []
        for fitting, query in data.folds(common.SEED):
            outputs = model(data, bank, rows, fitting, query)
            indices = np.searchsorted(data.train, query)
            for values, part in zip(held, outputs, strict=True):
                values[indices] = part
            evidence.append({'fit': fitting.tolist(), 'held': query.tolist()})
            print(f'Filling features fold {len(evidence)}/5.', flush=True)
        if not all(np.isfinite(v).all() for v in held):
            raise ValueError('Incomplete original training view predictions.')
        selected, trials = choose(data, held, strong, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train],
                            control=held[0], filling=held[1], container_probability=held[2])
        statistics = {'plan_sha256': sha256(protocol), 'training_features_sha256': sha256(features),
                      'oof_sha256': sha256(archive), 'selected': selected, 'trials': trials, 'folds': evidence,
                      'training_mae_ml_kcal': [np.abs(x - data.targets[data.train, None]).mean((0, 1)).tolist() for x in held[:2]],
                      'predicted_container_fraction': float((held[2] >= .5).mean()), 'development_evaluations': 0, 'test_evaluations': 0}
        atomic_json(lock, statistics)
        print(statistics['training_mae_ml_kcal'], [(x['mode'], x['strength']) for x in selected], flush=True)
        return
    path = output / 'results.json'
    if path.exists():
        raise FileExistsError(path)
    rows[data.val] = extract(data, data.val, args.workers)
    baseline, proposals, probability = model(data, bank, rows, data.train, data.val)
    original = open_ledger(current.ANCHOR, data)
    forecast = original.copy()
    for j, rule in enumerate(signed['selected']):
        if rule['strength']:
            correction = (np.log1p(proposals[..., j]) - np.log1p(baseline[..., j])).clip(-.45, .45)
            adjusted = np.log1p(original[..., j]) + rule['strength'] * correction * mask(rule['mode'], probability)
            forecast[..., j] = np.expm1(adjusted).clip(0.)
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, forecast, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), forecast)
    result = {'baseline': metrics(data, original, data.val), 'candidate': metrics(data, forecast, data.val),
              'paired': paired(data, original, forecast), 'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock),
              'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(path, result)
    print(f"Locked filling composite {result['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(parser.parse_args())
