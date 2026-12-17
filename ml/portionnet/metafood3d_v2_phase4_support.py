"""Independent portion-support transfer using grouped original training folds."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_shape_surface as previous
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_seed7_ecustfd import FOODS, SPECIMENS, measured_foods
from .metafood3d_v2_seed7_moge3_dense_compare import DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .nutritionverse_3d_pilot import METADATA, OUTPUT as NUTRITION_PREPARED, class_match


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-support-v1'
MFP = common.ROOT / 'data-readiness-20261117/label-ledger.csv'
ARMS = ('original', 'ecust-raw', 'ecust-aligned', 'nutritionverse-raw', 'nutritionverse-aligned',
        'both-aligned', 'both-aligned-tail')
STRENGTHS = (0., .125, .25, .5, .75, 1.)


def mfp_overlap(data):
    index = read_json(data.root / 'dataset.json')
    groups = {row['object_id']: row['split'] for row in index['objects']}
    normalized = {name.casefold(): split for name, split in groups.items()}
    counts, excluded = Counter(), []
    with MFP.open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            key = row['object_id']
            match = groups.get(key, normalized.get(key.casefold()))
            counts[match or 'unmatched'] += 1
            if match is None:
                excluded.append(key)
    return {'train_ledger_objects_by_normalized_identity': dict(counts), 'unmatched_excluded': excluded,
            'mfp_model_labels_used': 0, 'historical_test_labels_used': 0, 'author_test_h5_opened': False}


def external_support(data):
    measured_foods(data)  # Check author workbook, manifest digest and measured value units.
    ext = {'ecust': defaultdict(list), 'nutritionverse': defaultdict(list)}
    provenance = read_json(NUTRITION_PREPARED / 'manifest.json')
    if provenance['metadata_sha256'] != sha256(METADATA) or provenance['dataset'] != data.fingerprint:
        raise ValueError('NutritionVerse-3D original author metadata changed.')
    ledger = []
    with SPECIMENS.open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            name = FOODS.get(row['food_class'])
            if name in data.labels:
                category = data.labels.index(name)
                volume, mass = float(row['volume_ml']), float(row['mass_g'])
                ext['ecust'][category].append((volume, mass))
                ledger.append(('ecust', row['specimen_id'], name, volume, mass))
    with METADATA.open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            name = class_match(row['food_item_type'])
            if name in data.labels:
                category = data.labels.index(name)
                mass = float(row['food_weight_g'])
                ext['nutritionverse'][category].append((np.nan, mass))
                ledger.append(('nutritionverse', row['id'], name, None, mass))
    if len({(source, specimen) for source, specimen, *_ in ledger}) != len(ledger):
        raise ValueError('Duplicate external specimen IDs.')
    return ext, ledger


def similarity_inputs(data, bank, mass, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Only disjoint original training objects may be fitted.')
    rgb, outline, geometry = bank
    gram, cross = common.visual_kernel(rgb, fit, query)
    group = data.classes[fit]
    prior = np.unique(group)
    one_hot = group[:, None] == prior
    scores, _ = common.readout(gram, cross, one_hot.astype(np.float64))
    scores = 10. * (scores - scores.max(1, keepdims=True))
    weights = np.exp(scores)
    weights /= weights.sum(1, keepdims=True)
    for bank, weight in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        geo, extract = common.physical_kernel(bank, fit, query)
        gram += weight * geo
        cross += weight * extract
    known = np.column_stack((data.targets[fit].astype(np.float64), mass[fit]))
    known = np.log(known.clip(.05))
    raw, _ = common.readout(gram, cross, known)
    return raw, weights, known, group, prior


def support_atoms(ext, source, category, known, align, tails_only):
    values = np.asarray(ext[source].get(category, ()), dtype=np.float64)
    if values.size == 0:
        return np.empty((0, 3))
    log_mass = np.log(values[:, 1])
    if source == 'ecust':
        log_volume = np.log(values[:, 0])
    else:
        log_volume = log_mass + np.median(known[:, 0] - known[:, 2])
    if align:
        m = np.median(known[:, 2])
        # Use one mass shift for the source to preserve measured volume-to-mass ratios.
        shift = np.clip(m - np.median(log_mass), -.8, .8)
        log_volume = log_volume + shift
        log_mass = log_mass + shift
    energy = log_mass + np.median(known[:, 1] - known[:, 2])
    added = np.column_stack((log_volume, energy, log_mass))
    if tails_only:
        added = added[log_mass > np.quantile(known[:, 2], .75)]
    return added


def posterior(control, class_weights, known, labels, classes, external, arm):
    n = len(control)
    log_amounts, log_weights = [], []
    for column, category in enumerate(classes):
        train = known[labels == category]
        sources = ('ecust', 'nutritionverse') if arm.startswith('both') else (arm.split('-')[0],)
        added = [support_atoms(external, source, int(category), train, 'aligned' in arm, 'tail' in arm)
                 for source in sources] if arm != 'original' and len(train) >= 2 else []
        added = [x for x in added if len(x)]
        add_fraction = .30 if added else 0.
        group = [(train, 1. - add_fraction)] + [(x, add_fraction / len(added)) for x in added]
        for atoms, weight in group:
            # Geometry and appearance readouts provide an RGB-derived likelihood in amount space.
            error = (control[:, None, (0, 2)] - atoms[None, :, (0, 2)]) / np.array([.46, .50])
            likelihood = -.5 * np.square(error).mean(2)
            log_weights.append(np.log(class_weights[:, column:column + 1].clip(1.e-15))
                               + np.log(weight / len(atoms)) + likelihood)
            log_amounts.append(atoms[:, :2])
    values = np.exp(np.concatenate(log_amounts).clip(-4., 9.3))
    scores = np.column_stack(log_weights)
    votes = np.exp(scores - scores.max(1, keepdims=True))
    median = []
    for endpoint in range(2):
        order = np.argsort(values[:, endpoint])
        cdf = votes[:, order].cumsum(1)
        index = (cdf < .5 * cdf[:, -1, None]).sum(1).clip(0, len(order) - 1)
        median.append(values[order[index], endpoint])
    return np.column_stack(median).reshape(n // VIEWS, VIEWS, 2)


def forecast(data, bank, mass, external, fit, query):
    support = similarity_inputs(data, bank, mass, fit, query)
    return {arm: posterior(*support, external, arm) for arm in ARMS}


def select(data, oof, strong, slots, energy):
    y = data.targets[data.train, None, :]
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    control = oof['original']
    best, trials = [], []
    indices = np.arange(len(data.train))[:, None], slots
    for endpoint in (0, 1):
        tested = []
        for arm in ARMS[1:]:
            shift = np.clip(np.log1p(oof[arm][..., endpoint]) - np.log1p(control[..., endpoint]), -.5, .5)
            for strength in STRENGTHS:
                refs = {'matched': (control[..., endpoint], shift), 'current': (strong[..., endpoint], shift)}
                if endpoint == 1:
                    refs['final_energy'] = energy, shift[indices]
                evidence = {}
                for name, (base, delta) in refs.items():
                    advanced = np.expm1(np.log1p(base) + strength * delta).clip(0.) if strength else base
                    error = (np.abs(advanced - y[..., endpoint]) - np.abs(base - y[..., endpoint])).mean(1)
                    folds = [float(error[group].mean()) for group in groups]
                    evidence[name] = {'mae_change': float(error.mean()), 'folds': folds, 'wins': sum(x < 0 for x in folds)}
                eligible = strength == 0. or all(x['mae_change'] < 0 and x['wins'] >= 4 for x in evidence.values())
                tested.append({'arm': arm, 'strength': strength, 'eligible': eligible, 'evidence': evidence,
                               'worst': max(x['mae_change'] for x in evidence.values())})
        best.append(min((x for x in tested if x['eligible']), key=lambda x: x['worst']))
        trials.append(tested)
    return best, trials


def run(args):
    data = Development.load(common.PREPARED)
    rgb, outline, rgb_hash = common.rgb_inputs(data)
    depth, geometry = common.checked_moge(DENSE, data, WEIGHT_SHA256)
    bank = rgb, outline, depth
    mass = training_mass(data)
    external, specimen_ids = external_support(data)
    strong, slots, energy = previous.updated_reference(data)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1,
            'test_evaluations': 0, 'source_sha256': sha256(__file__), 'rgb_sha256': rgb_hash,
            'moge_sha256': geometry['features_sha256'], 'anchor_sha256': sha256(previous.PARENT),
            'mfp_ledger_sha256': sha256(MFP), 'ecust_labels_sha256': sha256(SPECIMENS),
            'nutritionverse_labels_sha256': sha256(METADATA), 'mfp_id_only_overlap': mfp_overlap(data),
            'support_counts': dict(Counter(x[0] for x in specimen_ids)), 'external_specimens': [list(x) for x in specimen_ids]}
    directory = args.output
    lock, recipe = directory / 'training-lock.json', directory / 'plan.json'
    archive, results = directory / 'training-oof.npz', directory / 'results.json'
    if args.stage == 'train':
        directory.mkdir(parents=True, exist_ok=True)
        if lock.exists() or archive.exists():
            raise FileExistsError(lock)
        atomic_json(recipe, plan)
        oof = {arm: np.full((len(data.train), VIEWS, 2), np.nan) for arm in ARMS}
        partitions = []
        for fit, held in data.folds(common.SEED):
            estimates = forecast(data, bank, mass, external, fit, held)
            indices = np.searchsorted(data.train, held)
            for arm in ARMS:
                oof[arm][indices] = estimates[arm]
            partitions.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'Independent portions fold {len(partitions)}/5 complete.', flush=True)
        if not all(np.isfinite(x).all() for x in oof.values()):
            raise ValueError('Incomplete OOF predictions.')
        chosen, trials = select(data, oof, strong, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **oof)
        evidence = {arm: metrics(data, values, data.train) for arm, values in oof.items()}
        atomic_json(lock, {'plan_sha256': sha256(recipe), 'oof_sha256': sha256(archive),
                           'metrics': evidence, 'folds': partitions, 'chosen': chosen, 'trials': trials,
                           'development_evaluations': 0, 'test_evaluations': 0})
        print('Training choices:', [(x['arm'], x['strength']) for x in chosen], flush=True)
        return
    signed = read_json(lock)
    if read_json(recipe) != plan or signed['plan_sha256'] != sha256(recipe) or signed['oof_sha256'] != sha256(archive):
        raise ValueError('Training plan or archive changed.')
    if not any(x['strength'] for x in signed['chosen']):
        print('No independent support passed the training gate. Skipped development labels.', flush=True)
        return
    if results.exists():
        raise FileExistsError(results)
    panels = forecast(data, bank, mass, external, data.train, data.val)
    anchor = open_ledger(previous.PARENT, data)
    prediction = anchor.copy()
    for endpoint, choice in enumerate(signed['chosen']):
        if choice['strength']:
            shift = np.clip(np.log1p(panels[choice['arm']][..., endpoint]) -
                            np.log1p(panels['original'][..., endpoint]), -.5, .5)
            change = shift != 0.
            prediction[..., endpoint][change] = np.expm1(np.log1p(anchor[..., endpoint][change]) +
                                                          choice['strength'] * shift[change]).clip(0.)
    path = directory / 'locked-predictions.csv'
    save_predictions(path, data, prediction, data.val)
    np.testing.assert_array_equal(open_ledger(path, data), prediction)
    result = {'anchor': metrics(data, anchor, data.val), 'metrics': metrics(data, prediction, data.val),
              'paired': paired(data, anchor, prediction), 'ledger_sha256': sha256(path),
              'lock_sha256': sha256(lock), 'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(results, result)
    print(f"Locked development composite {result['metrics']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
