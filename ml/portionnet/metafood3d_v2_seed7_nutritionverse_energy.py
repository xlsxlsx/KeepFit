"""Test matched independent NutritionVerse-Real labels with seed-7 single RGB."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from . import metafood3d_v2_seed7_depthpro_mass_energy as latest
from . import metafood3d_v2_seed7_foodkit_volume as frozen_rgb
from . import metafood3d_v2_seed7_moge_capacity as common
from . import prepare_nutritionverse_real_probe as prepared
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


FIXTURE = Path('data/prepared/nutritionverse-real-probe-v2')
OUTPUT = common.ROOT / 'metafood3d-v2-seed7-nutritionverse-real-energy-v1'
ANCHOR = latest.OUTPUT / 'positive-gate-mass-energy.csv'
REFERENCE, MEASURED, PERMUTED = 'same-rgb-class-median', 'author-energy', 'permuted-author-energy'
ARMS = ('original-only', REFERENCE, MEASURED, PERMUTED)
WEIGHT = .4
CLASS_BUDGET = 2.
MIN_FOLD_WINS = 4
BATCH = 8


@dataclass(frozen=True)
class Sample:
    signature: str
    author_food: str
    class_index: int
    grams: float
    kcal: float
    pixels: np.ndarray
    image_sha256: str


def fixture(data, path):
    manifest, metadata, image_path = (path / name for name in ('manifest.json', 'preflight.json', 'images.npz'))
    document, prior = read_json(manifest), read_json(metadata)
    if (document['preflight_sha256'] != sha256(metadata) or document['images_sha256'] != sha256(image_path)
            or document['source_sha256'] != sha256(prepared.__file__) or prior['source_sha256'] != document['source_sha256']
            or any(x['dataset'] != data.fingerprint or x['seed'] != 7 or x['test_evaluations'] != 0 for x in (document, prior))
            or prior['dataset_version'] != 2 or prior['license'] != 'CC BY-NC-SA 4.0'
            or any(sha256(prepared.RAW / name) != digest for name, digest in prior['inputs_sha256'].items())):
        raise ValueError('The verified NutritionVerse-Real sample manifest or source data changed.')
    source_rows = {row['file']: row for row in prior['samples']}
    with np.load(image_path, allow_pickle=False) as cache:
        rgb, ids, classes, masses, calories = (cache[k] for k in ('rgb', 'ids', 'classes', 'weight_g', 'energy_kcal'))
    tested = document['samples']
    if (rgb.dtype != np.uint8 or rgb.shape != (len(tested), 224, 224, 3)
            or not np.array_equal(ids, [r['file'] for r in tested]) or len(set(ids.tolist())) != len(ids)
            or not np.array_equal(classes, [r['class_name'] for r in tested])
            or not np.array_equal(masses, [r['weight_g'] for r in tested])
            or not np.array_equal(calories, [r['energy_kcal'] for r in tested])):
        raise ValueError('The auxiliary array rows differ from their prescribed signed labels and image identities.')
    rows, identities = [], set()
    for row, pixels in zip(tested, rgb, strict=True):
        key, author_food, target = (row[name] for name in ('file', 'source_category', 'class_name'))
        grams, kcal = (row[name] for name in ('weight_g', 'energy_kcal'))
        signature = (author_food, round(grams, 5), round(kcal, 5))
        plan = source_rows[key]
        photo = prepared.RAW / 'images' / key
        if not photo.resolve().is_relative_to((prepared.RAW / 'images').resolve()) or sha256(photo) != row['photo_sha256']:
            raise ValueError(f'The raw masked image source changed for {key}.')
        if (any(row[name] != val for name, val in plan.items()) or signature in identities or target not in data.labels
                or prepared.NAMES.get(author_food) != target or not np.isfinite(grams + kcal) or grams <= 0. or kcal <= 0.):
            raise ValueError(f'Duplicate, unmapped, or invalid independent label signature for {key}.')
        rows.append(Sample(key, author_food, data.labels.index(target), grams, kcal, pixels, row['photo_sha256']))
        identities.add(signature)
    if set(source_rows) != set(ids) | set(document['excluded_during_visual_review']):
        raise ValueError('Visual review exclusions do not explain the changed source count.')
    return sorted(rows, key=lambda row: row.signature), {'manifest_sha256': sha256(manifest), 'preflight_sha256': sha256(metadata),
                'images_sha256': sha256(image_path), 'source_directory': str(path),
                'license': prior['license'], 'authors': prior['authors'], 'dataset_url': prior['dataset_url'],
                'publication': prior['publication'], 'source_member_sha256': prior['inputs_sha256']}


def signed_proxy(data):
    group = latest.OUTPUT
    lock, result, verify = (read_json(group / name) for name in ('positive-gate-lock.json', 'positive-gate-results.json',
                                                                'positive-gate-verification.json'))
    train_path = group / 'training-oof.npz'
    held = read_json(group / 'training-lock.json')
    source = lock['chosen']
    if (result['dataset'] != data.fingerprint or result['seed'] != 7 or result['test_evaluations'] != 0
            or result['images_per_prediction'] != 1 or result['training_rule_sha256'] != sha256(group / 'positive-gate-lock.json')
            or lock['training_lock_sha256'] != sha256(group / 'training-lock.json') or result['chosen'] != source
            or verify['training_rule_sha256'] != result['training_rule_sha256']
            or verify['candidate_ledger_sha256'] != sha256(ANCHOR) or verify['max_dev_energy_replay_abs'] != 0.
            or result['prediction_ledger_sha256'] != sha256(ANCHOR) or held['held_predictions_sha256'] != sha256(train_path)):
        raise ValueError('The 26.827428% energy-corrected reference or its OOF files no longer match their verification.')
    slots = latest.comparison.train_view_slots(data)
    with np.load(train_path, allow_pickle=False) as cache:
        if not np.array_equal(cache['ids'], data.train) or not np.array_equal(cache['view_slots'], slots):
            raise ValueError('The preceding strong proxy uses different view identities.')
        energy = common.transfer(cache['strong_energy'], cache[f'energy_{latest.REFERENCE}'],
                                 cache[f'energy_{source["arm"]}'], source['strength'])
    return energy, slots, {'anchor_sha256': sha256(ANCHOR), 'parent_oof_sha256': sha256(train_path),
                           'parent_rule_sha256': result['training_rule_sha256'], 'recipe': source}


def masked_inputs(pixels):
    if not (np.any(pixels.max(-1) > 2) and np.any(pixels.max(-1) == 0)):
        raise ValueError('Expected black-masked food pixels in the author RGB.')
    img = Image.fromarray(pixels)
    sz = frozen_rgb.encoding.original.SIZE
    return frozen_rgb.native_crop(img), np.asarray(ImageOps.pad(img, (sz, sz), Image.Resampling.BILINEAR, color=(0, 0, 0)))


@torch.inference_mode()
def encode(data, samples, out):
    src = frozen_rgb.encoding
    torch.set_num_threads(4)
    device, precision = torch.device('cpu'), torch.float32
    reference_source = src.original.DEPENDENCIES / 'src' / f'MoGe-{src.original.MOGE_REVISION}'
    cache, provenance = src.encoder_protocol(data, src.WEIGHTS, reference_source, torch.bfloat16)
    model = src.original.load_model(src.WEIGHTS, reference_source, device, precision)
    mean = torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1)
    scale = torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1)
    first = data.train[:2]
    source_slots = data.view_indices[first, :4].ravel()
    local = (first[:, None] * VIEWS + np.arange(4)).ravel()
    native = frozen_rgb.ASSETS / 'native-crops.npy'
    if sha256(native) != provenance['original_embeddings_protocol']['crop_sha256']:
        raise ValueError('The original CPU/GPU replay crops differ from the verified RGB cache.')
    original_crop = np.load(native, mmap_mode='r', allow_pickle=False)[local]
    original_full = data.rgb_cache()[source_slots]
    external = tuple(np.stack(x) for x in zip(*(masked_inputs(row.pixels) for row in samples), strict=True))
    extracted, replay = {}, {}
    with np.load(cache, allow_pickle=False) as expected:
        for key, images, orig in zip(('crop', 'full'), external, (original_crop, original_full), strict=True):
            check = src.features(model, orig, key, device, mean, scale, precision)
            for name, observed in check.items():
                reference = expected[name][local]
                cosine = np.sum(common.unit(observed) * common.unit(reference), axis=1)
                if np.min(cosine) < frozen_rgb.MIN_CPU_REPLAY_COSINE:
                    raise ValueError(f'CPU/GPU replay differs for {name}.')
                replay[name] = {'min_cosine': float(cosine.min()), 'max_abs': float(np.abs(observed - reference).max())}
            vectors = {}
            for i in range(0, len(images), BATCH):
                values = src.features(model, images[i:i + BATCH], key, device, mean, scale, precision)
                for name, matrix in values.items():
                    vectors.setdefault(name, []).append(matrix)
            extracted.update({name: np.concatenate(values) for name, values in vectors.items()})
    expected = (len(samples), src.original.DIMENSION)
    if any(array.shape != expected or not np.isfinite(array).all() for array in extracted.values()):
        raise ValueError('An auxiliary signature has an invalid frozen representation.')
    path = out / 'auxiliary-features.npz'
    np.savez_compressed(path, signature_ids=[x.signature for x in samples], classes=[x.class_index for x in samples],
                        measured_grams=[x.grams for x in samples], author_energy_kcal=[x.kcal for x in samples], **extracted)
    return {'sha256': sha256(path), 'encoder': provenance, 'device': 'cpu', 'precision': str(precision),
            'original_training_rgb_ids': source_slots.tolist(), 'identical_rgb_precision_replay': replay}


def readout(data, rgb, auxiliary, cls, weight, energies, permutation, targets, fit, held, slots):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('An evaluated original food entered the fitted auxiliary energy model.')
    gram, cross = 0., 0.
    paired_rgb = frozen_rgb.paired_rgb
    for source, extra, factor in zip(rgb, auxiliary, paired_rgb.RGB_WEIGHTS, strict=True):
        center = source[fit].mean((0, 1))
        reference = source[fit].mean(1)
        features = common.unit(np.concatenate((reference, extra)) - center)
        query = common.unit(source[held[:, None], slots].reshape(len(held) * slots.shape[1], -1) - center)
        gram += factor * paired_rgb.rgb_kernel(features, features)
        cross += factor * paired_rgb.rgb_kernel(query, features)
    y = np.log1p(targets[fit])
    width = len(fit)
    local, _ = common.readout(gram[:width, :width], cross[:, :width], y)
    controls = [targets[fit[data.classes[fit] == i]] for i in cls]
    if any(len(neighbors) == 0 for neighbors in controls):
        raise ValueError('A mapped auxiliary class has no original supervision in this fold.')
    medians = np.asarray([np.median(peers) for peers in controls])
    label = np.log1p(np.column_stack((medians, energies, energies[permutation])))
    train = np.vstack((np.repeat(y[:, None], label.shape[1], axis=1), label))
    kernel = gram.astype(np.float64)
    penalties = common.PENALTY / np.r_[np.ones(width), weight]
    kernel.flat[::len(kernel)+1] += penalties
    intercept = y.mean()
    pred = cross @ np.linalg.solve(kernel, train - intercept) + intercept
    amount = np.column_stack((local, pred)).clip(0., 9.3)
    return {name: amount[:, i].reshape(slots.shape) for i, name in enumerate(ARMS)}, medians


def calibrate(anchor, delta, strength):
    return np.expm1((np.log1p(anchor) + delta * strength).clip(0.)) if strength else anchor.copy()


def selection(data, estimates, strong, folds):
    truth = data.targets[data.train, None, 1]
    base = estimates[REFERENCE]
    delta = (estimates[MEASURED] - base).clip(-.5, .5)
    rotated = (estimates[PERMUTED] - base).clip(-.5, .5)
    outcomes = []
    for strength in latest.comparison.STRENGTHS:
        references = {}
        for label, anchor in (('same-auxiliary-rgb', np.expm1(base)), ('strong-frozen-ensemble', strong)):
            control_loss = np.abs(anchor - truth).mean(1)
            transfer_loss = np.abs(calibrate(anchor, delta, strength) - truth).mean(1)
            permutation_loss = np.abs(calibrate(anchor, rotated, strength) - truth).mean(1)
            effect = transfer_loss - control_loss
            changes = np.asarray([effect[rows].mean() for rows in folds])
            references[label] = {'control_mae_kcal': float(control_loss.mean()), 'shifted_mae_kcal': float(transfer_loss.mean()),
                                 'permuted_mae_kcal': float(permutation_loss.mean()), 'mean_change_kcal': float(effect.mean()),
                                 'fold_changes_kcal': changes.tolist(), 'fold_wins': int((changes < 0.).sum())}
        eligible = strength == 0. or all(x['fold_wins'] >= MIN_FOLD_WINS and x['mean_change_kcal'] < 0.
                                         for x in references.values())
        outcomes.append({'strength': strength, 'eligible': eligible, 'evidence': references,
                         'worst_mean_change_kcal': max(x['mean_change_kcal'] for x in references.values())})
    return min((row for row in outcomes if row['eligible']), key=lambda row: row['worst_mean_change_kcal']), outcomes


def run(args):
    data = Development.load(common.PREPARED)
    samples, source = fixture(data, args.fixture)
    cls = np.array([row.class_index for row in samples])
    count = Counter(cls.tolist())
    support = np.array([min(WEIGHT, CLASS_BUDGET / count[c]) for c in cls])
    values = np.array([row.kcal for row in samples])
    permutation = np.random.default_rng(7).permutation(len(values))
    if len(samples) < 4 or len(count) < 4:
        raise ValueError('Too few verified unique label signatures or mapped categories.')
    anchor, slots, prior = signed_proxy(data)
    plan = {'dataset': data.fingerprint, 'seed': 7, 'test_evaluations': 0, 'images_per_prediction': 1,
            'source_sha256': sha256(Path(__file__)), 'fixture': source, 'parent': prior,
            'signature_ids': [row.signature for row in samples], 'image_sha256': [row.image_sha256 for row in samples],
            'auxiliary_kcal': values.tolist(), 'classes': [data.labels[i] for i in cls], 'training_original_slots': slots.tolist(),
            'auxiliary_weights': support.tolist(), 'max_per_signature_weight': WEIGHT, 'max_weight_per_class': CLASS_BUDGET,
            'strength_grid': list(latest.comparison.STRENGTHS), 'paired_permutation_seed7': permutation.tolist(),
            'weight_selection_rule': 'require positive pooled effect and >=4/5 object folds against both references; minimize worst mean change',
            'permuted_arm_is_diagnostic': True, 'fit_quantity': 'author energy kcal, evaluated as scalar kcal',
            'external_signature_count': len(samples), 'external_classes': len(count),
            'external_signatures_at_least_187g': sum(x.grams >= 187. for x in samples), 'predictor_volume_fixed': True,
            'external_rgb_preprocessing': 'same native crop and black padding; standalone full group uses available saved prepared black-padded crop',
            'instances_from_signatures_are_counted_once': True, 'dev_targets_used_to_fit_or_select': False}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    planfile = out / 'experiment-plan.json'
    if args.stage == 'register':
        if planfile.exists() and read_json(planfile) != plan:
            raise ValueError('The prepared experiment is already locked to a different fixture.')
        atomic_json(planfile, plan)
        print(f'Registered {len(samples)} signatures in {len(count)} categories: {sha256(planfile)}.', flush=True)
        return
    if read_json(planfile) != plan:
        raise ValueError('The NutritionVerse energy model does not match the registered protocol.')
    stampfile = out / 'auxiliary-features.json'
    if args.stage == 'encode':
        stamp = encode(data, samples, out)
        atomic_json(stampfile, {**stamp, 'experiment_plan_sha256': sha256(planfile)})
        print(f'Encoded {len(samples)} independent label signatures on CPU.', flush=True)
        return
    cache = out / 'auxiliary-features.npz'
    stamp = read_json(stampfile)
    if stamp['sha256'] != sha256(cache) or stamp['experiment_plan_sha256'] != sha256(planfile):
        raise ValueError('The signed auxiliary feature archive differs.')
    with np.load(cache, allow_pickle=False) as item:
        if item['signature_ids'].tolist() != plan['signature_ids'] or not np.array_equal(item['author_energy_kcal'], values):
            raise ValueError('Auxiliary energy labels or identities changed after extraction.')
        auxiliary = [item[key] for key in frozen_rgb.paired_rgb.GROUPS]
    rgb, _, dino = common.rgb_inputs(data)
    target = np.full(len(data.objects), np.nan, dtype=np.float64)
    target[data.train] = data.targets[data.train, 1]
    lock = out / 'training-lock.json'
    trace = out / 'training-oof.npz'
    if args.stage == 'train':
        results = {name: np.full(slots.shape, np.nan) for name in ARMS}
        folds, scopes = [], []
        for fit, held in data.folds(7):
            index = np.searchsorted(data.train, held)
            predicted, centroids = readout(data, rgb, auxiliary, cls, support, values, permutation, target, fit, held, slots[index])
            for name, amount in predicted.items():
                results[name][index] = amount
            folds.append(index)
            scopes.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist(), 'class_median_targets_kcal': centroids.tolist()})
            print(f'NutritionVerse-Real energy fold {len(folds)}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in results.values()):
            raise ValueError('Incomplete grouped training OOF estimates.')
        chosen, grid = selection(data, results, anchor, folds)
        np.savez_compressed(trace, object_ids=data.train, view_slots=slots, strong_energy=anchor, **results)
        checks = {'dataset': data.fingerprint, 'seed': 7, 'plan_sha256': sha256(planfile), 'archive_sha256': sha256(trace),
                  'dino_sha256': dino, 'auxiliary_sha256': stamp['sha256'], 'folds': scopes, 'chosen': chosen, 'grid': grid,
                  'training_original_objects': len(data.train), 'training_original_rgb': slots.size,
                  'readout_oof_energy_mae_kcal': {name: float(np.abs(np.expm1(log)-target[data.train,None]).mean()) for name, log in results.items()},
                  'development_evaluations': 0, 'test_evaluations': 0, 'eligible_for_development': bool(chosen['strength'])}
        atomic_json(lock, checks)
        print(f'Training-locked NutritionVerse-Real energy: {chosen}.', flush=True)
        return
    locked = read_json(lock)
    if locked['plan_sha256'] != sha256(planfile) or locked['archive_sha256'] != sha256(trace) or not locked['eligible_for_development']:
        raise ValueError('The physical energy candidate must pass its train-only gate before development.')
    dev_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    readings, _ = readout(data, rgb, auxiliary, cls, support, values, permutation, target, data.train, data.val, dev_slots)
    delta = (readings[MEASURED] - readings[REFERENCE]).clip(-.5, .5)
    base = open_ledger(ANCHOR, data)
    prediction = base.copy()
    prediction[..., 1] = calibrate(base[..., 1], delta, locked['chosen']['strength'])
    raw = out / 'development-energy-readouts.npz'
    np.savez_compressed(raw, ids=data.val, view_slots=dev_slots, **readings)
    ledger = out / 'locked-nutritionverse-energy.csv'
    save_predictions(ledger, data, prediction, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), prediction)
    result = {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
              'train_lock_sha256': sha256(lock), 'dev_readouts_sha256': sha256(raw), 'ledger_sha256': sha256(ledger),
              'candidate': metrics(data, prediction, data.val), 'incumbent': metrics(data, base, data.val),
              'paired_vs_incumbent': paired(data, base, prediction), 'chosen': locked['chosen']}
    atomic_json(out / 'results.json', result)
    print(f'Locked single-RGB NutritionVerse result {result["candidate"]["selection_score"]:.8%}.', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('register', 'encode', 'train', 'evaluate'))
    p.add_argument('--fixture', type=Path, default=FIXTURE)
    p.add_argument('--output', type=Path, default=OUTPUT)
    run(p.parse_args())
