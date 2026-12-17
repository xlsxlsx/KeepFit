"""Evaluate independent FoodKit volume labels under the fixed seed-7 RGB split."""

import argparse
from pathlib import Path
import zlib

import numpy as np
from PIL import Image, ImageOps
import torch

from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_paired_rgb_compare as paired_rgb
from . import metafood3d_v2_seed7_paired_rgb_features as encoding
from . import prepare_foodkit_probe as source
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_rgb import ASSETS, native_crop


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-foodkit-volume-v1'
ANCHOR = paired_rgb.OUTPUT / 'locked-rgb-geometry.csv'
FOODS = ('aguacate', 'banana', 'capsicum', 'donut', 'falafel')
CONTROL, TRUE, PERMUTED = 'class-median', 'measured-volume', 'permuted-volume'
VARIANTS = (CONTROL, TRUE, PERMUTED)
EXTERNAL_WEIGHT = .4
MIN_FOLD_WINS = 3
MIN_CPU_REPLAY_COSINE = .99


def checked_source(data):
    path = source.OUTPUT / 'verified-members.json'
    audit = read_json(source.OUTPUT / 'transfer-audit.json')
    stamp = read_json(path)
    if (audit['member_manifest_sha256'] != sha256(path) or audit['dataset'] != data.fingerprint
            or stamp['doi'] != '10.6084/m9.figshare.31158847.v1' or stamp['source_table'] != source.PAPER_TABLE
            or stamp['license']['name'] != 'CC BY 4.0' or stamp['test_evaluations'] != 0):
        raise ValueError('Independent measured evidence does not match the verified source.')
    files = {row['member']: row for row in stamp['members']}
    for food in FOODS:
        sample = stamp['samples'][food]
        if sample['category_match'] != 'exact' or sample['category_candidate'] not in data.labels or sample['table2_volume_ml'] <= 0:
            raise ValueError(f'Missing original training class or author volume for {food}.')
        pair = []
        for group in ('images', 'masks_omvs'):
            entry = files[sample['scene_files'][group]]
            filename = Path(entry['local_path']).resolve()
            if not filename.is_relative_to((source.RAW / 'verified-samples' / food).resolve()):
                raise ValueError(f'FoodKit file path left its verified scene: {food}.')
            if sha256(filename) != entry['sha256'] or zlib.crc32(filename.read_bytes()) != int(entry['member_crc32'], 16):
                raise ValueError(f'RGB or mask provenance differs for {food}.')
            pair.append(filename)
        yield food, sample['category_candidate'], float(sample['table2_volume_ml']), *pair


def external_inputs(image_path, mask_path):
    with Image.open(image_path) as rgb, Image.open(mask_path) as mask:
        rgb = np.array(rgb.convert('RGB'), copy=True)
        fg = np.asarray(mask.convert('L'))
    if rgb.shape[:2] != fg.shape or set(np.unique(fg)) != {0, 255}:
        raise ValueError('Expected a single aligned author food mask.')
    rgb[fg == 0] = 0
    image = Image.fromarray(rgb)
    size = encoding.original.SIZE
    return native_crop(image), np.asarray(ImageOps.pad(image, (size, size), Image.Resampling.BILINEAR, color=(0, 0, 0)))


@torch.inference_mode()
def cpu_encoder(data, rows, out):
    torch.set_num_threads(4)
    device, dtype = torch.device('cpu'), torch.float32
    weights = encoding.WEIGHTS
    src = encoding.original.DEPENDENCIES / 'src' / f'MoGe-{encoding.original.MOGE_REVISION}'
    cache, stamp = encoding.encoder_protocol(data, weights, src, torch.bfloat16)
    model = encoding.original.load_model(weights, src, device, dtype)
    center = torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1)
    spread = torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1)
    crops, full = map(np.stack, zip(*(external_inputs(row[-2], row[-1]) for row in rows), strict=True))
    subset = data.train[:2]
    local = (subset[:, None] * VIEWS + np.arange(4)).ravel()
    storage = data.view_indices[subset, :4].ravel()
    native = np.load(ASSETS / 'native-crops.npy', mmap_mode='r', allow_pickle=False)
    if sha256(ASSETS / 'native-crops.npy') != stamp['original_embeddings_protocol']['crop_sha256']:
        raise ValueError('Frozen native RGB crops differ from the source DINOv2 record.')
    prepared = data.rgb_cache()
    external, replay = {}, {}
    with np.load(cache, allow_pickle=False) as gpu:
        for group, images, same_original in (('crop', crops, native[local]), ('full', full, prepared[storage])):
            output = encoding.features(model, np.concatenate((images, same_original)), group, device, center, spread, dtype)
            for key, vectors in output.items():
                external[key], cpu = np.split(vectors, [len(images)])
                reference = gpu[key][local]
                cosines = (common.unit(cpu) * common.unit(reference)).sum(1)
                replay[key] = {'min_cosine': float(cosines.min()), 'max_absolute': float(np.abs(cpu - reference).max())}
                if np.any(cosines < MIN_CPU_REPLAY_COSINE):
                    raise ValueError(f'CPU/GPU RGB embeddings differ materially for {key}: {replay[key]}.')
    ids = [row[0] for row in rows]
    classes = np.array([data.labels.index(row[1]) for row in rows])
    labels = np.array([row[2] for row in rows])
    archive = out / 'external-features.npz'
    if any(x.shape != (len(ids), encoding.original.DIMENSION) or not np.isfinite(x).all() for x in external.values()):
        raise ValueError('Incomplete frozen external features.')
    np.savez(archive, ids=ids, classes=classes, volume_ml=labels, **external)
    return [external[key] for key in paired_rgb.GROUPS], classes, labels, {'encoder': stamp, 'cpu_precision': str(dtype),
                    'gpu_replay_min_cosine': MIN_CPU_REPLAY_COSINE, 'gpu_replay': replay, 'encoder_device': 'cpu',
                    'archive_sha256': sha256(archive), 'original_training_replay_views': local.tolist()}


def strong_proxy(data):
    branch = paired_rgb.OUTPUT
    lock_path, cache = branch / 'training-lock.json', branch / 'training-oof.npz'
    lock, summary = read_json(lock_path), read_json(branch / 'results.json')
    if (lock['training_oof_sha256'] != sha256(cache) or summary['training_lock_sha256'] != sha256(lock_path)
            or summary['dataset'] != data.fingerprint or summary['seed'] != common.SEED or summary['test_evaluations'] != 0
            or summary['candidates'][ANCHOR.stem]['ledger_sha256'] != sha256(ANCHOR) or lock['oof_choices'] != summary['choices']):
        raise ValueError('Current strong proxy or frozen anchor failed provenance checks.')
    for (fit, held), scope in zip(data.folds(common.SEED), lock['folds'], strict=True):
        if set(held) != set(scope['query_ids']) or set(fit) != set(scope['fit_ids']):
            raise ValueError('Strong proxy folds differ from original specimen groups.')
    choice = summary['choices'][0]
    with np.load(cache, allow_pickle=False) as file:
        np.testing.assert_array_equal(data.train, file['ids'])
        volume = common.transfer(file['strong_anchor'][..., 0], file[paired_rgb.MATCHED][..., 0],
                                 file[choice['arm']][..., 0], choice['strength'])
    if volume.shape != (len(data.train), VIEWS) or not np.isfinite(volume).all():
        raise ValueError('Strong proxy volume arrays are incomplete.')
    return volume, {'training_oof_sha256': sha256(cache), 'training_lock_sha256': sha256(lock_path),
                    'frozen_ledger_sha256': sha256(ANCHOR), 'paired_rgb_branch_choice': choice}


def readout(data, rgb, auxiliary, classes, external, target, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('The trained original RGB identities overlap held specimens.')
    cross, gram = 0., 0.
    for base, outside, weight in zip(rgb, auxiliary, paired_rgb.RGB_WEIGHTS, strict=True):
        center = base[fit].mean((0, 1))
        filtered = common.unit(np.concatenate((base[fit].mean(1), outside)) - center)
        held = common.unit(base[query].reshape(len(query) * VIEWS, -1) - center)
        gram += weight * paired_rgb.rgb_kernel(filtered, filtered)
        cross += weight * paired_rgb.rgb_kernel(held, filtered)
    y = np.log1p(target[fit])
    local, _ = common.readout(gram[:len(fit), :len(fit)], cross[:, :len(fit)], y)
    nearest = np.array([np.median(target[fit[data.classes[fit] == label]]) for label in classes])
    if not np.isfinite(nearest).all():
        raise ValueError('At least one FoodKit category lacks original fold-local supervision.')
    log_labels = np.log1p(np.column_stack((nearest, external, np.roll(external, 1))))
    added = np.vstack((np.repeat(y[:, None], len(VARIANTS), axis=1), log_labels))
    weights = np.r_[np.ones(len(fit)), np.full(len(external), EXTERNAL_WEIGHT)]
    kernel = gram.astype(np.float64)
    kernel.flat[::len(kernel) + 1] += common.PENALTY / weights
    # Hold the intercept fixed across arms including the original-only baseline.
    self_center = y.mean()
    extra = cross @ np.linalg.solve(kernel, added - self_center) + self_center
    response = np.column_stack((local, extra)).clip(0., 9.3)
    return {name: response[:, k].reshape(len(query), VIEWS) for k, name in enumerate(('original-only', *VARIANTS))}, nearest.tolist()


def scalar_volume(anchor, delta, strength):
    return np.expm1(np.maximum(0., np.log1p(anchor) + delta * strength)) if strength else anchor.copy()


def select(data, oof, proxy):
    target = data.targets[data.train, None, 0]
    baseline = np.abs(proxy - target).mean(1)
    slots = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    raw = np.clip(oof[TRUE] - oof[CONTROL], -.5, .5)
    shuffled = np.clip(oof[PERMUTED] - oof[CONTROL], -.5, .5)
    values = []
    for strength in common.STRENGTHS:
        true = np.abs(scalar_volume(proxy, raw, strength) - target).mean(1)
        null = np.abs(scalar_volume(proxy, shuffled, strength) - target).mean(1)
        effect = true - baseline
        folds = [float(effect[part].mean()) for part in slots]
        wins = sum(x < 0. for x in folds)
        accepted = strength == 0. or (wins >= MIN_FOLD_WINS and true.mean() < null.mean())
        values.append({'strength': float(strength), 'eligible': bool(accepted), 'volume_mae_ml': float(true.mean()),
                       'permutation_mae_ml': float(null.mean()), 'fold_change_ml': folds, 'fold_wins': wins})
    selected = min((row for row in values if row['eligible']), key=lambda row: row['volume_mae_ml'])
    return selected, values, float(baseline.mean())


def run(out):
    data = Development.load(common.PREPARED)
    rows = list(checked_source(data))
    if len(rows) < 4 or len({row[1] for row in rows}) != len(rows):
        raise ValueError('Need at least four verified, conservative and distinct auxiliary foods.')
    out.mkdir(parents=True, exist_ok=False)
    plan = {'seed': 7, 'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)), 'anchor_sha256': sha256(ANCHOR),
            'foodkit_manifest_sha256': sha256(source.OUTPUT / 'verified-members.json'), 'sources': [row[0] for row in rows],
            'foodkit_volume_only': True, 'reuses_foodkit_metadata_for_inference': False, 'fixed_energy': True,
            'external_weight': EXTERNAL_WEIGHT, 'strength_grid': common.STRENGTHS.tolist(), 'min_fold_wins': MIN_FOLD_WINS,
            'permutation': 'one-step cyclic roll in the fixed verified specimen order', 'test_evaluations': 0}
    plan_path = out / 'experiment-plan.json'
    atomic_json(plan_path, plan)
    auxiliary, classes, external, stamp = cpu_encoder(data, rows, out)
    print(f'Encoded {len(rows)} masked FoodKit RGBs on CPU. Original CPU/GPU replay {stamp["gpu_replay"]}.', flush=True)
    rgb, _, visual_sha = common.rgb_inputs(data)
    proxy, proxy_proof = strong_proxy(data)
    target = np.zeros(len(data.objects), np.float64)
    target[data.train] = data.targets[data.train, 0]
    oof, folds = {}, []
    for fit, held in data.folds(common.SEED):
        estimates, labels = readout(data, rgb, auxiliary, classes, external, target, fit, held)
        for name, values in estimates.items():
            oof.setdefault(name, np.full_like(proxy, np.nan))[np.searchsorted(data.train, held)] = values
        folds.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist(), 'matched_metafood_class_medians_ml': labels})
        print(f'FoodKit grouped train fold {len(folds)}/5.', flush=True)
    if any(not np.isfinite(x).all() for x in oof.values()):
        raise ValueError('Matched comparison lacks original OOF coverage.')
    selected, grid, baseline = select(data, oof, proxy)
    training = out / 'training-oof.npz'
    np.savez_compressed(training, ids=data.train, proxy=proxy, **oof)
    lock = out / 'training-lock.json'
    atomic_json(lock, {**plan, 'experiment_plan_sha256': sha256(plan_path), 'external_features': stamp, 'strong_proxy': proxy_proof,
                       'original_dino_sha256': visual_sha, 'training_oof_sha256': sha256(training), 'folds': folds,
                       'foodkit_author_volume_ml': dict(zip(FOODS, external.tolist(), strict=True)),
                       'standalone_readout_oof_volume_mae_ml': {key: float(np.abs(np.expm1(x) - target[data.train, None]).mean()) for key, x in oof.items()},
                       'strong_proxy_oof_volume_mae_ml': baseline, 'volume_strength_grid': grid, 'selected': selected})
    anchor = open_ledger(ANCHOR, data)
    dev, medians = readout(data, rgb, auxiliary, classes, external, target, data.train, data.val)
    delta = np.clip(dev[TRUE] - dev[CONTROL], -.5, .5)
    shifted = anchor.copy()
    shifted[..., 0] = scalar_volume(anchor[..., 0], delta, selected['strength'])
    dev_archive = out / 'development-readouts.npz'
    np.savez_compressed(dev_archive, ids=data.val, **dev)
    report = {}
    for key, est in (('incumbent', anchor), ('locked-foodkit-volume', shifted)):
        path = out / f'{key}.csv'
        save_predictions(path, data, est, data.val)
        report[key] = {'score': metrics(data, est, data.val), 'ledger_sha256': sha256(path)}
        print(f'{key}: {report[key]["score"]["selection_score"]:.8%}', flush=True)
    summary = {'dataset': data.fingerprint, 'seed': 7, 'test_evaluations': 0, 'images_per_prediction': 1,
               'training_lock_sha256': sha256(lock), 'development_readouts_sha256': sha256(dev_archive), 'candidates': report,
               'matched_metafood_class_medians_ml': medians, 'locked_strength': selected['strength'],
               'standalone_readout_dev_volume_mae_ml': {key: float(np.abs(np.expm1(x) - data.targets[data.val, None, 0]).mean()) for key, x in dev.items()},
               'paired_vs_incumbent': paired(data, anchor, shifted)}
    atomic_json(out / 'results.json', summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUTPUT)
    run(p.parse_args().output)
