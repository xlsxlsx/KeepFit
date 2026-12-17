"""Compare native and bandwidth-matched same-image DINO patch repetition cues."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from . import metafood3d_v2_dino_large as dino
from .metafood3d_v2_phase3_patch_distribution import numeric_kernel
from . import metafood3d_v2_phase5_unidepth_reference as latest
from . import metafood3d_v2_seed7_moge3_dense_compare as depth
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_native_dino_features as source
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_smoke import read_render
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase5-patch-repetition-v1'
ARMS = ('matched-res', 'native-res')
STRENGTHS = (0., .125, .25, .5, .75, 1.)
LAGS = (1, 2, 3, 5, 8, 12)
SIDE = 32


@torch.inference_mode()
def descriptors(model, pixels):
    image = torch.as_tensor(np.array(pixels, copy=True), device='cuda').permute(0, 3, 1, 2)
    mu = image.new_tensor([.485, .456, .406], dtype=torch.float32)[None, :, None, None]
    sd = image.new_tensor([.229, .224, .225], dtype=torch.float32)[None, :, None, None]
    mask = F.avg_pool2d((image.amax(1, keepdim=True) > 2).float(), 14, 14).squeeze(1)
    hidden = model.forward_features(((image.float() / 255. - mu) / sd).bfloat16())['x_norm_patchtokens']
    hidden = hidden.float().reshape(len(image), SIDE, SIDE, dino.DIMENSION)
    center = (hidden * mask[..., None]).sum((1, 2), keepdim=True) / mask.sum((1, 2), keepdim=True)[..., None].clamp_min(.01)
    normalized = F.normalize(hidden - center, dim=-1)
    output = []
    for lag in LAGS:
        axes = []
        for a, m in ((normalized, mask), (normalized.transpose(1, 2), mask.transpose(1, 2))):
            sim = (a[:, lag:] * a[:, :-lag]).sum(-1)
            support = m[:, lag:] * m[:, :-lag]
            mean = (support * sim).sum((1, 2)) / support.sum((1, 2)).clamp_min(.1)
            density = (support * (sim > .45)).sum((1, 2)) / support.sum((1, 2)).clamp_min(.1)
            axes.append((mean, density))
        for x, y in zip(*axes, strict=True):
            output.extend(((x + y) / 2., torch.abs(x - y)))
    return torch.stack(output, 1).cpu().numpy()


def extract(arrays):
    model = dino.load_model(source.CHECKPOINT, source.SOURCE, torch.device('cuda'), torch.bfloat16)
    out = {}
    for name, rgb in zip(ARMS, arrays, strict=True):
        panels = []
        for i in range(0, len(rgb), 16):
            panels.append(descriptors(model, rgb[i:i + 16]))
            if (i + 16) % 256 == 0:
                print(f'{name} {i + 16}/{len(rgb)} images.', flush=True)
        out[name] = np.concatenate(panels)
    return out


def development_photos(data):
    frames = data.view_indices[data.val].ravel()
    prepared = data.rgb_cache()
    meta = read_json(data.root / 'dataset.json')
    p = Path(meta['archive'])
    status = p.stat()
    if (status.st_size, status.st_mtime_ns) != (meta['archive_size'], meta['archive_mtime_ns']):
        raise ValueError('Raw RGB archive no longer matches the original split.')
    expected = [(name, h) for i in data.val for name, h in zip(data.objects[i]['views'], data.objects[i]['view_crc32'], strict=True)]
    with ZipFile(p) as bank, ThreadPoolExecutor(max_workers=5) as pool:
        def load(entry):
            (name, crc), frame = entry
            if f'{bank.getinfo(name).CRC:08x}' != crc:
                raise ValueError(f'Original image CRC changed for {name}.')
            image = ImageOps.exif_transpose(read_render(bank, name)).convert('RGB')
            pixel = ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR, color=(0, 0, 0))
            np.testing.assert_array_equal(np.asarray(pixel), prepared[frame])
            interpolated = pixel.resize((448, 448), Image.Resampling.BILINEAR)
            native = ImageOps.pad(image, (448, 448), method=Image.Resampling.BILINEAR, color=(0, 0, 0))
            return np.asarray(interpolated), np.asarray(native)

        pictures = list(pool.map(load, zip(expected, frames, strict=True), buffersize=24))
    return tuple(np.stack(x) for x in zip(*pictures, strict=True))


def forecasts(data, bank, fit, held, train, query, view):
    visual, outline, geometry = bank
    a, b = common.visual_kernel(visual, fit, held)
    for values, scale in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        g, cross = common.physical_kernel(values, fit, held)
        a, b = a + scale * g, b + scale * cross
    b = b.reshape(len(held), VIEWS, -1)[np.arange(len(held))[:, None], view].reshape(view.size, -1)
    target = np.log1p(data.targets[fit].astype(np.float64))
    controls = {'base': (a, b)}
    for name in ARMS:
        gram, cross = numeric_kernel(train[name], query[name])
        controls[name] = a + .35 * gram, b + .35 * cross
    return {key: np.expm1(common.readout(g, cross, target)[0].clip(0., 9.3)).reshape(*view.shape, 2)
            for key, (g, cross) in controls.items()}


def screen(data, oof, strong, slots, energy):
    rows = np.arange(len(slots))[:, None], slots
    base = strong[rows].copy()
    base[..., 1] = energy
    truth = data.targets[data.train, None]
    folds = [np.searchsorted(data.train, h) for _, h in data.folds(common.SEED)]
    chosen, grid = [], []
    for j in (0, 1):
        settings = []
        for control, arm in (('base', 'matched-res'), ('base', 'native-res'), ('matched-res', 'native-res')):
            a, b = (oof[k][..., j] for k in (control, arm))
            for w in STRENGTHS:
                evidence = []
                for anchor in (a, base[..., j]):
                    proposed = common.transfer(anchor, a, b, w) if w else anchor
                    change = (np.abs(proposed - truth[..., j]) - np.abs(anchor - truth[..., j])).mean(1)
                    grouping = [float(change[p].mean()) for p in folds]
                    evidence.append({'average': float(change.mean()), 'folds': grouping, 'wins': sum(x < 0 for x in grouping)})
                eligible = not w or all(x['average'] < 0 and x['wins'] >= 4 for x in evidence)
                settings.append({'control': control, 'arm': arm, 'strength': w, 'eligible': eligible,
                                 'evidence': evidence, 'worst': max(x['average'] for x in evidence)})
        chosen.append(min((r for r in settings if r['eligible']), key=lambda r: r['worst']))
        grid.append(settings)
    return chosen, grid


def run(args):
    torch.set_num_threads(4)
    data = Development.load(common.PREPARED)
    strong, slots, energy = latest.updated_reference(data)
    frames = data.view_indices[data.train[:, None], slots]
    photo_record = read_json(source.OUTPUT / 'train-pixels.json')
    paths = [source.PIXELS / f'train-{k}.npy' for k in source.GROUPS]
    if (photo_record['protocol']['dataset'] != data.fingerprint or photo_record['224_pixel_exact_replay_count'] != frames.size
            or sha256(source.CHECKPOINT) != dino.HF_SHA):
        raise ValueError('The 448-pixel source differs from the author checkpoint or the fixed training photographs.')
    np.testing.assert_array_equal(photo_record['protocol']['image_mapping']['original_frame_ids'], frames)
    hashes = {k: sha256(path) for k, path in zip(source.GROUPS, paths, strict=True)}
    if hashes != photo_record['rgb_sha256']:
        raise ValueError('Paired native and bandwidth-matched RGB caches changed.')
    visual, outline, rgb_sha = common.rgb_inputs(data)
    geometry, info = common.checked_moge(depth.DENSE, data, depth.WEIGHT_SHA256)
    bank = visual, outline, geometry
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(__file__), 'rgb_hashes': hashes, 'dino_sha256': dino.HF_SHA, 'rgb_bank_sha256': rgb_sha,
            'moge_features_sha256': info['features_sha256'], 'reference_sha256': sha256(latest.ANCHOR), 'patch_lags': list(LAGS)}
    protocol, features, pack, lock = (output / k for k in ('plan.json', 'training-features.npz', 'training-oof.npz', 'training-lock.json'))
    if args.stage == 'train':
        if lock.exists() or (features.exists() and read_json(protocol) != plan):
            raise ValueError('There is already a locked training experiment in this directory.')
        atomic_json(protocol, plan)
        if not features.exists():
            f = extract([np.load(p, mmap_mode='r', allow_pickle=False) for p in paths])
            np.savez_compressed(features, frames=frames, **f)
    else:
        frozen = read_json(lock)
        if read_json(protocol) != plan or frozen['plan_sha256'] != sha256(protocol) or frozen['feature_sha256'] != sha256(features) or frozen['oof_sha256'] != sha256(pack):
            raise ValueError('The locked native patch archive altered.')
        if not any(x['strength'] for x in frozen['selected']):
            print('No patch repetition correction qualified.', flush=True)
            return
    with np.load(features, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['frames'], frames)
        rows = {k: saved[k].reshape(*frames.shape, -1) for k in ARMS}
    if args.stage == 'train':
        oof = {k: np.full((*frames.shape, 2), np.nan) for k in ('base', *ARMS)}
        evidence = []
        for fit, held in data.folds(common.SEED):
            a, b = (np.searchsorted(data.train, x) for x in (fit, held))
            result = forecasts(data, bank, fit, held, {k: z[a] for k, z in rows.items()}, {k: z[b] for k, z in rows.items()}, slots[b])
            for k, value in result.items():
                oof[k][b] = value
            evidence.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'Patch repetition fold {len(evidence)}/5.', flush=True)
        if not all(np.isfinite(v).all() for v in oof.values()):
            raise ValueError('Validation fold predictions are nonfinite.')
        selected, table = screen(data, oof, strong, slots, energy)
        np.savez_compressed(pack, ids=data.train, frames=frames, **oof)
        outcome = {'plan_sha256': sha256(protocol), 'feature_sha256': sha256(features), 'oof_sha256': sha256(pack),
                   'selected': selected, 'grid': table, 'folds': evidence,
                   'training_mae_ml_kcal': {k: np.abs(v - data.targets[data.train, None]).mean((0, 1)).tolist() for k, v in oof.items()},
                   'development_evaluations': 0, 'test_evaluations': 0}
        atomic_json(lock, outcome)
        print(outcome['training_mae_ml_kcal'], [(x['arm'], x['strength']) for x in selected], flush=True)
        return

    summary = output / 'results.json'
    if summary.exists():
        raise FileExistsError(summary)
    candidates = {k: v.reshape(len(data.val), VIEWS, -1) for k, v in extract(development_photos(data)).items()}
    all_views = np.tile(np.arange(VIEWS), (len(data.val), 1))
    values = forecasts(data, bank, data.train, data.val, rows, candidates, all_views)
    base = open_ledger(latest.ANCHOR, data)
    result = base.copy()
    for j, rule in enumerate(frozen['selected']):
        if rule['strength']:
            result[..., j] = common.transfer(base[..., j], values[rule['control']][..., j], values[rule['arm']][..., j], rule['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    stats = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, result, data.val),
             'paired': paired(data, base, result), 'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock),
             'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(summary, stats)
    print(f"Locked patch repetition composite {stats['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(p.parse_args())
