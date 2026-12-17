"""Test whether a train-estimated focal length stabilizes single-image geometry estimates."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase4_geo_reference as reference
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_moge_features as geo
from . import metafood3d_v2_moge3_dense_features as moge
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-camera-prior-v1'
MODES = {'free-focal': 0., 'shrunk-focal': .5, 'fixed-focal': 1.}
STRENGTHS = (0., .125, .25, .5, .75, 1.)
SIDE = 56


def train_slots(data):
    rng = np.random.default_rng(common.SEED)
    return np.stack([np.sort(rng.choice(VIEWS, 5, replace=False)) for _ in data.train])


@torch.inference_mode()
def predict_maps(data, frames, batch):
    device = torch.device('cuda')
    model = moge.load_dense_model(moge.WEIGHTS, geo.DEPENDENCIES, device)
    raw = data.rgb_cache()
    desc, sizes = [], []
    rows = frames.ravel()
    for start in range(0, len(rows), batch):
        pixels = torch.from_numpy(raw[rows[start:start + batch]]).to(device).permute(0, 3, 1, 2)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            estimate = model.forward(pixels.float() / 255., num_tokens=1225)
        points = estimate['points'].float()[:, 2::4, 2::4]
        valid = (pixels.amax(1)[:, 2::4, 2::4] > 2) & points.isfinite().all(-1)
        packed = torch.cat((torch.nan_to_num(points), valid[..., None]), -1).cpu().numpy()
        desc.append(packed)
        sizes.append(estimate['metric_scale'].float().reshape(-1).cpu().numpy())
        covered = start + len(pixels)
        if covered % 384 == 0 or covered == len(rows):
            print(f'Affine point maps {covered}/{len(rows)} RGBs.', flush=True)
    coordinates = np.concatenate(desc).reshape(*frames.shape, SIDE, SIDE, 4)
    scale = np.concatenate(sizes).reshape(frames.shape)
    if not np.isfinite(coordinates).all() or not np.isfinite(scale).all() or (scale <= 0.).any():
        raise ValueError('Invalid metric scale in the original single-view forward pass.')
    return coordinates, scale


def camera_moments(coords, metric_scale):
    """Fit z = f * ((u*x+v*y)/(u²+v²)) - shift using only foreground rays."""
    coord = (np.arange(SIDE) * 4. + 2.5) / 224. - .5
    u, v = np.meshgrid(coord, coord)
    radial2 = u * u + v * v
    rows = []
    for value, scale in zip(coords.reshape(-1, SIDE, SIDE, 4), metric_scale.ravel(), strict=True):
        x, y, z, mask = np.moveaxis(value.astype(np.float64), -1, 0)
        keep = (mask > 0) & (radial2 > .014 ** 2)
        if keep.sum() < 12:
            rows.append([1., .01, 0., 0., 0., 0., 0., 0., 0., float(scale), 0., 0.])
            continue
        ratio = ((u * x + v * y) / radial2)[keep]
        depth = z[keep]
        lo, hi = np.quantile(ratio, (.05, .95))
        fit = (ratio >= lo) & (ratio <= hi)
        r, d = ratio[fit], depth[fit]
        centered = r - r.mean()
        slope = (centered @ (d - d.mean())) / max(centered @ centered, 1.e-8)
        spread = np.percentile(depth, (5, 25, 50, 75, 95)) - np.median(depth)
        rows.append([float(np.clip(slope, .25, 5.)), np.median(r), np.median(d) - np.median(depth),
                     *spread, keep.mean(), float(scale), np.std(r), float(np.mean(np.abs(d - d.mean() - slope * centered)))])
    return np.array(rows).reshape(*metric_scale.shape, -1)


def calibrated(rows, focal_prior, shrinkage):
    focal = np.exp((1. - shrinkage) * np.log(rows[..., 0]) + shrinkage * np.log(focal_prior))
    # Treat the median ray as the depth origin and apply the model's original predicted global metric scale.
    median_z = (focal * rows[..., 1] - rows[..., 2]).clip(.01)
    z = (median_z[..., None] + rows[..., 3:8]).clip(.01)
    pixel_length = z[..., 2] / focal * rows[..., 9]
    area = rows[..., 8] * pixel_length ** 2
    relief = (z[..., 4] - z[..., 0]).clip(1.e-4) * rows[..., 9]
    result = np.stack((focal, np.log(area.clip(1.e-8)), np.log(relief), np.log(z[..., 2] * rows[..., 9]),
                     np.log((area * relief).clip(1.e-12)), np.log((area ** 1.5).clip(1.e-12)),
                     rows[..., 10], rows[..., 11]), -1)
    return np.where(rows[..., 8:9] > 0., result, 0.)


def kernels(known, held):
    width = known.shape[-1]
    low, center, high = np.quantile(known.reshape(-1, width), (.05, .5, .95), axis=0)
    spread = ((high - low) / 3.2897).clip(.02)
    x = np.median(((known - center) / spread).clip(-5., 5.), axis=1)
    y = ((held.reshape(-1, width) - center) / spread).clip(-5., 5.)

    def kernel(a, b):
        dot = (a @ b.T) / width
        distance = (np.square(a).mean(1, keepdims=True) + np.square(b).mean(1) - 2. * dot).clip(0.)
        return .25 * dot + np.exp(-.65 * distance)

    return kernel(x, x), kernel(y, x)


def model(data, visual, outline, training, query, fit, held, views):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Focal prior calibration must use original training specimens only.')
    a, b = common.visual_kernel(visual, fit, held)
    o, q = common.physical_kernel(outline, fit, held)
    a, b = a + .4 * o, b + .4 * q
    b = b.reshape(len(held), VIEWS, -1)[np.arange(len(held))[:, None], views].reshape(views.size, -1)
    truth = np.log1p(data.targets[fit].astype(np.float64))
    focal = float(np.median(training[..., 0][training[..., 8] > 0.]))
    result = {}
    for key, weight in MODES.items():
        x = calibrated(training, focal, weight)
        y = calibrated(query, focal, weight)
        std, oof = kernels(x, y)
        log, _ = common.readout(a + .3 * std, b + .3 * oof, truth)
        result[key] = np.expm1(log.clip(0., 9.3)).reshape(*views.shape, 2)
    for key in tuple(MODES)[1:]:
        result[key][query[..., 8] == 0.] = result['free-focal'][query[..., 8] == 0.]
    return result, focal


def select(data, oof, slots, strong, exact_slots, energy):
    labels = data.targets[data.train, None]
    active = np.any(slots[..., None] == exact_slots[:, None, :], axis=-1)
    e = strong[..., 1].copy()
    for i in range(exact_slots.shape[1]):
        e = np.where(slots == exact_slots[:, i, None], energy[:, i, None], e)
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    choices, tables = [], []
    for j in (0, 1):
        grid = []
        for mode in tuple(MODES)[1:]:
            base, candidate = (oof[key][..., j] for key in ('free-focal', mode))
            for strength in STRENGTHS:
                proposals = [(base, np.ones_like(active)), (strong[..., j], np.ones_like(active))]
                if j == 1:
                    proposals.append((e, active))
                signals = []
                for anchor, mask in proposals:
                    corrected = common.transfer(anchor, base, candidate, strength) if strength else anchor
                    movement = np.abs(corrected - labels[..., j]) - np.abs(anchor - labels[..., j])
                    diff = [float(movement[ids][mask[ids]].mean()) for ids in folds]
                    signals.append({'mae_change': float(movement[mask].mean()), 'folds': diff, 'wins': sum(x < 0 for x in diff)})
                valid = strength == 0 or all(u['mae_change'] < 0 and u['wins'] >= 4 for u in signals)
                grid.append({'mode': mode, 'strength': strength, 'eligible': valid, 'evidence': signals,
                             'worst': max(u['mae_change'] for u in signals)})
        choices.append(min((rule for rule in grid if rule['eligible']), key=lambda rule: rule['worst']))
        tables.append(grid)
    return choices, tables


def run(args):
    torch.set_num_threads(4)
    data = Development.load(common.PREPARED)
    slots = train_slots(data)
    frames = data.view_indices[data.train[:, None], slots]
    visual, outline, dino_hash = common.rgb_inputs(data)
    strong, exact_slots, energy = reference.updated_reference(data)
    weights = sha256(moge.WEIGHTS)
    if weights != moge.WEIGHT_SHA256:
        raise ValueError('The released MoGe-3 checkpoint changed.')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'source_sha256': sha256(__file__),
            'model_sha256': weights, 'dino_sha256': dino_hash, 'outline_sha256': sha256(common.FOREGROUND),
            'train_frames': frames.tolist(), 'camera_shrinkage': MODES, 'anchor_sha256': sha256(reference.ANCHOR),
            'selection_strengths': list(STRENGTHS), 'images_per_prediction': 1, 'test_evaluations': 0, 'batch': args.batch}
    plan_file, feature_file, predictions_file, lock_file = (output / k for k in ('plan.json', 'training-camera.npz',
                                                                                 'training-oof.npz', 'training-lock.json'))
    if args.stage == 'train':
        if lock_file.exists() or (feature_file.exists() and read_json(plan_file) != plan):
            raise ValueError('The current directory already contains an incompatible or complete run.')
        atomic_json(plan_file, plan)
        if not feature_file.exists():
            points, scale = predict_maps(data, frames, args.batch)
            training = camera_moments(points, scale)
            np.savez_compressed(feature_file, frames=frames, values=training)
    else:
        if read_json(plan_file) != plan:
            raise ValueError('The locked camera training inputs changed.')
        locked = read_json(lock_file)
        if locked['training_features_sha256'] != sha256(feature_file) or locked['oof_sha256'] != sha256(predictions_file):
            raise ValueError('The signed camera archive changed.')
        if not any(rule['strength'] for rule in locked['selected']):
            print('No camera transfer passed training. Development skipped.', flush=True)
            return
    with np.load(feature_file, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['frames'], frames)
        training = cache['values']
    if args.stage == 'train':
        oof = {k: np.full((*frames.shape, 2), np.nan) for k in MODES}
        cohorts = []
        for fit, held in data.folds(common.SEED):
            i, j = (np.searchsorted(data.train, ids) for ids in (fit, held))
            outcomes, focal = model(data, visual, outline, training[i], training[j], fit, held, slots[j])
            for mode, value in outcomes.items():
                oof[mode][j] = value
            cohorts.append({'fit': fit.tolist(), 'held': held.tolist(), 'normalized_focal_prior': focal})
        if not all(np.isfinite(x).all() for x in oof.values()):
            raise ValueError('Missing camera estimates in held training folds.')
        choices, grid = select(data, oof, slots, strong[np.arange(len(data.train))[:, None], slots], exact_slots, energy)
        np.savez_compressed(predictions_file, ids=data.train, frames=frames, **oof)
        stats = {mode: np.abs(x - data.targets[data.train, None]).mean((0, 1)).tolist() for mode, x in oof.items()}
        atomic_json(lock_file, {'plan_sha256': sha256(plan_file), 'training_features_sha256': sha256(feature_file),
                               'oof_sha256': sha256(predictions_file), 'selected': choices, 'trials': grid,
                               'training_mae_ml_kcal': stats, 'cohorts': cohorts, 'insufficient_foreground': int((training[..., 8] == 0).sum()),
                               'test_evaluations': 0,
                               'development_evaluations': 0})
        print(stats, [(r['mode'], r['strength']) for r in choices], flush=True)
        return

    if (output / 'results.json').exists():
        raise FileExistsError('The camera candidate was already scored.')
    raw, scale = predict_maps(data, data.view_indices[data.val], args.batch)
    arrays = camera_moments(raw, scale)
    view_ids = np.tile(np.arange(VIEWS), (len(data.val), 1))
    predictions, focal = model(data, visual, outline, training, arrays, data.train, data.val, view_ids)
    base = open_ledger(reference.ANCHOR, data)
    result = base.copy()
    for i, rule in enumerate(locked['selected']):
        if rule['strength']:
            result[..., i] = common.transfer(base[..., i], predictions['free-focal'][..., i],
                                              predictions[rule['mode']][..., i], rule['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(result, open_ledger(ledger, data))
    report = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, result, data.val),
              'paired': paired(data, base, result), 'focal_prior': focal, 'ledger_sha256': sha256(ledger),
              'training_lock_sha256': sha256(lock_file), 'insufficient_foreground': int((arrays[..., 8] == 0).sum()),
              'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(output / 'results.json', report)
    print(f"Locked camera composite {report['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--batch', type=int, default=16)
    run(p.parse_args())
