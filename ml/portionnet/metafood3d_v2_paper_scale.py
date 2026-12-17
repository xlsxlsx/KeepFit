"""Isolate the value of native 3D scale in a matched single-RGB student."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_moge3_mesh_pairs as meshes
from . import metafood3d_v2_phase8_resize as resize
from . import metafood3d_v2_phase8_resize_features as raster
from . import metafood3d_v2_phase9_physical_contrast as contrast
from . import metafood3d_v2_seed7_moge_capacity as original
from . import metafood3d_v2_seed7_paired_rgb_features as render_rgb
from .common import atomic_checkpoint, atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-deep-scale-v1')
ARMS = {
    'rgb-only': (0., 0., False),
    'shape-only': (.15, 0., False),
    'scale-only': (0., .15, False),
    'shape-native': (.15, .15, False),
    'shape-shuffled-scale': (.15, .15, True),
}
SEEDS = (7, 13, 2023)
EPOCHS = 30
PAIR_RATIO = 1.35


class ScaleStudent(nn.Module):
    def __init__(self, shape_width):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(1024, 96), nn.GELU())
        self.silhouette = nn.Sequential(nn.Linear(4, 24), nn.GELU())
        self.shared = nn.Sequential(nn.Linear(120, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(.08))
        self.quantity = nn.Linear(64, 2)
        self.shape = nn.Linear(64, shape_width)
        self.scale = nn.Linear(64, 1)

    def forward(self, values):
        shared = self.shared(torch.cat((self.visual(values[..., :1024]), self.silhouette(values[..., 1024:])), -1))
        return self.quantity(shared), self.shape(shared), self.scale(shared)


def training_geometry(data):
    cache = data.root / 'geometry.npz'
    digest = sha256(cache)
    if read_json(data.root / 'dataset.json')['cache_sha256'][cache.name] != digest:
        raise ValueError('Prepared 3D cache changed.')
    indexes = data.view_indices[data.train, 0] // VIEWS
    with np.load(cache, allow_pickle=False) as package:
        points = package['points'][indexes]
        extents = package['extents'][indexes]
    logs = np.log(np.sort(extents, axis=1))
    log_scale = logs.mean(1, keepdims=True)
    ratios = logs - log_scale
    covariance = points.transpose(0, 2, 1) @ points / points.shape[1]
    eigen = np.log(np.linalg.eigvalsh(covariance).clip(1.e-8))
    eigen -= eigen.mean(1, keepdims=True)
    radial = np.quantile(np.linalg.norm(points, axis=2), [.15, .35, .55, .75, .95], axis=1).T
    shape = np.column_stack((ratios, eigen, radial)).astype(np.float32)
    if not np.isfinite(shape).all() or not np.isfinite(log_scale).all():
        raise ValueError('Expected finite scale-invariant shape and native dimension supervision.')
    return shape, log_scale, digest


def bookends(data, subset):
    pairs = []
    for label in np.unique(data.classes[subset]):
        storage = subset[data.classes[subset] == label]
        by_volume = storage[np.argsort(data.targets[storage, 0], kind='stable')]
        for small, big in zip(by_volume[:len(storage)//2], by_volume[::-1][:len(storage)//2], strict=True):
            if data.targets[big, 0] >= PAIR_RATIO * data.targets[small, 0] and data.targets[small, 0] > 0:
                pairs.append((int(small), int(big)))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def revised_folds(data, pairs):
    assignment = np.full(len(data.objects), -1, dtype=int)
    for i, (_, held) in enumerate(data.folds(SEEDS[0])):
        assignment[held] = i
    assignment[pairs[:, 1]] = assignment[pairs[:, 0]]
    for i in range(5):
        yield data.train[assignment[data.train] != i], data.train[assignment[data.train] == i]


def shuffled_native(classes, scale, seed):
    values = scale.copy()
    rng = np.random.default_rng(seed + 823)
    for label in np.unique(classes):
        group = rng.permutation(np.flatnonzero(classes == label))
        values[group] = scale[np.roll(group, 1)]
    return values


def normalized(values):
    return (values - values.mean(0)) / values.std(0).clamp_min(1.e-4)


def train(real, target, shape_target, scale_target, classes, seed, arm, device):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x = torch.as_tensor(real, device=device)
    center = x.mean((0, 1))
    spread = x.flatten(0, 1).std(0).clamp_min(.03)
    x = ((x - center) / spread).clamp(-5., 5.)
    y = torch.as_tensor(target, device=device)
    log_y = y.log1p()
    log_center = log_y.mean(0)
    means = y.mean(0)
    s = normalized(torch.as_tensor(shape_target, device=device))
    mw, sw, shuffle = arm
    ruler = shuffled_native(classes, scale_target, seed) if shuffle else scale_target
    length = normalized(torch.as_tensor(ruler, device=device))
    model = ScaleStudent(s.shape[-1]).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0016, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=2.e-4)
    for epoch in range(EPOCHS):
        owners = rng.permutation(np.repeat(np.arange(len(x)), 4))
        views = rng.integers(VIEWS, size=len(owners))
        for offset in range(0, len(owners), 196):
            a = torch.as_tensor(owners[offset:offset+196], device=device)
            b = torch.as_tensor(views[offset:offset+196], device=device)
            quantity, shape, scale = model(x[a, b])
            quantity += log_center
            physical = quantity.clamp(0., 9.3).expm1()
            loss = (F.smooth_l1_loss(quantity, log_y[a], beta=.25)
                    + .20 * F.l1_loss(physical / means, y[a] / means)
                    + mw * F.smooth_l1_loss(shape, s[a], beta=.4)
                    + sw * F.smooth_l1_loss(scale, length[a], beta=.4))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    return {'weights': {key: value.cpu() for key, value in model.state_dict().items()}, 'center': center.cpu(),
            'spread': spread.cpu(), 'log_center': log_center.cpu(), 'shape_width': s.shape[-1]}


@torch.inference_mode()
def forecast(state, values):
    model = ScaleStudent(state['shape_width']).eval()
    model.load_state_dict(state['weights'])
    x = torch.from_numpy(np.ascontiguousarray(values))
    x = ((x - state['center']) / state['spread']).clamp(-5., 5.)
    return (model(x)[0] + state['log_center']).clamp(0., 9.3).expm1().numpy().astype(np.float64)


def render_inputs(data, dino_digest):
    items, manifest, provenance = meshes.checked_items(data)
    owners = np.array([r[0] for r in items])
    scales = np.asarray(manifest['linear_scales'])
    bank = render_rgb.OUTPUT / 'paired-rgb.npz'
    summary = read_json(render_rgb.OUTPUT / 'summary.json')
    protocol_path = render_rgb.OUTPUT / 'protocol.json'
    protocol = read_json(protocol_path)
    if (summary['sha256'] != sha256(bank) or summary['protocol_sha256'] != sha256(protocol_path)
            or protocol['original_embeddings_sha256'] != dino_digest or protocol['render_sha256'] != [x[2] for x in items]
            or protocol['test_evaluations'] or protocol['original_development_images_consumed']):
        raise ValueError('Auxiliary renders differ from the signed embedding source.')
    with np.load(bank, allow_pickle=False) as package:
        np.testing.assert_array_equal(package['ids'], owners)
        np.testing.assert_allclose(package['scales'], scales, atol=1.e-7, rtol=0.)
        values = package['full']
    outlines = []
    for _, path, _ in items:
        with np.load(path, allow_pickle=False) as cache:
            scene = cache['rgb']
        x = torch.from_numpy(scene).reshape(-1, *scene.shape[-3:]).permute(0, 3, 1, 2).float().div_(255)
        counts = raster.silhouette(x)[1].numpy().reshape(*scene.shape[:2], 4)
        outlines.append(counts)
    return owners, scales, contrast.merge(values, np.asarray(outlines)), {**provenance, 'feature_sha256': summary['sha256']}


def pair_scores(data, p, subset, pairs):
    if not len(pairs):
        return {'pairs': 0}
    mapping = np.full(len(data.objects), -1, dtype=int)
    mapping[subset] = np.arange(len(subset))
    indexes = mapping[pairs]
    if np.any(indexes < 0):
        raise ValueError('Missing within-category held pair.')
    small, big = p[indexes].transpose(1, 0, 2, 3)
    truth = data.targets[pairs].astype(np.float64)
    fraction = big / (big + small).clip(.01)
    expected = truth[:, 1] / truth.sum(1).clip(.01)
    d = np.abs(fraction - expected[:, None]).mean((0, 1)) * 100
    return {'pairs': len(pairs), 'volume_order_pct': float(100 * ((big[..., 0] > small[..., 0]).mean())),
            'truth_median_volume_ratio': float(np.median(truth[:, 1, 0] / truth[:, 0, 0])),
            'predicted_median_volume_ratio': float(np.median(big[..., 0] / small[..., 0].clip(.01))),
            'volume_energy_fraction_mae_pp': d.tolist()}


def strata(data, p, fit, held):
    actual = data.targets[held, 0]
    limit = {label: data.targets[fit[data.classes[fit] == label], 0].max() for label in np.unique(data.classes[fit])}
    ranges = np.array([limit.get(c, np.nan) for c in data.classes[held]])
    return np.column_stack((np.isfinite(ranges) & (actual > ranges), actual >= np.quantile(data.targets[fit, 0], .75),
                            np.isfinite(ranges) & (actual <= ranges)))


def stratified(data, p, held, bins):
    output = {}
    for name, flag in zip(('over_class_maximum', 'top_training_quartile_volume', 'at_or_under_class_maximum'), bins.T, strict=True):
        if flag.any():
            error = p[flag] - data.targets[held[flag], None, :]
            output[name] = {'objects': int(flag.sum()), 'mae_ml_kcal': np.abs(error).mean((0, 1)).tolist(),
                            'bias_ml_kcal': error.mean((0, 1)).tolist()}
    return output


def run(args):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    data = Development.load(PREPARED)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    dino, outline, dino_digest = original.rgb_inputs(data)
    images = contrast.merge(dino[1], outline[..., [0, 2, 1, 3]])
    del dino, outline
    shape, scale, geometry_digest = training_geometry(data)
    train_resize, _, resize_proof = resize.cache(data, resize.OUTPUT, 'train')
    resized = contrast.merge(train_resize['full'], train_resize['outline'])
    train_slots = raster.index(data, 'train')[1]
    np.testing.assert_allclose(resized[0], images[data.train[:, None], train_slots], atol=1.e-5, rtol=0.)
    del train_resize
    owners, scales, renders, render_proof = render_inputs(data, dino_digest)
    normalizer = data.targets[data.train].astype(float).mean(0)
    original_oof = {arm: np.full((len(data.train), VIEWS, 2), np.nan) for arm in ARMS}
    resize_oof = {arm: np.full((*resized.shape[:-1], 2), np.nan) for arm in ARMS}
    render_oof = {arm: np.full((*renders.shape[:-1], 2), np.nan) for arm in ARMS}
    real_pairs = bookends(data, data.train)
    bins = np.zeros((len(data.train), 3), dtype=bool)
    splits = list(revised_folds(data, real_pairs))
    for fold, (fit, held) in enumerate(splits, 1):
        f, h = (np.searchsorted(data.train, part) for part in (fit, held))
        render_held = np.isin(owners, held)
        if np.intersect1d(fit, held).size or np.any(np.isin(real_pairs[:, 0], held) != np.isin(real_pairs[:, 1], held)):
            raise ValueError('Real paired objects may not be separated across a fold.')
        bins[h] = strata(data, images, fit, held)
        for key, arm in ARMS.items():
            state = train(images[fit], data.targets[fit], shape[f], scale[f], data.classes[fit], SEEDS[0], arm, device)
            original_oof[key][h] = forecast(state, images[held])
            resize_oof[key][:, h] = forecast(state, resized[:, h])
            if render_held.any():
                render_oof[key][render_held] = forecast(state, renders[render_held])
            print(f'Grouped fold {fold}/5 {key} completed.', flush=True)
    if not all(np.isfinite(x).all() for panels in (original_oof, resize_oof, render_oof) for x in panels.values()):
        raise ValueError('Every training object, augmented view and changed-mesh view needs a held forecast.')
    check = output / 'training-oof.npz'
    np.savez_compressed(check, fit_dataset_ids=data.train, fixed_camera_mesh_ids=owners, real_pairs=real_pairs,
                        **{f'{name}-{key}': vals for name, panel in (('original', original_oof), ('resized', resize_oof),
                                                                   ('render', render_oof)) for key, vals in panel.items()})
    oof = {arm: {'ordinary': metrics(data, original_oof[arm], data.train),
                 'digital': resize.comparison(resize_oof[arm], data.targets[data.train], normalizer),
                 'camera_fixed_geometry': contrast.mesh_scores(render_oof[arm], scales),
                 'same_class_observed_pairs': pair_scores(data, original_oof[arm], data.train, real_pairs),
                 'tail': stratified(data, original_oof[arm], data.train, bins)} for arm in ARMS}
    checkpoint = output / 'full-original-model-states.pt'
    full = {key: [] for key in ARMS}
    for seed in SEEDS:
        for key, arm in ARMS.items():
            full[key].append(train(images[data.train], data.targets[data.train], shape, scale, data.classes[data.train], seed, arm, device))
            print(f'Full train seed {seed} {key} completed.', flush=True)
    atomic_checkpoint(checkpoint, full)
    lock = output / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'original_rgb_sha256': dino_digest,
                       'shape_scale_sha256': geometry_digest, 'training_resize_sha256': resize_proof['sha256'],
                       'render_proof': render_proof, 'oof_sha256': sha256(check), 'full_models_sha256': sha256(checkpoint),
                       'arms': ARMS, 'seeds': SEEDS, 'epochs': EPOCHS, 'pair_min_volume_ratio': PAIR_RATIO,
                       'fit_folds': [fit.tolist() for fit, _ in splits], 'training_only': oof,
                       'train_objects': len(data.train), 'fixed_camera_mesh_objects': len(owners),
                       'fixed_camera_linear_scales': scales.tolist(), 'views_per_inference': 1, 'test_evaluations': 0})
    print('Training locked. Beginning fixed development scoring.', flush=True)
    dev_resize, _, dev_proof = resize.cache(data, resize.OUTPUT, 'dev')
    transformations = contrast.merge(dev_resize['full'], dev_resize['outline'])
    np.testing.assert_allclose(transformations[0], images[data.val], atol=1.e-5, rtol=0.)
    dev_pairs = bookends(data, data.val)
    dev_bins = strata(data, images, data.train, data.val)
    dev_y = data.targets[data.val]
    forecasts = {arm: np.stack([forecast(model, transformations) for model in models]) for arm, models in full.items()}
    baseline = forecasts['rgb-only'].mean(0)[0]
    results = {}
    for arm, prediction in forecasts.items():
        digital = prediction.mean(0)
        direct = digital[0].copy()
        ledger = output / f'{arm}-predictions.csv'
        save_predictions(ledger, data, direct, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), direct)
        arm_result = {'seed_metrics': {seed: metrics(data, row[0], data.val) for seed, row in zip(SEEDS, prediction, strict=True)},
                      'ensemble': metrics(data, direct, data.val), 'tail': stratified(data, direct, data.val, dev_bins),
                      'same_class_observed_pairs': pair_scores(data, direct, data.val, dev_pairs),
                      'digital': resize.comparison(digital, dev_y, normalizer), 'ledger_sha256': sha256(ledger),
                      'paired_vs_rgb_only': paired(data, baseline, direct)}
        results[arm] = arm_result
    np.savez_compressed(output / 'fixed-development.npz', development_ids=data.val, real_pairs=dev_pairs, **forecasts)
    atomic_json(output / 'results.json', {'training_lock_sha256': sha256(lock), 'dev_resize_sha256': dev_proof['sha256'],
                                        'prediction_archive_sha256': sha256(output / 'fixed-development.npz'),
                                        'development_evaluations': 1, 'test_evaluations': 0, 'variants': results,
                                        'paired_shape_native_vs_shape_only': paired(data, forecasts['shape-only'].mean(0)[0],
                                                                                    forecasts['shape-native'].mean(0)[0]),
                                        'paired_shape_native_vs_shuffled': paired(data, forecasts['shape-shuffled-scale'].mean(0)[0],
                                                                                  forecasts['shape-native'].mean(0)[0])})
    print({arm: [record['ensemble'][k] for k in ('volume_mae_ml', 'energy_mae_kcal', 'selection_score')]
           for arm, record in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
