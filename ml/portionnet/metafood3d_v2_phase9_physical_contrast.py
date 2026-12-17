"""Train one-image neural portion heads with raster- and geometry-specific contrast targets."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_phase8_additivity as additivity
from . import metafood3d_v2_phase8_physical_half as measured
from . import metafood3d_v2_phase8_resize as resize
from . import metafood3d_v2_phase8_resize_features as transform
from . import metafood3d_v2_moge3_mesh_pairs as mesh
from . import metafood3d_v2_seed7_moge_capacity as original
from . import metafood3d_v2_seed7_paired_rgb_features as render_rgb
from .common import atomic_checkpoint, atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase9-physical-contrast-v1')
ARMS = {'original-only': (0., 0.), 'digital-invariance': (.5, 0.),
        'physical-ratio': (0., .5), 'joint': (.5, .5)}
SEED = 7
EPOCHS, BATCH, VIEWS_PER_EPOCH = 38, 196, 4
MID = 1


class PortionHead(nn.Module):
    """A small trained absolute readout with a separately parameterized shape residual."""

    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(1024, 64), nn.GELU(), nn.Dropout(.08), nn.Linear(64, 2))
        self.silhouette = nn.Sequential(nn.Linear(4, 24), nn.GELU(), nn.Linear(24, 2))

    def forward(self, x):
        return self.visual(x[..., :1024]) + self.silhouette(x[..., 1024:])


def merge(visual, outline):
    return np.concatenate((visual, outline), axis=-1).astype(np.float32, copy=False)


def load(data):
    images, outline, dino_sha = original.rgb_inputs(data)
    source = outline[..., [0, 2, 1, 3]]
    real = merge(images[1], source)
    bank, _, digital_stamp = resize.cache(data, resize.OUTPUT, 'train')
    slots = transform.index(data, 'train')[1]
    match = data.train[:, None], slots
    np.testing.assert_allclose(bank['full'][0], images[1][match], atol=1.e-5, rtol=0.)
    # Both archives independently compute log pixel area, width, height and fill.
    np.testing.assert_allclose(bank['outline'][0], source[match], atol=1.e-5, rtol=0.)
    digital = merge(bank['full'], bank['outline']).transpose(1, 0, 2, 3).copy()
    items, manifest, _ = mesh.checked_items(data)
    scales, identities = np.array(manifest['linear_scales']), np.array([r[0] for r in items])
    if not np.isclose(scales[MID], 1.) or len(scales) != 3:
        raise ValueError('A triplet centered at the fixed-size original render is required.')
    summary = read_json(render_rgb.OUTPUT / 'summary.json')
    file = render_rgb.OUTPUT / 'paired-rgb.npz'
    spec_path = render_rgb.OUTPUT / 'protocol.json'
    spec = read_json(spec_path)
    if (summary['sha256'] != sha256(file) or summary['protocol_sha256'] != sha256(spec_path)
            or spec['original_embeddings_sha256'] != dino_sha or spec['render_sha256'] != [x[2] for x in items]
            or spec['test_evaluations'] or spec['original_development_images_consumed']):
        raise ValueError('Paired mesh feature cache and signed render inputs must be identical.')
    with np.load(file, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], identities)
        np.testing.assert_allclose(archive['scales'], scales, atol=1.e-7, rtol=0.)
        physical_full = archive['full']
    outline_rows = []
    for _, path, _ in items:
        with np.load(path, allow_pickle=False) as cache:
            scene = cache['rgb']
        rgb = torch.from_numpy(scene.copy()).reshape(-1, *scene.shape[-3:]).permute(0, 3, 1, 2).float().div_(255)
        _, silhouette = transform.silhouette(rgb)
        outline_rows.append(silhouette.numpy().reshape(*scene.shape[:2], -1))
    physical = merge(physical_full, np.asarray(outline_rows))
    owners, _, _, _, pair_cache, _, pair_stamp = measured.assets(data)
    pairs = merge(pair_cache['full'], pair_cache['outline'][..., [0, 2, 1, 3]])
    receipts = {'dino_sha256': dino_sha, 'outline_sha256': sha256(original.FOREGROUND),
                'digital_sha256': digital_stamp['sha256'], 'physical_sha256': summary['sha256'],
                'paired_sha256': pair_stamp['archive_sha256']}
    return real, digital, physical, pairs, identities, owners, scales, receipts


def flex_samples(values, draws):
    objects, angles, variation = draws
    return torch.cat((values[objects, 0, angles], values[objects, variation, angles]))


def train_head(real, target, digital, physical, scales, arm):
    x = torch.from_numpy(real)
    center = x.mean((0, 1))
    scale = x.flatten(0, 1).std(0).clamp_min(.03)
    # Both altered-image banks use only moments estimated from original fitting images.
    normalize = lambda value: ((torch.from_numpy(value) - center) / scale).clamp(-5., 5.)
    x, raster, geometry = normalize(real), normalize(digital), normalize(physical)
    y = torch.from_numpy(np.log(target).astype(np.float32))
    label_center = y.mean(0)
    y -= label_center
    denominator = torch.from_numpy(target.mean(0).astype(np.float32))
    physical_difference = torch.from_numpy(3. * np.log(scales).astype(np.float32))
    torch.manual_seed(SEED)
    random = np.random.default_rng(SEED)
    model = PortionHead()
    optimizer = torch.optim.AdamW(model.parameters(), .0018, weight_decay=.04)
    for epoch in range(EPOCHS):
        positions = random.permutation(np.repeat(np.arange(len(x)), VIEWS_PER_EPOCH))
        views = random.integers(x.shape[1], size=len(positions))
        for start in range(0, len(positions), BATCH):
            batch = positions[start:start+BATCH], views[start:start+BATCH]
            pred = model(x[batch])
            label = y[batch[0]]
            abs_pred = (pred + label_center).clamp(-4., 8.5).exp() / denominator
            abs_ref = (label + label_center).exp() / denominator
            loss = F.smooth_l1_loss(pred, label, beta=.25) + .20 * F.l1_loss(abs_pred, abs_ref)
            k = len(pred) // 2
            raster_draw = (random.integers(len(raster), size=k), random.integers(raster.shape[2], size=k),
                           random.integers(1, raster.shape[1], size=k))
            shape_objects = random.integers(len(geometry), size=k)
            shape_angles = random.integers(geometry.shape[2], size=k)
            shape_sides = random.choice((0, 2), size=k)
            # Compute same-image contrast in eval mode so dropout cannot mimic raster drift.
            model.eval()
            if arm[0]:
                unchanged, changed = model(flex_samples(raster, raster_draw)).chunk(2)
                delta = changed - unchanged
                loss += arm[0] * F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=.15)
            if arm[1]:
                mesh_rows = torch.cat((geometry[shape_objects, MID, shape_angles], geometry[shape_objects, shape_sides, shape_angles]))
                fixed, grown = model(mesh_rows).chunk(2)
                ratio = physical_difference[shape_sides, None].expand(-1, 2)
                loss += arm[1] * F.smooth_l1_loss(grown - fixed, ratio, beta=.15)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch == 25:
            optimizer.param_groups[0]['lr'] *= .35
    return {'weights': model.state_dict(), 'center': center, 'scale': scale, 'label_center': label_center}


@torch.inference_mode()
def forecast(state, images):
    model = PortionHead().eval()
    model.load_state_dict(state['weights'])
    values = torch.from_numpy(images)
    values = ((values - state['center']) / state['scale']).clamp(-5., 5.)
    return (model(values) + state['label_center']).clamp(-4., 9.3).exp().numpy().astype(np.float64)


def mesh_scores(values, scales):
    ratio = values / values[:, MID:MID+1]
    gold = scales[None, :, None, None] ** 3
    return {'median_ratio_by_scale_ml_kcal': np.median(ratio, (0, 2)).tolist(),
            'ratio_mae_pp_by_scale_ml_kcal': (np.abs(ratio - gold).mean((0, 2)) * 100.).tolist()}


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    real, digital, physical, pairs, identities, owners, scales, receipts = load(data)
    lock_path = OUTPUT / 'training-lock.json'
    checkpoints = OUTPUT / 'full-original-model-states.pt'
    plan = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'inputs': receipts, 'arms': {k: list(v) for k, v in ARMS.items()},
            'epochs': EPOCHS, 'random_seed': SEED, 'training_view_samples_per_epoch': VIEWS_PER_EPOCH,
            'physical_linear_scales': scales.tolist(), 'images_per_prediction': 1, 'test_evaluations': 0}
    normalizer = data.targets[data.train].astype(float).mean(0)
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        shape = (len(data.train), *real.shape[1:2], 2)
        original_panel = {key: np.full(shape, np.nan) for key in ARMS}
        digital_panel = {key: np.full((*digital.shape[:-1], 2), np.nan) for key in ARMS}
        physical_panel = {key: np.full((*physical.shape[:-1], 2), np.nan) for key in ARMS}
        pair_panel = {key: np.full((*pairs.shape[:-1], 2), np.nan) for key in ARMS}
        partitions = additivity.object_folds(data, owners)
        for i, (fit, query, _, pair_held) in enumerate(partitions, 1):
            a, b = (np.searchsorted(data.train, x) for x in (fit, query))
            src = np.isin(identities, fit)
            held = np.isin(identities, query)
            for name, arm in ARMS.items():
                state = train_head(real[fit], data.targets[fit], digital[a], physical[src], scales, arm)
                original_panel[name][b] = forecast(state, real[query])
                digital_panel[name][b] = forecast(state, digital[b])
                physical_panel[name][held] = forecast(state, physical[held])
                pair_panel[name][pair_held] = forecast(state, pairs[pair_held])
                print(f'{name}: completed grouped fold {i}/5.', flush=True)
        if not all(np.isfinite(x).all() for panel in (original_panel, digital_panel, physical_panel, pair_panel) for x in panel.values()):
            raise ValueError('Original, digital, physical, and removal tests must each cover every held view.')
        pair_gold = additivity.pair_targets(data, owners)
        y = data.targets[data.train].astype(float)
        oof = {arm: {'original': metrics(data, original_panel[arm], data.train),
                     'digital': resize.comparison(digital_panel[arm].transpose(1, 0, 2, 3), y, normalizer),
                     'physical': mesh_scores(physical_panel[arm], scales), 'measured_removal': additivity.score_panels(pair_panel[arm], pair_gold)}
               for arm in ARMS}
        OUTPUT.mkdir(parents=True, exist_ok=True)
        out = OUTPUT / 'training-oof.npz'
        np.savez(out, fit_dataset_ids=data.train, physical_ids=identities, measured_parents=owners,
                 **{f'{name}-{arm}': vals for name, panel in (('real', original_panel), ('digital', digital_panel),
                    ('physical', physical_panel), ('pairs', pair_panel)) for arm, vals in panel.items()})
        full = {name: train_head(real[data.train], data.targets[data.train], digital, physical, scales, arm) for name, arm in ARMS.items()}
        atomic_checkpoint(checkpoints, full)
        atomic_json(lock_path, {**plan, 'training_oof_sha256': sha256(out), 'full_models_sha256': sha256(checkpoints),
                                'four_way_training_fold_scores': oof, 'fit_folds': [x[0].tolist() for x in partitions],
                                'development_evaluations': 0})
        print({k: (v['original']['selection_score'], v['digital']['average_zoom_drift_pp'],
                    v['physical']['median_ratio_by_scale_ml_kcal']) for k, v in oof.items()}, flush=True)
        return
    lock = read_json(lock_path)
    if any(lock[k] != v for k, v in plan.items()) or lock['full_models_sha256'] != sha256(checkpoints):
        raise ValueError('Development must use exactly the locked fitted models.')
    full = torch.load(checkpoints, map_location='cpu', weights_only=True)
    new, _, evidence = resize.cache(data, resize.OUTPUT, 'dev')
    edited = merge(new['full'], new['outline'])
    y = data.targets[data.val].astype(float)
    ledgers = {}
    for name, state in full.items():
        path = OUTPUT / f'{name}-predictions.csv'
        if path.exists():
            raise FileExistsError(path)
        direct = forecast(state, real[data.val])
        panels = forecast(state, edited)
        np.testing.assert_allclose(panels[0], direct, rtol=2.e-6, atol=1.e-5)
        save_predictions(path, data, direct, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), direct)
        ledgers[name] = {'ordinary_development': metrics(data, direct, data.val),
                         'digital_development': resize.comparison(panels, y, normalizer), 'ledger_sha256': sha256(path),
                         'paired_vs_original_head': paired(data, forecast(full['original-only'], real[data.val]), direct)}
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock_path), 'development_features_sha256': evidence['sha256'],
                                         'variants': ledgers, 'development_evaluations': 1, 'test_evaluations': 0})
    print({k: (v['ordinary_development']['selection_score'], v['digital_development']['average_zoom_drift_pp']) for k, v in ledgers.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
