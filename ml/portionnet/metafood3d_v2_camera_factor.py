"""Learn separate changes in apparent size and actual volume on same-render controls."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_phase8_resize as readout
from . import metafood3d_v2_phase8_resize_canonical as canonical
from . import metafood3d_v2_phase8_resize_features as raw
from . import metafood3d_v2_paper_scale_transfer as phase6
from .common import atomic_checkpoint, atomic_json, read_json, sha256
from .metafood3d_v2_camera_factor_data import NAMES, OUTPUT
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


SEEDS = (7, 13, 2023)
EPOCHS = 30
ARMS = {'original': (False, False, False), 'paired-direct': (True, False, False),
        'paired-auxiliary-camera': (True, True, False), 'paired-factorized-camera': (True, True, True)}
ZOOM_VIEWS = (0, 3, 4)


class SizeModel(nn.Module):
    def __init__(self, factorized):
        super().__init__()
        self.factorized = factorized
        self.content = nn.Sequential(nn.Linear(1024, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.08))
        self.appearance = nn.Sequential(nn.Linear(1028, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.08))
        self.default = nn.Linear(96, 2)
        self.join = nn.Sequential(nn.Linear(192, 64), nn.GELU())
        self.correction = nn.Linear(64, 2)
        self.camera = nn.Linear(64, 1)

    def forward(self, values, area):
        visual = torch.cat((values[..., :1024], values[..., 2048:]), dim=-1)
        content, appearance = self.content(values[..., 1024:2048]), self.appearance(visual)
        fused = self.join(torch.cat((content, appearance), dim=-1))
        camera = self.camera(fused)[..., 0]
        center = self.default(content)
        shift = self.correction(fused)
        if self.factorized:
            return torch.stack((center[..., 0] + 1.5 * (area - camera), center[..., 1] + shift[..., 1]), -1), camera
        return center + shift, camera


def image_banks(data, split):
    rgb, zoom, raw_proof = readout.cache(data, raw.OUTPUT, split)
    crop, crop_proof = canonical.load(data, split)
    keep = list(ZOOM_VIEWS)
    x = np.concatenate((rgb['full'][keep], crop[keep], rgb['outline'][keep]), -1).transpose(1, 0, 2, 3).copy()
    return x, zoom[keep].transpose(1, 0, 2).copy(), {'raw_sha256': raw_proof['sha256'], 'crop_sha256': crop_proof['sha256']}


def synthetic_banks(data):
    path = OUTPUT / 'same-render-features.npz'
    proof = read_json(path.with_suffix('.json'))
    if (proof['dataset'] != data.fingerprint or proof['sha256'] != sha256(path)
            or proof['transforms'] != list(NAMES) or proof['test_evaluations']):
        raise ValueError('The reviewed mesh controls or ordered feature score changed.')
    with np.load(path, allow_pickle=False) as store:
        ids, scales, bank, error = (store[key] for key in ('ids', 'scales', 'features', 'match_error'))
    if not np.isin(ids, data.train).all() or len(ids) != len(np.unique(ids)):
        raise ValueError('Only unique training specimens may provide paired texture controls.')
    return ids, scales, bank, error < .02, proof['sha256']


def fit_model(photos, photo_zoom, truth, renderer, good_pairs, object_volumes, scales, seed, arm):
    torch.manual_seed(seed)
    main_random = np.random.default_rng(seed)
    pair_random = np.random.default_rng(seed + 104)
    main = torch.from_numpy(photos)
    train = main[:, 0]
    center = train.mean((0, 1))
    spread = train.flatten(0, 1).std(0, unbiased=False).clamp_min(.035)
    a0 = center[2048].clone()

    def normalize(raw_inputs):
        return ((raw_inputs - center) / spread).clamp(-5., 5.), raw_inputs[..., 2048] - a0

    x, xa = normalize(main)
    ref, ra = normalize(torch.from_numpy(renderer))
    observed_area_change = torch.from_numpy(photo_zoom[:, 1:].copy()).log() * 2.
    real_scale = torch.from_numpy(scales[[0, 2]])
    volumes = torch.from_numpy(object_volumes)
    wanted = (volumes[:, None] * real_scale[None] ** 3).log1p() - volumes[:, None].log1p()
    shape_goal = torch.from_numpy(renderer[..., 2048])
    nuisance_goal = shape_goal[:, 3:5] - shape_goal[:, :1]
    y = torch.from_numpy(truth)
    y_log, means = y.log1p(), y.mean(0)
    bias = y_log.mean(0)
    use_pairs, use_camera, factorized = arm
    model = SizeModel(factorized)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=.04)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.0002)
    good = np.argwhere(good_pairs)
    if not len(good):
        raise ValueError('No matched-occupancy physical and digital training pair.')

    for _ in range(EPOCHS):
        order = main_random.permutation(np.repeat(np.arange(len(photos)), 4))
        slots = main_random.integers(photos.shape[2], size=len(order))
        model.train()
        for offset in range(0, len(order), 160):
            ids, views = order[offset:offset + 160], slots[offset:offset + 160]
            log, _ = model(x[ids, 0, views], xa[ids, 0, views])
            log = log + bias
            physical = log.clamp(0., 9.3).expm1()
            loss = F.smooth_l1_loss(log, y_log[ids], beta=.25) + .20 * F.l1_loss(physical / means, y[ids] / means)
            if use_pairs:
                model.eval()
                k = len(ids) // 2
                owner, side, angle = good[pair_random.integers(len(good), size=k)].T
                matched = np.concatenate((np.zeros(k, dtype=int), side + 1, side + 3))
                repeats, angles = np.tile(owner, 3), np.tile(angle, 3)
                pred, nuisance = model(ref[repeats, matched, angles], ra[repeats, matched, angles])
                base, portion, edited = pred[:, 0].chunk(3)
                target = wanted[owner, side]
                loss = loss + .20 * F.smooth_l1_loss(portion - base, target, beta=.2)
                loss = loss + .08 * F.smooth_l1_loss(edited, base, beta=.2)
                loss = loss + .12 * F.smooth_l1_loss(portion - edited, target, beta=.2)
                q = pair_random.integers(len(photos), size=k)
                z = pair_random.integers(photos.shape[2], size=k)
                variant = pair_random.integers(photos.shape[1] - 1, size=k)
                changed, changed_camera = model(x[q, variant + 1, z], xa[q, variant + 1, z])
                unchanged, unchanged_camera = model(x[q, 0, z], xa[q, 0, z])
                loss = loss + .15 * F.smooth_l1_loss(changed, unchanged, beta=.2)
                if use_camera:
                    raw_camera, portion_camera, edited_camera = nuisance.chunk(3)
                    loss = loss + .12 * F.smooth_l1_loss(portion_camera, raw_camera, beta=.1)
                    loss = loss + .12 * F.smooth_l1_loss(edited_camera - raw_camera, nuisance_goal[owner, side, angle], beta=.1)
                    loss = loss + .12 * F.smooth_l1_loss(changed_camera - unchanged_camera, observed_area_change[q, variant, z], beta=.1)
                model.train()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        decay.step()
    return {'weights': model.state_dict(), 'center': center, 'spread': spread, 'bias': bias, 'factorized': factorized}


@torch.inference_mode()
def predict(state, values):
    model = SizeModel(state['factorized']).eval()
    model.load_state_dict(state['weights'])
    out = []
    leading = values.shape[:-1]
    for chunk in torch.from_numpy(np.ascontiguousarray(values)).reshape(-1, values.shape[-1]).split(1024):
        x = ((chunk - state['center']) / state['spread']).clamp(-5., 5.)
        area = chunk[:, 2048] - state['center'][2048]
        pred, _ = model(x, area)
        out.append((pred + state['bias']).clamp(0., 9.3).expm1().numpy())
    return np.concatenate(out).reshape(*leading, 2).astype(np.float64)


def mesh_effects(values, scales, matches):
    original = values[:, :1, :, 0]
    physical, digital = values[:, 1:3, :, 0], values[:, 3:5, :, 0]
    progress = np.divide(physical, original, where=(original > 0), out=np.full_like(physical, np.nan))
    expected = scales[[0, 2]] ** 3
    compatible = matches & np.isfinite(progress)
    direction = (physical - digital) * np.array([-1, 1])[None, :, None]
    accuracy = (direction > 0.) + .5 * (direction == 0.)
    return {'pairs': int(matches.sum()), 'finite_ratio_pairs': int(compatible.sum()),
            'area_matched_size_order_pct': float(100 * accuracy[matches].mean()),
            'digital_drift_ml': float(np.abs(digital - original)[matches].mean()),
            'physical_ratio_mae_pp': float(100 * np.abs(progress - expected[None, :, None])[compatible].mean()),
            'physical_ratio_pct': [float(100 * np.median(progress[:, i][compatible[:, i]])) for i in (0, 1)]}


def scores(data, values, query):
    values = values.transpose(1, 0, 2, 3)
    truth = data.targets[query].astype(np.float64)
    estimates = values[0]
    marker = data.targets[data.train, 0]
    result = {'ordinary': metrics(data, estimates, query),
              'digital_zoom_drift_ml_kcal': np.abs(values[1:] - values[:1]).mean((0, 1, 2)).tolist(),
              'combined_zoom_mae_ml_kcal': np.abs(values[1:] - truth[None, :, None]).mean((0, 1, 2)).tolist(),
              'top_quartile_volume_mae': float(np.abs(estimates[truth[:, 0] >= np.quantile(marker, .75), :, 0]
                                    - truth[truth[:, 0] >= np.quantile(marker, .75), None, 0]).mean())}
    return result


def run():
    torch.set_num_threads(3)
    data = Development.load(PREPARED)
    work, zoom, inputs = image_banks(data, 'train')
    owners, scales, bank, good, digest = synthetic_banks(data)
    folds = data.folds(SEEDS[0])
    shape = (*work.shape[:-1], 2)
    original = {arm: np.full(shape, np.nan) for arm in ARMS}
    physical = {arm: np.full((*bank.shape[:-1], 2), np.nan) for arm in ARMS}

    def fit(ids, seed, arm):
        real_idx = np.searchsorted(data.train, ids)
        render_idx = np.isin(owners, ids)
        if np.intersect1d(ids, data.val).size or not np.isin(ids, data.train).all():
            raise ValueError('Only fit-fold training objects may provide real or rendered inputs.')
        return fit_model(work[real_idx], zoom[real_idx], data.targets[ids], bank[render_idx], good[render_idx],
                         data.targets[owners[render_idx], 0], scales, seed, ARMS[arm])

    for fold, (known, held) in enumerate(folds, 1):
        h = np.searchsorted(data.train, held)
        j = np.isin(owners, held)
        for arm in ARMS:
            state = fit(known, SEEDS[0], arm)
            original[arm][h] = predict(state, work[h])
            physical[arm][j] = predict(state, bank[j])
            print(f'Grouped fold {fold}/5, {arm}', flush=True)
    if not all(np.isfinite(v).all() for values in (original, physical) for v in values.values()):
        raise ValueError('No missing or nonfinite held forecasts are permitted.')
    training = {name: {**scores(data, p, data.train), 'matched_mesh': mesh_effects(physical[name], scales, good)}
                for name, p in original.items()}
    full = {arm: [fit(data.train, seed, arm) for seed in SEEDS] for arm in ARMS}
    archive = OUTPUT / 'training-oof.npz'
    np.savez_compressed(archive, training_ids=data.train, render_ids=owners,
                        **{f'{arm}-{kind}': values for table, kind in ((original, 'original'), (physical, 'mesh')) for arm, values in table.items()})
    weights = OUTPUT / 'checkpoints.pt'
    atomic_checkpoint(weights, full)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'arms': ARMS, 'seeds': SEEDS,
                'epochs': EPOCHS, 'folds': [h.tolist() for _, h in folds], 'mesh_features_sha256': digest,
                'training_sources': inputs, 'training_oof_sha256': sha256(archive), 'checkpoints_sha256': sha256(weights),
                'training_only': training, 'test_evaluations': 0})
    print('Matched-observation training and weights locked.', flush=True)
    dev, _, metadata = image_banks(data, 'dev')
    results = {}
    panels = {}
    for name, states in full.items():
        all_predictions = [predict(state, dev) for state in states]
        p = np.mean(all_predictions, axis=0)
        panels[name] = p
        ledger = OUTPUT / f'{name}-predictions.csv'
        save_predictions(ledger, data, p[:, 0], data.val)
        np.testing.assert_array_equal(phase6.open_ledger(ledger, data), p[:, 0])
        results[name] = {**scores(data, p, data.val), 'seed_original': [metrics(data, s[:, 0], data.val) for s in all_predictions],
                         'ledger_sha256': sha256(ledger)}
        print(name, results[name]['ordinary'], results[name]['digital_zoom_drift_ml_kcal'], flush=True)
    ref, _ = phase6.base_oof(data)
    anchor = phase6.open_ledger(phase6.REFERENCE, data)
    transfer = integrate(data, original, panels, ref, anchor, folds)
    atomic_json(OUTPUT / 'results.json', {'lock_sha256': sha256(lock), 'dev_inputs': metadata, 'development': results,
                'ensemble_paired_against_original': {key: phase6.paired(data, panels['original'][:, 0], value[:, 0])
                                                    for key, value in panels.items() if key != 'original'},
                'phase6_transfer': transfer, 'test_evaluations': 0})


def integrate(data, training, development, incumbent, frozen_dev, folds):
    q = (.65, .8)
    gates = {v: np.zeros_like(incumbent, dtype=bool) for v in q}
    gates[None] = np.ones_like(incumbent, dtype=bool)
    upper, within = np.zeros((2, len(data.train)), dtype=bool)
    groups = []
    for known, held in folds:
        local = np.searchsorted(data.train, held)
        groups.append(local)
        upper[local], within[local] = phase6.groups.split_masks(data, known, held)
        for limit in q:
            gates[limit][local] = incumbent[local] >= np.quantile(data.targets[known, 0], limit)
    ranking = []
    truth = data.targets[data.train, 0, None]
    for arm, predictions in training.items():
        if arm == 'original':
            continue
        for limit, active in gates.items():
            for direction in ('both', 'upward'):
                delta = phase6.proposal(training['original'][:, 0, :, 0], predictions[:, 0, :, 0], direction, active)
                for strength in phase6.FRACTIONS:
                    comparison = phase6.phase6.apply(incumbent, delta, strength)
                    score = phase6.groups.trial_metrics(comparison, incumbent, truth, upper, within, groups)
                    passed = (score['fold_wins'] >= 4 and score['mae_change_ml'] < 0. and score['upper_mae_change_ml'] <= 0.
                              and score['within_mae_change_ml'] <= 0. and score['mape_change_pp'] <= 0.)
                    ranking.append({'model': arm, 'gate_quantile': limit, 'direction': direction, 'strength': strength,
                                    'passed': passed, **score})
    ranking.sort(key=lambda r: r['mae_change_ml'])
    best = next((row for row in ranking if row['passed']), None)
    route = OUTPUT / 'transfer-lock.json'
    atomic_json(route, {'training_candidates': ranking, 'selected': best, 'phase6_ledger_sha256': sha256(phase6.REFERENCE)})
    calibrated = frozen_dev.copy()
    if best is not None:
        starting = frozen_dev[..., 0]
        limit = best['gate_quantile']
        flag = np.ones_like(starting, dtype=bool) if limit is None else starting >= np.quantile(data.targets[data.train, 0], limit)
        source = development['original'][:, 0, :, 0]
        candidate = development[best['model']][:, 0, :, 0]
        change = phase6.proposal(source, candidate, best['direction'], flag)
        calibrated[..., 0] = phase6.phase6.apply(starting, change, best['strength'])
    np.testing.assert_array_equal(frozen_dev[..., 1], calibrated[..., 1])
    path = OUTPUT / 'phase6-transfer-predictions.csv'
    save_predictions(path, data, calibrated, data.val)
    np.testing.assert_array_equal(phase6.open_ledger(path, data), calibrated)
    return {'selected': best, 'training_lock_sha256': sha256(route), 'candidate_count': len(ranking), 'best_training': ranking[0],
            'ordinary': metrics(data, calibrated, data.val), 'changed_images': int((calibrated[..., 0] != frozen_dev[..., 0]).sum()),
            'paired_vs_phase6': phase6.paired(data, frozen_dev, calibrated), 'ledger_sha256': sha256(path)}


if __name__ == '__main__':
    run()
