"""Test stronger volume-specific size supervision and its digital zoom trade-off."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import metafood3d_v2_paper_scale as prior
from .common import atomic_checkpoint, atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-deep-scale-ratios-v1')
ARMS = {'same-type-size-pairs': (.25, 0., 0.), 'fixed-camera-size-pairs': (0., .30, 0.),
        'fixed-camera-plus-digital-invariance': (0., .30, .15)}


def train(real, truth, shape_goal, size_goal, natural, geometry, geometry_target, digital, seed, arm):
    torch.manual_seed(seed)
    sampler = np.random.default_rng(seed)
    contrasts = np.random.default_rng(seed + 992)
    raw = torch.from_numpy(real)
    center, spread = raw.mean((0, 1)), raw.flatten(0, 1).std(0).clamp_min(.03)

    def normalize(values):
        return ((torch.from_numpy(values) - center) / spread).clamp(-5., 5.)

    real = normalize(real)
    digital = normalize(digital)
    geometry = normalize(geometry)
    y = torch.from_numpy(truth)
    reference = y.log1p()
    label_center, means = reference.mean(0), y.mean(0)
    shape = prior.normalized(torch.from_numpy(shape_goal))
    ruler = prior.normalized(torch.from_numpy(size_goal))
    target = torch.from_numpy(geometry_target)
    model = prior.ScaleStudent(shape.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0016, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, prior.EPOCHS, eta_min=2.e-4)

    def difference(left, right):
        values = model(torch.cat((left, right)))[0][:, 0]
        first, second = values.chunk(2)
        return second - first

    for _ in range(prior.EPOCHS):
        owners = sampler.permutation(np.repeat(np.arange(len(real)), 4))
        views = sampler.integers(VIEWS, size=len(owners))
        for start in range(0, len(owners), 196):
            a, b = owners[start:start+196], views[start:start+196]
            model.train()
            quantity, shape_pred, size_pred = model(real[a, b])
            quantity += label_center
            physical = quantity.clamp(0., 9.3).expm1()
            loss = (F.smooth_l1_loss(quantity, reference[a], beta=.25) + .20 * F.l1_loss(physical / means, y[a] / means)
                    + .15 * F.smooth_l1_loss(shape_pred, shape[a], beta=.4)
                    + .15 * F.smooth_l1_loss(size_pred, ruler[a], beta=.4))
            model.eval()
            k = len(a) // 2
            wd, wm, wr = arm
            if wd:
                left, right = natural[contrasts.integers(len(natural), size=k)].T
                angle = contrasts.integers(VIEWS, size=k)
                observed = difference(real[left, angle], real[right, angle])
                wanted = reference[right, 0] - reference[left, 0]
                loss += wd * F.smooth_l1_loss(observed, wanted, beta=.2)
            if wm:
                owner = contrasts.integers(len(geometry), size=k)
                angle = contrasts.integers(geometry.shape[2], size=k)
                scale = contrasts.choice((0, 2), size=k)
                observed = difference(geometry[owner, 1, angle], geometry[owner, scale, angle])
                wanted = target[owner, scale] - target[owner, 1]
                loss += wm * F.smooth_l1_loss(observed, wanted, beta=.2)
            if wr:
                owner = contrasts.integers(digital.shape[1], size=k)
                angle = contrasts.integers(digital.shape[2], size=k)
                kind = contrasts.integers(1, digital.shape[0], size=k)
                observed = difference(digital[0, owner, angle], digital[kind, owner, angle])
                loss += wr * F.smooth_l1_loss(observed, torch.zeros_like(observed), beta=.2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    return {'weights': model.state_dict(), 'center': center, 'spread': spread, 'log_center': label_center,
            'shape_width': shape.shape[-1]}


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    source = read_json(prior.OUTPUT / 'training-lock.json')
    previous = read_json(prior.OUTPUT / 'results.json')
    old_oof = prior.OUTPUT / 'training-oof.npz'
    if source['dataset'] != data.fingerprint or source['script_sha256'] != sha256(prior.__file__) or source['oof_sha256'] != sha256(old_oof):
        raise ValueError('Matched shape plus scale baseline must be the original fitted experiment.')
    dino, outline, digest = prior.original.rgb_inputs(data)
    images = prior.contrast.merge(dino[1], outline[..., [0, 2, 1, 3]])
    del dino, outline
    shape, scale, geometry_digest = prior.training_geometry(data)
    digital, _, inputs = prior.resize.cache(data, prior.resize.OUTPUT, 'train')
    pixels = prior.contrast.merge(digital['full'], digital['outline'])
    del digital
    owners, scales, render, render_provenance = prior.render_inputs(data, digest)
    synthetic_y = np.log1p(data.targets[owners, 0, None] * scales.astype(np.float32)[None, :] ** 3)
    true_pairs = prior.bookends(data, data.train)
    normalizer = data.targets[data.train].astype(float).mean(0)
    predictions = {arm: [np.full((len(data.train), VIEWS, 2), np.nan),
                         np.full((*pixels.shape[:-1], 2), np.nan), np.full((*render.shape[:-1], 2), np.nan)] for arm in ARMS}
    parts = list(prior.revised_folds(data, true_pairs))
    if [fit.tolist() for fit, _ in parts] != source['fit_folds'] or geometry_digest != source['shape_scale_sha256']:
        raise ValueError('Matched held portions or geometry changed.')

    def fit(fit, seed, arm):
        f = np.searchsorted(data.train, fit)
        pairs = true_pairs[np.isin(true_pairs[:, 0], fit)]
        if not np.isin(pairs, fit).all():
            raise ValueError('A measured pair crossed the fitted fold.')
        render_train = np.isin(owners, fit)
        return train(images[fit], data.targets[fit], shape[f], scale[f], np.searchsorted(fit, pairs),
                     render[render_train], synthetic_y[render_train], pixels[:, f], seed, arm)

    for index, (known, held) in enumerate(parts):
        h = np.searchsorted(data.train, held)
        rendered = np.isin(owners, held)
        for key, arm in ARMS.items():
            model = fit(known, prior.SEEDS[0], arm)
            a, b, c = predictions[key]
            a[h], b[:, h] = prior.forecast(model, images[held]), prior.forecast(model, pixels[:, h])
            c[rendered] = prior.forecast(model, render[rendered])
            print(f'Pair supervision fold {index + 1}/5 {key}.', flush=True)
    oof = {}
    for arm, (original, edited, meshes) in predictions.items():
        if not all(np.isfinite(x).all() for x in (original, edited, meshes)):
            raise ValueError('All held transformations must have forecasts.')
        oof[arm] = {'ordinary': metrics(data, original, data.train),
                    'digital': prior.resize.comparison(edited, data.targets[data.train], normalizer),
                    'camera_fixed_geometry': prior.contrast.mesh_scores(meshes, scales),
                    'same_class_observed_pairs': prior.pair_scores(data, original, data.train, true_pairs)}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archive = OUTPUT / 'training-oof.npz'
    np.savez_compressed(archive, **{f'{key}-{name}': pred for key, panels in predictions.items()
                                   for name, pred in zip(('original', 'digital', 'mesh'), panels, strict=True)})
    full = {key: [fit(data.train, seed, arm) for seed in prior.SEEDS] for key, arm in ARMS.items()}
    checkpoint = OUTPUT / 'full-checkpoints.pt'
    atomic_checkpoint(checkpoint, full)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'arms': ARMS,
                       'prior_lock_sha256': sha256(prior.OUTPUT / 'training-lock.json'), 'training_resize_sha256': inputs['sha256'],
                       'oof_sha256': sha256(archive), 'checkpoint_sha256': sha256(checkpoint), 'training_only': oof,
                       'render_provenance': render_provenance, 'seeds': prior.SEEDS, 'test_evaluations': 0})
    print('Ratio comparison training locked.', flush=True)
    dev, _, received = prior.resize.cache(data, prior.resize.OUTPUT, 'dev')
    edits = prior.contrast.merge(dev['full'], dev['outline'])
    baseline = prior.open_ledger(prior.OUTPUT / 'shape-native-predictions.csv', data)
    if previous['variants']['shape-native']['ledger_sha256'] != sha256(prior.OUTPUT / 'shape-native-predictions.csv'):
        raise ValueError('The development shape-plus-scale baseline changed.')
    summary = {}
    for key, models in full.items():
        estimates = np.stack([prior.forecast(model, edits) for model in models])
        ensemble = estimates.mean(0)
        path = OUTPUT / f'{key}.csv'
        save_predictions(path, data, ensemble[0], data.val)
        np.testing.assert_array_equal(prior.open_ledger(path, data), ensemble[0])
        summary[key] = {'ordinary': metrics(data, ensemble[0], data.val),
                        'seeds': [metrics(data, prediction[0], data.val) for prediction in estimates],
                        'digital': prior.resize.comparison(ensemble, data.targets[data.val], normalizer),
                        'paired_vs_shape_native': prior.paired(data, baseline, ensemble[0]), 'ledger_sha256': sha256(path)}
    atomic_json(OUTPUT / 'results.json', {'lock_sha256': sha256(lock), 'development_feature_sha256': received['sha256'],
                                        'development_evaluations': 1, 'test_evaluations': 0, 'variants': summary})
    print({key: r['ordinary'] for key, r in summary.items()}, flush=True)


if __name__ == '__main__':
    run()
