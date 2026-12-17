"""Cross fixed-camera ratio supervision with adaptive volume and calorie weights."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_paper_scale as prior
from .common import atomic_checkpoint, atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-deep-combined-v1')
ARMS = {'fixed-no-ratio': (False, 0.), 'fixed-ratio': (False, .30),
        'gradnorm-no-ratio': (True, 0.), 'gradnorm-ratio': (True, .30)}


class RegressionWeights:
    def __init__(self):
        self.value = nn.Parameter(torch.full((2,), .5))
        self.optimizer = torch.optim.Adam([self.value], lr=.001)
        self.initial = None

    def update(self, losses, parameter):
        step_weights = self.value.detach().clone()
        latest = losses.detach()
        if self.initial is None:
            self.initial = latest.clamp_min(1.e-6)
        ratio = latest / self.initial
        ratio = ratio / ratio.mean().clamp_min(1.e-6)
        norms = torch.stack([torch.autograd.grad(loss, parameter, retain_graph=True)[0].detach().norm() for loss in losses])
        g = self.value * norms
        target = g.detach().mean() * ratio.pow(1.5)
        self.optimizer.zero_grad(set_to_none=True)
        F.l1_loss(g, target, reduction='sum').backward()
        self.optimizer.step()
        with torch.no_grad():
            self.value.clamp_(min=.0001)
            self.value.div_(self.value.sum())
        return step_weights


def train(real, truth, shape_goal, size_goal, renders, render_log_truth, seed, arm):
    torch.manual_seed(seed)
    sampler = np.random.default_rng(seed)
    ratio_sampler = np.random.default_rng(seed + 992)
    x = torch.from_numpy(real)
    center, spread = x.mean((0, 1)), x.flatten(0, 1).std(0).clamp_min(.03)
    x = ((x - center) / spread).clamp(-5., 5.)
    renders = ((torch.from_numpy(renders) - center) / spread).clamp(-5., 5.)
    y = torch.from_numpy(truth)
    gold = y.log1p()
    mean_log, labels = gold.mean(0), y.mean(0)
    shape = prior.normalized(torch.from_numpy(shape_goal))
    ruler = prior.normalized(torch.from_numpy(size_goal))
    render_log_truth = torch.from_numpy(render_log_truth)
    model = prior.ScaleStudent(shape.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0016, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, prior.EPOCHS, eta_min=2.e-4)
    dynamic, relative_strength = arm
    weighter = RegressionWeights() if dynamic else None
    weight_history = []
    for _ in range(prior.EPOCHS):
        objects = sampler.permutation(np.repeat(np.arange(len(x)), 4))
        views = sampler.integers(VIEWS, size=len(objects))
        for start in range(0, len(objects), 196):
            co, cv = objects[start:start+196], views[start:start+196]
            model.train()
            estimated, student_shape, student_ruler = model(x[co, cv])
            estimated += mean_log
            physical = estimated.clamp(0., 9.3).expm1()
            expected_log = gold[co]
            expected = y[co]
            loss = (.15 * F.smooth_l1_loss(student_shape, shape[co], beta=.4)
                    + .15 * F.smooth_l1_loss(student_ruler, ruler[co], beta=.4))
            if weighter is None:
                loss += F.smooth_l1_loss(estimated, expected_log, beta=.25) + .20 * F.l1_loss(physical / labels, expected / labels)
            else:
                log_tasks = F.smooth_l1_loss(estimated, expected_log, beta=.25, reduction='none').mean(0)
                abs_tasks = F.l1_loss(physical / labels, expected / labels, reduction='none').mean(0)
                losses = log_tasks + .20 * abs_tasks
                loss += weighter.update(losses, model.shared[0].weight) @ losses
            if relative_strength:
                model.eval()
                n = len(co) // 2
                object_id = ratio_sampler.integers(len(renders), size=n)
                view = ratio_sampler.integers(renders.shape[2], size=n)
                scale = ratio_sampler.choice((0, 2), size=n)
                paired_rgb = torch.cat((renders[object_id, 1, view], renders[object_id, scale, view]))
                ordinary, adjusted = model(paired_rgb)[0][:, 0].chunk(2)
                true_delta = render_log_truth[object_id, scale] - render_log_truth[object_id, 1]
                loss += relative_strength * F.smooth_l1_loss(adjusted - ordinary, true_delta, beta=.2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        weight_history.append(weighter.value.detach().tolist() if dynamic else [.5, .5])
    return {'weights': model.state_dict(), 'center': center, 'spread': spread, 'log_center': mean_log,
            'shape_width': shape.shape[-1]}, weight_history


def interaction(data, predictions, held):
    truth = data.targets[held, None, :]

    def mae(arm):
        return np.abs(predictions[arm] - truth).mean(1)

    delta = mae('gradnorm-ratio') - mae('gradnorm-no-ratio') - mae('fixed-ratio') + mae('fixed-no-ratio')
    resample = np.random.default_rng(7).integers(len(held), size=(10000, len(held)))
    limits = np.quantile(delta[resample].mean(1), [.025, .975], axis=0).T
    return {'change_ml_kcal': delta.mean(0).tolist(), 'paired_ci95_ml_kcal': limits.tolist()}


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    images, outline, dino_sha = prior.original.rgb_inputs(data)
    rgb = prior.contrast.merge(images[1], outline[..., [0, 2, 1, 3]])
    del images, outline
    shape, metric, geometry_sha = prior.training_geometry(data)
    owners, scales, renders, render_proof = prior.render_inputs(data, dino_sha)
    targets = np.log1p(data.targets[owners, 0, None] * scales.astype(np.float32)[None, :] ** 3)
    real_pairs = prior.bookends(data, data.train)
    folds = list(prior.revised_folds(data, real_pairs))
    reference_lock = prior.OUTPUT / 'training-lock.json'
    source = read_json(reference_lock)
    if (source['dataset'] != data.fingerprint or source['fit_folds'] != [fit.tolist() for fit, _ in folds]
            or source['original_rgb_sha256'] != dino_sha or source['shape_scale_sha256'] != geometry_sha):
        raise ValueError('The RGB or 3D assets differ from the matched scale experiment.')

    def fit(ids, seed, arm):
        if np.intersect1d(ids, data.val).size or not np.isin(ids, data.train).all():
            raise ValueError('Fits may consume only training specimens.')
        f = np.searchsorted(data.train, ids)
        keep = np.isin(owners, ids)
        return train(rgb[ids], data.targets[ids], shape[f], metric[f], renders[keep], targets[keep], seed, arm)

    sample = np.full((len(data.train), VIEWS, 2), np.nan)
    held_original = {key: sample.copy() for key in ARMS}
    held_renders = {key: np.full((*renders.shape[:-1], 2), np.nan) for key in ARMS}
    traces = {key: {'folds': [], 'full': []} for key in ARMS}
    bins = np.zeros((len(data.train), 3), dtype=bool)
    for i, (fit_ids, held_ids) in enumerate(folds, 1):
        h = np.searchsorted(data.train, held_ids)
        mesh = np.isin(owners, held_ids)
        bins[h] = prior.strata(data, rgb, fit_ids, held_ids)
        for key, arm in ARMS.items():
            state, history = fit(fit_ids, prior.SEEDS[0], arm)
            traces[key]['folds'].append(history)
            held_original[key][h] = prior.forecast(state, rgb[held_ids])
            held_renders[key][mesh] = prior.forecast(state, renders[mesh])
            print(f'Factorial fold {i}/5 {key}.', flush=True)
    if not all(np.isfinite(p).all() for values in (held_original, held_renders) for p in values.values()):
        raise ValueError('Every held input needs a valid prediction.')
    results = {key: {'ordinary': metrics(data, forecast, data.train),
                     'same_class_observed_pairs': prior.pair_scores(data, forecast, data.train, real_pairs),
                     'camera_fixed_geometry': prior.contrast.mesh_scores(held_renders[key], scales),
                     'tail': prior.stratified(data, forecast, data.train, bins)} for key, forecast in held_original.items()}
    checkpoints = {key: [] for key in ARMS}
    for seed in prior.SEEDS:
        for key, arm in ARMS.items():
            state, weight = fit(data.train, seed, arm)
            checkpoints[key].append(state)
            traces[key]['full'].append(weight)
            print(f'Factorial definitive seed {seed} {key}.', flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checkpoint = OUTPUT / 'checkpoints.pt'
    atomic_checkpoint(checkpoint, checkpoints)
    holdout = OUTPUT / 'training-oof.npz'
    np.savez_compressed(holdout, training_ids=data.train, mesh_ids=owners,
                        **{f'{key}-{kind}': values for table, kind in ((held_original, 'original'), (held_renders, 'render'))
                           for key, values in table.items()})
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'prior_lock_sha256': sha256(reference_lock),
                       'renders': render_proof, 'folds': len(folds), 'seeds': prior.SEEDS, 'arms': ARMS, 'epochs': prior.EPOCHS,
                       'training_only': results, 'paired_training_factor_interaction': interaction(data, held_original, data.train),
                       'checkpoints_sha256': sha256(checkpoint), 'oof_sha256': sha256(holdout), 'epoch_weights': traces,
                       'design': 'Exploratory after observing component experiments. No classifier in this matched architecture. '
                                 'GradNorm balances two absolute regression losses on the final common linear layer; '
                                 'shape, metric-size and optional fixed-camera ratio supervision keep fixed coefficients.',
                       'test_evaluations': 0})
    print('Factorial fit locked.', flush=True)
    delta_rgb, _, provenance = prior.resize.cache(data, prior.resize.OUTPUT, 'dev')
    altered = prior.contrast.merge(delta_rgb['full'], delta_rgb['outline'])
    np.testing.assert_allclose(altered[0], rgb[data.val], atol=1.e-5, rtol=0.)
    absolute = {}
    forecasts = {key: np.stack([prior.forecast(state, altered) for state in states]).mean(0) for key, states in checkpoints.items()}
    baseline = forecasts['fixed-no-ratio'][0]
    denominator = data.targets[data.train].astype(float).mean(0)
    bins = prior.strata(data, rgb, data.train, data.val)
    for key, p in forecasts.items():
        link = OUTPUT / f'{key}-predictions.csv'
        save_predictions(link, data, p[0], data.val)
        np.testing.assert_array_equal(prior.open_ledger(link, data), p[0])
        absolute[key] = {'ordinary': metrics(data, p[0], data.val), 'tail': prior.stratified(data, p[0], data.val, bins),
                         'digital': prior.resize.comparison(p, data.targets[data.val], denominator),
                         'paired_vs_fixed_no_ratio': prior.paired(data, baseline, p[0]), 'ledger_sha256': sha256(link),
                         'seed_metrics': [metrics(data, prior.forecast(state, altered[0]), data.val) for state in checkpoints[key]]}
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock), 'development_features_sha256': provenance['sha256'],
                                        'development': absolute, 'gradnorm_under_ratio': prior.paired(data, forecasts['fixed-ratio'][0], forecasts['gradnorm-ratio'][0]),
                                        'paired_factor_interaction': interaction(data, {k: v[0] for k, v in forecasts.items()}, data.val),
                                        'development_evaluations': 1, 'test_evaluations': 0})
    print({key: item['ordinary'] for key, item in absolute.items()}, flush=True)


if __name__ == '__main__':
    run()
