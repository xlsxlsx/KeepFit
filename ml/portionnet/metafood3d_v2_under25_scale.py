"""Test single-view scale correction against class-conditioned rendering priors."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_checkpoint, seed_everything, sha256
from .metafood3d_v2_under25 import ASSETS, OUTPUT, PREPARED, SCREEN_SEED, Study
from .metafood3d_v2_under30 import mean_and_std


PENALTIES = (.03, .1, .3, 1.)


def scale_ridge(features, area, train, query):
    center, spread = mean_and_std(features[train])
    spread = spread.clamp_min(.02)
    standard = ((features - center) / spread).clamp(-5., 5.)
    x = standard[train].flatten(0, 1)
    y = (area[train].mean(1, keepdim=True) - area[train]).flatten().unsqueeze(1)
    mu = y.mean(0)
    reg = features.new_tensor(PENALTIES)
    covariance = x.T @ x / len(x)
    weights = torch.linalg.solve(covariance + reg[:, None, None] * torch.eye(x.shape[-1], device=x.device),
                                 (x.T @ (y - mu) / len(x)).expand(len(reg), -1, -1)).squeeze(-1)
    correction = (standard[query] @ weights.T + mu).clamp(-.7, .7)
    return correction.permute(2, 0, 1) + area[None, query], (center, spread, weights, mu)


def find_scale(study, assets):
    data = study.data
    outline = study.tensor(study.outline)
    area = outline[..., 0]
    rgb = study.tensor(np.load(assets / 'imagenet-crop.npy', allow_pickle=False)[..., :768])
    # Raw frozen visual cues and normalized silhouette dimensions both help infer the view.
    geometry = torch.cat((outline, outline[..., [0, 1, 2, 6, 7]].square()), -1)
    features = torch.cat((geometry, rgb), -1)
    expected = area[data.train].mean(1)
    oof = area.new_zeros((len(PENALTIES), *area.shape))
    folds = data.folds(SCREEN_SEED)
    for train, query in folds:
        oof[:, query], _ = scale_ridge(features, area, train, query)
    errors = abs(oof[:, data.train] - expected[None, :, None]).mean((1, 2))
    original_error = abs(area[data.train] - expected[:, None]).mean()
    index = int(errors.argmin())
    prediction, state = scale_ridge(features, area, data.train, data.val)
    center, spread, weights, mu = state
    return area, prediction[index], {
        'penalties': list(PENALTIES), 'train_oof_log_area_mae': errors.tolist(),
        'raw_view_log_area_mae': float(original_error), 'penalty_selected': PENALTIES[index],
        'fold_query_objects': [[data.objects[j]['object_id'] for j in query] for _, query in folds],
    }, {'center': center.cpu(), 'spread': spread.cpu(), 'weight': weights[index].cpu(), 'bias': mu.cpu()}


def exponents(canonical, truth, classes):
    slopes = truth.new_full(truth.shape, 1.5)
    for code in torch.unique(classes).tolist():
        same = classes == code
        area = canonical[same]
        ds = area - area.mean()
        log_y = truth[same].log()
        dy = log_y - log_y.mean(0)
        slopes[same] = ((ds[:, None] * dy).sum(0) + .6 * 1.5) / (ds.square().sum() + .6)
    return slopes.clamp(.45, 2.6)


def sample_median(weight, prediction):
    values, index = prediction.sort(-1)
    cumulative = weight.gather(-1, index).cumsum(-1)
    slot = (cumulative < .5 * cumulative[..., -1:]).sum(-1, keepdim=True).clamp_max(values.shape[-1] - 1)
    return values.gather(-1, slot)[..., 0]


def run(args):
    study = Study.load(args.prepared, args.output)
    seed_everything(SCREEN_SEED)
    data = study.data
    area, estimated, audit, state = find_scale(study, args.assets)
    canonical = area[data.train].mean(1)
    truth = study.tensor(np.column_stack((data.targets[data.train, 0], study.labels_g[data.train])))
    kcal = study.tensor(data.targets[data.train, 1])
    cls = torch.as_tensor(data.classes[data.train], device=study.device)
    count = torch.bincount(cls, minlength=len(data.labels))
    logits = study.tensor(study.logits[data.val]).masked_fill(count == 0, float('-inf'))
    p = (logits / .75).softmax(-1)[..., cls] / count[cls]
    base_v, base_e = study.tensor(study.baseline).unbind(-1)
    base_w = study.tensor(study.mass[data.val])
    growth = exponents(canonical, truth, cls)
    candidates = {}
    for name, projected, slope in (
            ('raw_area', area[data.val], truth.new_full(truth.shape, 1.5)),
            ('canonical_area', estimated, truth.new_full(truth.shape, 1.5)),
            ('canonical_class_scale', estimated, growth)):
        delta = (projected[..., None] - canonical).clamp(-1.25, 1.25)
        posterior = p * (-.5 * (delta / 1.15).square()).exp()
        v = sample_median(posterior, truth[:, 0] * (slope[:, 0] * delta).exp())
        w_scale = (slope[:, 1] * delta).exp()
        e = sample_median(posterior, kcal * w_scale)
        w = sample_median(posterior, truth[:, 1] * w_scale)
        new_v = .65 * base_v + .35 * v
        for label, amount, mass in ((f'{name}_volume', base_e, base_w),
                                    (f'{name}_joint', .65 * base_e + .35 * e, .65 * base_w + .35 * w)):
            candidates[label] = torch.stack((new_v, amount), -1).cpu().numpy(), mass.cpu().numpy()
    path = args.output / 'scale'
    path.mkdir(parents=True, exist_ok=True)
    atomic_checkpoint(path / 'scale.pt', {'canonical_model': state, 'slopes_volume_mass': growth.cpu(),
                                           'canonical_training_log_area': canonical.cpu(), 'seed': SCREEN_SEED})
    study.write_stage('scale', candidates, {'source_sha256': sha256(Path(__file__)), 'scale_fit': audit,
                      'classifier_temperature': .75, 'blend': .35, 'hierarchical_slope_prior': [1.5, .6],
                      'inference': 'single RGB with estimated canonical projected area'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    run(parser.parse_args())
