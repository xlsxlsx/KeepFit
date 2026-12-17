"""Calibrate quantities using out-of-fold predictions from training objects."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30 import mean_and_std, metrics, save_predictions
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import class_prior, group_pairs, loss, training_mass
from .metafood3d_v2_under30_refine import feature_inputs, physical_terms
from .metafood3d_v2_under30_rgb import ASSETS


@torch.inference_mode()
def predict(model, inputs, outline, query):
    model.eval()
    ids = (torch.as_tensor(query, device=inputs.device)[:, None] * VIEWS +
           torch.arange(VIEWS, device=inputs.device)).flatten()
    outputs = []
    for idx in ids.split(256):
        logits, logs = model(inputs[idx], outline[idx])
        certainty = logits.softmax(-1).amax(-1, keepdim=True)
        outputs.append(torch.cat((logs, certainty), -1))
    return torch.cat(outputs).reshape(len(query), VIEWS, -1)


def fit_fold(data, crop, full, shape, target, labels, fold, query, epochs):
    seed_everything(SCREEN_SEED)
    center, spread = mean_and_std(shape[fold])
    prior = class_prior(labels, target, shape, fold, len(data.labels))
    image = unit_chunks(torch.cat([crop, full], -1)).flatten(0, 1)
    shape = shape.flatten(0, 1)
    net = PortionExperts(center, spread, prior, 0.).to(shape.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0008, weight_decay=.02)
    train = torch.as_tensor(fold, device=image.device)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .0008, epochs=40,
                                                   steps_per_epoch=(len(fold) * VIEWS + 127) // 128, pct_start=.15)
    for _ in range(epochs):
        net.train()
        for indices in group_pairs(train).split(128):
            objects = indices // VIEWS
            logits, logs = net(image[indices], shape[indices])
            error = loss(logits, logs, target[objects], labels[objects])
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
    return predict(net, image, shape, query)


def crop_projection(imagenet, sam, train):
    center, spread = mean_and_std(sam[train])
    x = (sam - center) / spread
    fitted = x[train].flatten(0, 1)
    _, bases = torch.linalg.eigh(fitted.T @ fitted / len(fitted))
    return torch.cat([imagenet[..., :768], x @ bases[:, -512:]], -1)


def apply_correction(predictions, correction):
    volume, _, mass, density, _ = predictions.unbind(-1)
    dv, dw, dd = correction.unbind(-1)
    return torch.stack((volume + dv, mass + dw + density + dd, mass + dw, density + dd), -1)


def calibration_features(prediction, shape, discrepancy):
    return torch.cat([prediction[..., [0, 2, 3, 4]], shape[..., [0, 3, 5, 10]], discrepancy], -1)


def learn_calibration(prediction, expected, features, scales, size_dependent):
    center, std = features.mean(0), features.std(0, unbiased=False).clamp_min(1e-5)
    z = ((features - center) / std).clamp(-3, 3)
    if not size_dependent:
        z = torch.zeros_like(z)
    model = nn.Linear(z.shape[-1], 3, device=z.device)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=100, line_search_fn='strong_wolfe')

    def objective():
        optimizer.zero_grad()
        adjustment = .45 * model(z).tanh()
        output = apply_correction(prediction, adjustment)
        error = (physical_terms(output, expected, scales) +
                 .12 * F.smooth_l1_loss(output[:, :2], expected[:, :2].log(), beta=.25) +
                 .20 * model.weight.square().sum())
        error.backward()
        return error

    optimizer.step(objective)
    return model.eval(), center, std


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    path = args.output / 'calibration'
    path.mkdir(exist_ok=True, parents=True)
    crop, full, sam = [torch.as_tensor(np.load(args.assets / name, allow_pickle=False), device=device)
                      for name in ('imagenet-crop.npy', 'imagenet-full.npy', 'sam-crop.npy')]
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    target = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    scales = target[data.train].mean(0)[:2]
    files = [args.output / f'runs/{name}/best.pt' for name in ('separate_density', 'spatial_and_vit_crop')]
    configs = [read_json(file.with_name('summary.json')) for file in files]
    final_crop, final_full = feature_inputs(data, args.assets, device, args.output / 'spatial-projection.pt')
    final = []
    for file, cropped in zip(files, (crop.flatten(0, 1), final_crop), strict=True):
        state = torch.load(file, map_location='cpu', weights_only=True)['head']
        model = PortionExperts(state['shape_mean'], state['shape_std'], state['prior'], 0.).to(device)
        model.load_state_dict(state)
        final.append(predict(model, unit_chunks(torch.cat((cropped, final_full), -1)), shape.flatten(0, 1), data.val))
    for name, pred, record in zip(('rgb', 'hybrid'), final, configs, strict=True):
        actual = metrics(data, pred[..., :2].exp().cpu().numpy(), data.val)
        if abs(actual['selection_score'] - record['validation']['selection_score']) > 2e-6:
            raise ValueError(f'{name} parent inference changed.')
    final = torch.stack(final)
    oof = torch.empty((2, len(data.objects), VIEWS, 5), device=device)
    index = []
    for i, (train, query) in enumerate(data.folds(SCREEN_SEED), 1):
        variant = crop_projection(crop, sam, train)
        for j, (name, features) in enumerate((('rgb', crop), ('hybrid', variant))):
            oof[j, query] = fit_fold(data, features, full, shape, target, labels, train, query, configs[j]['best_epoch'])
            print(f'Out-of-fold predictions {name}, fold {i}/5.', flush=True)
        index.append([data.objects[j]['object_id'] for j in query])
    oof = oof[:, data.train]
    np.savez_compressed(path / 'training-oof.npz', logs_and_confidence=oof.cpu(), train=data.train, targets=target[data.train].cpu())
    cases = {'arithmetic_blend': final[..., :2].exp().mean(0),
             'log_blend': final[..., :2].mean(0).exp()}
    combined, validation = oof.mean(0), final.mean(0)
    regs = calibration_features(combined, shape[data.train], (oof[0, ..., :2] - oof[1, ..., :2]).abs())
    query_regs = calibration_features(validation, shape[data.val], (final[0, ..., :2] - final[1, ..., :2]).abs())
    trained = {}
    for name, dependent in (('global_calibration', False), ('shape_calibration', True)):
        model, center, std = learn_calibration(combined.flatten(0, 1), target[data.train].repeat_interleave(VIEWS, 0),
                                              regs.flatten(0, 1), scales, dependent)
        v = ((query_regs - center) / std).clamp(-3, 3) if dependent else torch.zeros_like(query_regs)
        with torch.inference_mode():
            adjusted = apply_correction(validation, .45 * model(v).tanh())
            cases[name] = adjusted[..., :2].exp()
        trained[name] = {'state': model.state_dict(), 'center': center.cpu(), 'std': std.cpu(), 'dependent': dependent}
    atomic_checkpoint(path / 'calibrators.pt', {'version': 1, 'parents': {p.parent.name: sha256(p) for p in files},
                                                'config': trained, 'projection': sha256(args.output / 'spatial-projection.pt')})
    records = []
    for name, amounts in cases.items():
        values = amounts.cpu().numpy()
        score = metrics(data, values, data.val)
        save_predictions(path / f'{name}-validation.csv', data, values, data.val)
        records.append({'candidate': name, 'validation': score})
        print(f"{name} single-view validation score {score['selection_score']:.6f}.", flush=True)
    atomic_json(args.output / 'calibration-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': records,
                'training_folds': index, 'source_sha256': sha256(Path(__file__)), 'oof_sha256': sha256(path / 'training-oof.npz')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    run(parser.parse_args())
