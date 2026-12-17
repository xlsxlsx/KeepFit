"""Test fixed-camera food scaling against identical image-only zoom, with seed 7."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, seed_everything, sha256
from .metafood3d_v2_break25 import GATE, objective, training_batches, view_ids
from .metafood3d_v2_break25_dense import evaluate
from .metafood3d_v2_break25_depth_readout import INCUMBENT, PARENT, candidates
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_break25_seeds import original_protocol, setup_model
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-scale-zoom-v1')


def zoom(image, generator):
    """Scale about the image center without clipping foreground."""
    n, h, w, _ = image.shape
    pixels = image.permute(0, 3, 1, 2).float() / 255
    foreground = pixels.amax(1) > 2 / 255
    x = torch.linspace(-1, 1, w, device=image.device).abs()
    y = torch.linspace(-1, 1, h, device=image.device).abs()
    extent = torch.maximum((foreground.any(1) * x).amax(1), (foreground.any(2) * y).amax(1))
    largest = (0.97 / extent.clamp_min(.01)).clamp_min(1.)
    scale = (.82 + .50 * torch.rand((n,), generator=generator, device=image.device)).minimum(largest)
    theta = pixels.new_zeros((n, 2, 3))
    theta[:, 0, 0] = theta[:, 1, 1] = scale.reciprocal()
    grid = F.affine_grid(theta, pixels.shape, align_corners=False)
    warped = F.grid_sample(pixels, grid, align_corners=False, mode='bilinear')
    return warped, scale


def zoom_outline(outline, scale):
    shape = outline.clone()
    ratio = scale.log()[:, None]
    shape[:, (0, 6, 7)] += 2 * ratio
    shape[:, (1, 2, 4)] += ratio
    shape[:, 9] *= scale
    shape[:, 10] = .5 + (shape[:, 10] - .5) * scale
    return shape


def forward_zoom(model, index, pixels, scale):
    mask = F.avg_pool2d((pixels.amax(1, keepdim=True) > 2 / 255).float(), 14, 14).flatten(1)
    network = model.encoder
    image = (pixels - network.rgb_mean) / network.rgb_std
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        novel = network.patch_embed(image).flatten(2).transpose(1, 2)
        tokens = torch.cat((network.cls_token.expand(len(index), -1, -1), novel), 1)
        tokens = network.norm(network.blocks(tokens + network.position_224)).float()
    part = (tokens[:, 1:] * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(.01)
    features = {'full': tokens[:, 0], 'surface': part, 'crop': model.crop[index], 'texture': model.texture[index]}
    return model.regressor(features, zoom_outline(model.outline[index], scale))


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(x, device=device) for x in (data.train, data.val))
    labels = torch.as_tensor(data.classes, device=device)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    mean = targets[train].mean(0)
    recipe, init = original_protocol('dense')
    digest = sha256(PARENT)
    if digest != init['sha256']:
        raise ValueError('Initial dense supervised checkpoint differs from the original.')
    model, _, (depth, support) = setup_model(data, 'dense', 7, recipe, train, labels, targets, device)
    model.load_state_dict(torch.load(PARENT, map_location='cpu', weights_only=True)['model'])
    model.encoder.requires_grad_(False)
    model.encoder.blocks[-2:].requires_grad_(True)
    model.encoder.norm.requires_grad_(True)
    old = reference_predictions(data, 'previous_plus_mesh_delta')
    current = open_ledger(INCUMBENT, data)
    p = evaluate(model, view_ids(dev), len(dev))['factor']
    start_score = metrics(data, .5 * (p + old), data.val)['selection_score']
    if abs(start_score - init['metrics']['factor_average']['selection_score']) > 1e-7:
        raise ValueError('Starting estimate did not replay the original depth model.')
    folder = args.output / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    config = {'dataset': data.fingerprint, 'seed': 7, 'arm': args.arm, 'epochs': args.epochs,
              'source_sha256': sha256(Path(__file__)), 'start_weights_sha256': digest, 'train_objects': len(train),
              'dev_objects': len(dev), 'test_evaluations': 0, 'images_per_prediction': 1,
              'augmentation': {'range': [.82, 1.32], 'clipping_protection': True, 'label_scaling_power': 3 if args.arm == 'food-size' else 0},
              'starting_half_history_score': start_score, 'depth_ground_truth_inference': 0}
    atomic_json(folder / 'protocol.json', config)
    params = [{'params': list(model.regressor.parameters()) + list(model.depth.parameters()), 'lr': .00014},
              {'params': [parameter for parameter in model.encoder.parameters() if parameter.requires_grad], 'lr': .000006}]
    opt = torch.optim.AdamW(params, weight_decay=.035)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.000002)
    # A dedicated seed-7 generator gives both arms the same sequence of scales.
    generator = torch.Generator(device=device).manual_seed(7)
    history = []
    top = float('inf')
    frames = view_ids(dev)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, synth_total, n, synth_count = 0., 0., 0, 0
        for ix in training_batches(train, 3, 16):
            object_ids = ix // VIEWS
            logits, quantity, depth_out = model(ix)
            y = targets[object_ids]
            ordinary = objective(logits, quantity, y, labels[object_ids], mean, 1., 3)
            weight = support[ix]
            depth_loss = F.smooth_l1_loss(depth_out, depth[ix], beta=.3, reduction='none')
            ordinary = ordinary + .25 * (depth_loss * weight).sum() / weight.sum().clamp_min(1.)
            portion_images = ix[::3]
            resized, scale = zoom(model.rgb[portion_images], generator)
            _, changed = forward_zoom(model, portion_images, resized, scale)
            label_factors = scale[:, None].pow(3) if args.arm == 'food-size' else torch.ones_like(scale[:, None])
            expected = y[::3] * label_factors
            raw = changed[:, (0, 1, 2, 4)].exp()
            normalizer = mean[(0, 1, 2, 1),]
            fit = F.smooth_l1_loss(raw / normalizer, expected[:, (0, 1, 2, 1)] / normalizer, beta=.07)
            fit += .4 * F.smooth_l1_loss(changed[:, :3], expected.clamp_min(1.e-5).log(), beta=.3)
            # A zoom changes apparent amount, with no synthetic change to the material itself.
            fit += .15 * F.smooth_l1_loss(changed[:, 3], quantity[::3, 3].detach(), beta=.15)
            loss = ordinary + .48 * fit
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([value for value in model.parameters() if value.requires_grad], 4., error_if_nonfinite=True)
            opt.step()
            total += ordinary.item() * len(ix)
            synth_total += fit.item() * len(portion_images)
            n += len(ix)
            synth_count += len(portion_images)
        scheduler.step()
        variants = candidates(evaluate(model, frames, len(dev)), old, current)
        scores = {name: metrics(data, value, data.val) for name, value in variants.items()}
        selection = min(scores, key=lambda key: scores[key]['selection_score'])
        stat = scores[selection]
        score = stat['selection_score']
        row = {'epoch': epoch, 'train_loss': total / n, 'zoom_train_loss': synth_total / synth_count,
               'best_recipe': selection, 'metrics': scores}
        history.append(row)
        if score < top:
            top = score
            checkpoint = folder / 'best.pt'
            ledger = folder / 'best-predictions.csv'
            atomic_checkpoint(checkpoint, {'model': model.state_dict(), 'record': row, 'protocol': config})
            save_predictions(ledger, data, variants[selection], data.val)
            atomic_json(folder / 'best.json', {**row, 'checkpoint_sha256': sha256(checkpoint), 'ledger_sha256': sha256(ledger)})
        atomic_json(folder / 'history.json', history)
        print(f'{args.arm} epoch {epoch}/{args.epochs} {score:.3%} best={top:.3%} {selection} '
              f'V={stat["volume_mae_ml"]:.2f} E={stat["energy_mae_kcal"]:.2f}', flush=True)
        if top <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=('food-size', 'image-zoom'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=15)
    run(parser.parse_args())
