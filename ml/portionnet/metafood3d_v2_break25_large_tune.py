"""Adapt DINOv2-L late blocks to single-image amount and training surface depth."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json
from .common import restore_random_state, seed_everything, sha256
from .metafood3d_v2_break25 import GATE, SingleViewRegressor, model_inputs, objective
from .metafood3d_v2_break25 import priors_from_train, training_batches, view_ids
from .metafood3d_v2_break25_average_refine import AVERAGE, REFERENCE_RECIPE
from .metafood3d_v2_break25_dense import training_depth
from .metafood3d_v2_break25_resolution import OUTPUT as OUTLINE_CACHE
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_dino_large import HF_SHA, OUTPUT as LARGE_CACHE, load_model
from .metafood3d_v2_moge_features import DEPENDENCIES, MOGE_REVISION
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-large-tune-v1')
WEIGHTS = Path('models/portionnet/pretrained/dinov2-large-pytorch_model.bin')
SOURCE = DEPENDENCIES / 'src' / f'MoGe-{MOGE_REVISION}'
ANCHOR = AVERAGE / f'{REFERENCE_RECIPE}.csv'
BLOCKS = 3
ARMS = {'physical': 0., 'tail': .55}
SEED = 7


@torch.no_grad()
def encode_prefix(data, network, device):
    images = data.rgb_cache()
    indices = data.view_indices.ravel()
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    tokens = torch.empty((len(indices), 257, 1024), device=device, dtype=torch.bfloat16)
    weights = torch.empty((len(indices), 256), device=device)
    for start in range(0, len(indices), 64):
        rows = indices[start:start + 64]
        pixels = torch.from_numpy(np.array(images[rows], copy=True)).to(device).permute(0, 3, 1, 2)
        x = network.prepare_tokens_with_masks(((pixels.float() / 255 - mean) / std).bfloat16())
        for layer in network.blocks[:-BLOCKS]:
            x = layer(x)
        tokens[start:start + len(rows)] = x
        weights[start:start + len(rows)] = F.avg_pool2d((pixels.amax(1, keepdim=True) > 2).float(), 14).flatten(1)
    return tokens, weights


def frozen_inputs(data, train_frames, device):
    visual = LARGE_CACHE / 'dinov2-large-features.npz'
    outline = OUTLINE_CACHE / 'anchor.npz'
    hashes = {str(path): sha256(path) for path in (visual, outline)}
    visual_stamp = read_json(visual.with_suffix('.json'))
    outline_stamp = read_json(outline.with_suffix('.json'))
    if (visual_stamp['inputs']['dataset'] != data.fingerprint or visual_stamp['inputs']['test_views'] != 0
            or visual_stamp['inputs']['official_checkpoint_sha256'] != HF_SHA
            or outline_stamp['config']['dataset'] != data.fingerprint
            or any(stamp['sha256'] != hashes[str(path)] for path, stamp in ((visual, visual_stamp), (outline, outline_stamp)))):
        raise ValueError('Frozen shape or visual features changed.')
    with np.load(visual, allow_pickle=False) as values:
        rgb = {key: torch.as_tensor(values[key], device=device) for key in ('crop', 'parts')}
    with np.load(outline, allow_pickle=False) as values:
        shape = torch.as_tensor(np.concatenate((values['shape'], values['depth']), 1), device=device)
    if any(len(a) != len(data.objects) * VIEWS or not a.isfinite().all() for a in (*rgb.values(), shape)):
        raise ValueError('Frozen features must match one original RGB per row.')
    return model_inputs(rgb, train_frames), shape, hashes


class SurfaceReadout(nn.Module):
    def __init__(self, encoder, regression, cache, mask, crop, shape):
        super().__init__()
        self.late = nn.Sequential(*encoder.blocks[-BLOCKS:]).float().requires_grad_(True)
        self.norm = encoder.norm.float().requires_grad_(True)
        self.depth = nn.Sequential(nn.Linear(1024, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 1))
        self.regression = regression
        self.cache, self.mask, self.crop, self.shape = cache, mask, crop, shape

    def forward(self, index):
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            x = self.norm(self.late(self.cache[index]))
        weight = self.mask[index]
        patches = x[:, 1:].float()
        foreground = (patches * weight.unsqueeze(-1)).sum(1) / weight.sum(1, keepdim=True).clamp_min(.01)
        visual = {'full': x[:, 0].float(), 'foreground': foreground, **{n: a[index] for n, a in self.crop.items()}}
        logits, amount = self.regression(visual, self.shape[index])
        return logits, amount, self.depth(patches).squeeze(-1)


@torch.inference_mode()
def forecasts(model, ids, num_objects, reference):
    model.eval()
    values = torch.cat([model(i)[1].exp().cpu() for i in ids.split(64)]).numpy().reshape(num_objects, VIEWS, 5)
    direct, factor = values[..., :2], values[..., (0, 4)]
    out = {'direct': direct, 'factor': factor}
    for name, raw in tuple(out.items()):
        for share in (.25, .50):
            out[f'{name}-{share:.2f}'] = (1 - share) * reference + share * raw
    return out


def train_arm(args, arm, data, device, network, tokens, mask, extra, train, dev, truth, labels, depth, support, config):
    seed_everything(SEED)
    crop, shape = extra
    train_ids = view_ids(train)
    dev_ids = view_ids(dev)
    means = truth[train].mean(0)
    ref = open_ledger(ANCHOR, data)
    regressor = SingleViewRegressor({key: 1024 for key in ('full', 'foreground', 'crop', 'parts')},
                                     shape[train_ids].mean(0), shape[train_ids].std(0).clamp_min(.003),
                                     priors_from_train(train, labels, truth, shape, len(data.labels)))
    model = SurfaceReadout(network, regressor, tokens, mask, crop, shape).to(device)
    opt = torch.optim.AdamW([{'params': list(model.late.parameters()) + list(model.norm.parameters()), 'lr': 1.8e-5},
                             {'params': list(model.regression.parameters()) + list(model.depth.parameters()), 'lr': 6.e-4}],
                            weight_decay=.045)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=3.e-6)
    out = args.output / arm
    out.mkdir(parents=True, exist_ok=True)
    protocol = {**config, 'arm': arm, 'tail_coefficient': ARMS[arm]}
    signature = fingerprint(protocol)
    last = out / 'last.pt'
    history, best, start = [], float('inf'), 1
    if last.exists():
        saved = torch.load(last, weights_only=True, map_location='cpu')
        if saved['signature'] != signature:
            raise ValueError('Existing training checkpoint has a different protocol.')
        history, best, start = saved['history'], saved['best'], saved['epoch'] + 1
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        restore_random_state(saved['random'])
        del saved
    atomic_json(out / 'protocol.json', protocol)
    if best <= GATE:
        return best
    for epoch in range(start, args.epochs + 1):
        began = time.perf_counter()
        model.train()
        train_loss = 0.
        for ix in training_batches(train, 3, 14):
            obj = ix // VIEWS
            y = truth[obj].clamp_min(1.e-4)
            classes, amount, surface = model(ix)
            numeric = objective(classes, amount, y, labels[obj], means, 1.2, 3)
            w = support[ix]
            dense = (F.smooth_l1_loss(surface, depth[ix], beta=.25, reduction='none') * w).sum() / w.sum().clamp_min(1.)
            score_scale = means[(0, 1, 1),]
            raw_error = (amount[:, (0, 1, 4)].exp() - y[:, (0, 1, 1)]) / score_scale
            tail = (y[:, (0, 1, 1)] / score_scale - 1.).clamp(0, 2.5).sqrt()
            loss = numeric + .24 * dense + ARMS[arm] * (tail * raw_error.abs()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            opt.step()
            train_loss += loss.item() * len(ix)
        scheduler.step()
        predictions = forecasts(model, dev_ids, len(dev), ref)
        measured = {key: metrics(data, y, data.val) for key, y in predictions.items()}
        recipe = min(measured, key=lambda key: measured[key]['selection_score'])
        score = measured[recipe]['selection_score']
        row = {'epoch': epoch, 'recipe': recipe, 'metrics': measured, 'train_loss': train_loss / (len(train) * 3),
               'seconds': time.perf_counter() - began}
        history.append(row)
        if score < best:
            best = score
            checkpoint, ledger = out / 'best.pt', out / 'best-predictions.csv'
            atomic_checkpoint(checkpoint, {'model': model.state_dict(), 'epoch': epoch, 'protocol': protocol, 'recipe': recipe})
            save_predictions(ledger, data, predictions[recipe], data.val)
            atomic_json(out / 'best.json', {**row, 'ledger_sha256': sha256(ledger), 'checkpoint_sha256': sha256(checkpoint)})
        atomic_json(out / 'history.json', history)
        if epoch % 4 == 0 or epoch == args.epochs or best <= GATE:
            atomic_checkpoint(last, {'model': model.state_dict(), 'epoch': epoch, 'signature': signature, 'history': history,
                                    'best': best, 'optimizer': opt.state_dict(), 'scheduler': scheduler.state_dict(),
                                    'random': random_state()})
        print(f'DINO-L {arm} {epoch}/{args.epochs} {score:.4%} best={best:.4%} {recipe} {row["seconds"]:.1f}s', flush=True)
        if best <= GATE:
            break
    return best


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(SEED)
    device = torch.device('cuda')
    digest = sha256(WEIGHTS)
    if digest != HF_SHA:
        raise ValueError('Official DINOv2-L checksum mismatch.')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(split, device=device) for split in (data.train, data.val))
    source = read_json(data.root / 'dataset.json')
    truth = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    depth, support, depth_hash = training_depth(data, device)
    if sha256(ANCHOR) != read_json(AVERAGE / 'results.json')['candidates'][REFERENCE_RECIPE]['ledger_sha256']:
        raise ValueError('Development reference predictions changed.')
    crop, shape, feature_hashes = frozen_inputs(data, view_ids(train), device)
    first = load_model(WEIGHTS, SOURCE, device, torch.bfloat16)
    print('Encoding the frozen 21-layer prefix for the original single-image rows.', flush=True)
    tokens, mask = encode_prefix(data, first, device)
    del first
    config = {'dataset': data.fingerprint, 'seed': SEED, 'epochs': args.epochs, 'source_sha256': sha256(Path(__file__)),
              'weights_sha256': digest, 'rgb_cache_sha256': source['cache_sha256']['rgb.npy'], 'prefix_blocks': 24 - BLOCKS,
              'trainable_blocks': BLOCKS, 'depth_coefficient': .24, 'training_depth_sha256': depth_hash,
              'frozen_features': feature_hashes, 'reference_sha256': sha256(ANCHOR), 'images_per_prediction': 1,
              'train_objects': len(train), 'dev_objects': len(dev), 'test_evaluations': 0}
    for arm in args.arms:
        encoder = load_model(WEIGHTS, SOURCE, device, torch.bfloat16)
        best = train_arm(args, arm, data, device, encoder, tokens, mask, (crop, shape), train, dev, truth, labels, depth, support, config)
        del encoder
        if best <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=list(ARMS))
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
