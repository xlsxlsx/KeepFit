"""Compare native DINOv2 crop resolution for a frozen-anchor single-image quantity head."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageChops, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .dinov2_rgb import PATCH, PRETRAIN_GRID, WIDTH, load_encoder
from .metafood3d_v2_break25 import GATE, model_inputs, training_batches, view_ids
from .metafood3d_v2_break25_depth_readout import INCUMBENT, PARENT, candidates, patch_summary
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_break25_seeds import DINO_CACHE, WEIGHTS, original_protocol, setup_model
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-resolution-v1')


def native_crop(image, size):
    image = ImageOps.exif_transpose(image)
    if 'A' in image.getbands():
        alpha = image.getchannel('A').getbbox()
        image = image.convert('RGBA').crop(alpha) if alpha else image.convert('RGBA')
        image = Image.alpha_composite(Image.new('RGBA', image.size, (0, 0, 0, 255)), image)
    rgb = image.convert('RGB')
    red, green, blue = rgb.split()
    mask = ImageChops.lighter(ImageChops.lighter(red, green), blue).point([0] * 3 + [255] * 253)
    box = mask.getbbox()
    if box is None:
        raise ValueError('Source RGB contains no foreground.')
    return np.asarray(ImageOps.pad(rgb.crop(box), (size, size), method=Image.Resampling.BILINEAR, color=(0, 0, 0)))


@torch.inference_mode()
def encode_at_resolution(data, output, size, device):
    n = len(data.objects) * VIEWS
    file = output / f'native-dino-{size}.npy'
    meta = file.with_suffix('.json')
    if size == 224:
        marker = read_json(DINO_CACHE.with_suffix('.json'))
        if marker['inputs']['dataset'] != data.fingerprint or marker['sha256'] != sha256(DINO_CACHE):
            raise ValueError('Original 224-pixel features changed.')
        with np.load(DINO_CACHE, allow_pickle=False) as cached:
            return np.concatenate((cached['crop'], cached['parts']), 1), marker['sha256']
    config = {'dataset': data.fingerprint, 'weights': sha256(WEIGHTS), 'resolution': size,
              'source': sha256(Path(__file__)), 'features': 'DINOv2 CLS and foreground-weighted patch mean', 'images': n}
    if file.exists() and meta.exists():
        stamp = read_json(meta)
        if stamp['config'] != config or stamp['sha256'] != sha256(file):
            raise ValueError('Existing high resolution features came from different inputs.')
        return np.load(file, allow_pickle=False), stamp['sha256']
    encoder, _ = load_encoder(WEIGHTS, 7)
    encoder.to(device).eval()
    grid = size // PATCH
    native = encoder.pos_embed.detach()[:, 1:].float().transpose(1, 2).reshape(1, WIDTH, PRETRAIN_GRID, PRETRAIN_GRID)
    position = F.interpolate(native, mode='bicubic', scale_factor=(grid + .1) / PRETRAIN_GRID, align_corners=False)
    positions = torch.cat((encoder.pos_embed.detach()[:, :1], position.flatten(2).transpose(1, 2)), 1)
    manifest = read_json(data.root / 'dataset.json')
    archive_path = Path(manifest['archive'])
    stat = archive_path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (manifest['archive_size'], manifest['archive_mtime_ns']):
        raise ValueError('Original RGB archive changed.')
    images = [(member, crc) for row in data.objects for member, crc in zip(row['views'], row['view_crc32'], strict=True)]
    array = np.empty((n, 1536), dtype=np.float32)
    partial = file.with_name(f'{file.stem}-partial.npy')
    if partial.exists():
        saved = np.load(partial, allow_pickle=False)
        if saved.ndim != 2 or saved.shape[1] != array.shape[1] or len(saved) > n:
            raise ValueError('Unexpected shape in the partial array.')
        start = len(saved)
        array[:start] = saved
    else:
        start = 0
    with ZipFile(archive_path) as archive, ThreadPoolExecutor(max_workers=8) as pool:
        def decode(pair):
            member, crc = pair
            if f'{archive.getinfo(member).CRC:08x}' != crc:
                raise ValueError(f'RGB CRC changed for {member}.')
            with Image.open(BytesIO(archive.read(member))) as image:
                return native_crop(image, size)

        batch = []
        offset = start
        for crop in pool.map(decode, images[start:], buffersize=192):
            batch.append(crop)
            if len(batch) < 32 and offset + len(batch) < n:
                continue
            pixels = torch.as_tensor(np.stack(batch), device=device).permute(0, 3, 1, 2)
            inputs = (pixels.float() / 255 - encoder.rgb_mean) / encoder.rgb_std
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                patches = encoder.patch_embed(inputs).flatten(2).transpose(1, 2)
                tokens = torch.cat((encoder.cls_token.expand(len(inputs), -1, -1), patches), 1)
                tokens = encoder.norm(encoder.blocks(tokens + positions)).float()
            mask = F.avg_pool2d((pixels.amax(1, keepdim=True) > 2).float(), PATCH, PATCH).flatten(1)
            visible = (tokens[:, 1:] * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(.01)
            end = offset + len(batch)
            array[offset:end] = torch.cat((tokens[:, 0], visible), -1).cpu().numpy()
            if end % 512 == 0 or end == n:
                staging = partial.with_suffix('.tmp.npy')
                np.save(staging, array[:end], allow_pickle=False)
                staging.replace(partial)
                print(f'DINOv2 native {size} px: {end}/{n} single RGB features', flush=True)
            offset = end
            batch.clear()
    temporary = file.with_suffix('.tmp.npy')
    np.save(temporary, array, allow_pickle=False)
    temporary.replace(file)
    digest = sha256(file)
    atomic_json(meta, {'config': config, 'sha256': digest})
    return array, digest


@torch.inference_mode()
def anchor(data, output, device, train, labels, targets):
    p = output / 'anchor.npz'
    mark = p.with_suffix('.json')
    protocol, best = original_protocol('dense')
    identity = {'dataset': data.fingerprint, 'parent_weights': sha256(PARENT), 'source': sha256(Path(__file__))}
    if identity['parent_weights'] != best['sha256']:
        raise ValueError('Original dense checkpoint changed.')
    if p.exists() and mark.exists():
        tag = read_json(mark)
        if tag['config'] != identity or tag['sha256'] != sha256(p):
            raise ValueError('Anchored model features changed.')
        with np.load(p, allow_pickle=False) as values:
            return tuple(torch.as_tensor(values[key], device=device) for key in ('quantity', 'shape', 'depth'))
    parent, _, _ = setup_model(data, 'dense', 7, protocol, train, labels, targets, device)
    parent.load_state_dict(torch.load(PARENT, weights_only=True, map_location='cpu')['model'])
    parent.eval()
    results, geometry = [], []
    for batch in torch.arange(len(data.objects) * VIEWS, device=device).split(64):
        _, amount, depth = parent(batch)
        valid = F.avg_pool2d((parent.rgb[batch].amax(-1) > 2).float().unsqueeze(1), PATCH, PATCH)[:, 0]
        results.append(amount.cpu().numpy())
        geometry.append(patch_summary(depth, valid).cpu().numpy())
    quantity = np.concatenate(results)
    shape = parent.outline.cpu().numpy()
    relief = np.concatenate(geometry)
    if not np.isfinite(relief).all():
        raise ValueError('Invalid patch depth feature in the frozen encoder.')
    np.savez(p, quantity=quantity, shape=shape, depth=relief)
    atomic_json(mark, {'config': identity, 'sha256': sha256(p)})
    return tuple(torch.as_tensor(value, device=device) for value in (quantity, shape, relief))


class EnergyVolumeResidual(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.appearance = nn.Sequential(nn.Linear(1536, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.3),
                                        nn.Linear(256, 112), nn.LayerNorm(112), nn.GELU())
        self.geometry = nn.Sequential(nn.Linear(dimensions, 80), nn.LayerNorm(80), nn.GELU())
        self.adjust = nn.Sequential(nn.Linear(192, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.24), nn.Linear(128, 4))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, image, shape, base):
        delta = .65 * self.adjust(torch.cat((self.appearance(image), self.geometry(shape)), 1)).tanh()
        value = base[:, :4] + delta
        volume, energy, mass, kcal_per_gram = value.unbind(1)
        energy_by_amount = mass + kcal_per_gram
        return torch.stack((volume, energy, mass, kcal_per_gram, energy_by_amount), 1).clamp(-7, 9.5), delta


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    args.output.mkdir(parents=True, exist_ok=True)
    train, dev = (torch.as_tensor(value, device=device) for value in (data.train, data.val))
    fit_views, dev_views = view_ids(train), view_ids(dev)
    label = torch.as_tensor(data.classes, device=device)
    truth = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    means = truth[train].mean(0)
    old = reference_predictions(data, 'previous_plus_mesh_delta')
    best = open_ledger(INCUMBENT, data)
    anchored, outline, relief = anchor(data, args.output, device, train, label, truth)
    factor = anchored[dev_views].exp().cpu().numpy().reshape(len(dev), VIEWS, 5)[..., (0, 4)]
    replay = metrics(data, .5 * (factor + old), data.val)['selection_score']
    if abs(replay - .284016931563084) > 1.e-7:
        raise ValueError('Frozen dense anchor did not replay its development score.')
    info = {'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)), 'seed': 7,
            'train_objects': len(train), 'development_objects': len(dev), 'epochs': args.epochs,
            'anchor_sha256': read_json(args.output / 'anchor.json')['sha256'], 'test_evaluations': 0,
            'one_rgb_per_prediction': True, 'baseline_replay': replay}
    for size in args.sizes:
        seed_everything(7)
        raw, digest = encode_at_resolution(data, args.output, size, device)
        frame = model_inputs({'vision': torch.as_tensor(raw, device=device),
                              'shape': torch.cat((outline, relief, anchored), 1)}, fit_views)
        folder = args.output / f'{size}px'
        folder.mkdir(exist_ok=True)
        protocol = {**info, 'resolution': size, 'feature_sha256': digest}
        atomic_json(folder / 'protocol.json', protocol)
        model = EnergyVolumeResidual(frame['shape'].shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=.055)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.000055)
        history = []
        top = float('inf')
        for epoch in range(1, args.epochs + 1):
            model.train()
            accum, count = 0., 0
            for ix in training_batches(train, 8, 20):
                t = truth[ix // VIEWS]
                quantity, delta = model(frame['vision'][ix], frame['shape'][ix], anchored[ix])
                targets = t.clamp_min(1e-5).log()
                expected_density = targets[:, 1] - targets[:, 2]
                actual_density_from_volume = targets[:, 1] - targets[:, 0]
                estimate_density = quantity[:, 1] - quantity[:, 0]
                loss_amount = F.smooth_l1_loss(quantity[:, :3], targets, beta=.25)
                loss_density = F.smooth_l1_loss(quantity[:, 3], expected_density, beta=.25)
                v = quantity[:, (0, 1, 2, 4)].exp()
                weight = means[(0, 1, 2, 1),]
                absolute = F.smooth_l1_loss(v / weight, t[:, (0, 1, 2, 1)] / weight, beta=.07)
                volumetric = F.smooth_l1_loss(estimate_density, actual_density_from_volume, beta=.25)
                loss = loss_amount + .30 * loss_density + 1.15 * absolute + .28 * volumetric + .18 * delta.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
                opt.step()
                accum += loss.item() * len(ix)
                count += len(ix)
            scheduler.step()
            model.eval()
            with torch.inference_mode():
                q, _ = model(frame['vision'][dev_views], frame['shape'][dev_views], anchored[dev_views])
                v = q.exp().cpu().numpy().reshape(len(dev), VIEWS, 5)
            prediction = candidates({'direct': v[..., :2], 'factor': v[..., (0, 4)]}, old, best)
            scores = {name: metrics(data, estimates, data.val) for name, estimates in prediction.items()}
            choice = min(scores, key=lambda name: scores[name]['selection_score'])
            score = scores[choice]['selection_score']
            row = {'epoch': epoch, 'train_loss': accum / count, 'best_recipe': choice, 'metrics': scores}
            history.append(row)
            if score < top:
                top = score
                checkpoint, ledger = folder / 'best.pt', folder / 'best-predictions.csv'
                atomic_checkpoint(checkpoint, {'model': model.state_dict(), 'protocol': protocol, 'record': row})
                save_predictions(ledger, data, prediction[choice], data.val)
                atomic_json(folder / 'best.json', {**row, 'checkpoint_sha256': sha256(checkpoint), 'ledger_sha256': sha256(ledger)})
            atomic_json(folder / 'history.json', history)
            if epoch == 1 or epoch % 5 == 0 or top <= GATE:
                print(f'{size}px e{epoch}/{args.epochs} now={score:.3%} best={top:.3%} {choice}', flush=True)
            if top <= GATE:
                return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=45)
    parser.add_argument('--sizes', type=int, nargs='+', choices=(224, 336), default=(224, 336))
    run(parser.parse_args())
