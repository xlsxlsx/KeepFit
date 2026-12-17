"""Fine-tune the selected seed-7 crop model with native 224 or 336 pixel inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_break25_dino_tune as crop
from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json, restore_random_state, seed_everything, sha256
from .dinov2_rgb import PATCH, PRETRAIN_GRID, WIDTH
from .metafood3d_v2_break25 import GATE, training_batches, view_ids
from .metafood3d_v2_break25_depth_readout import INCUMBENT, candidates
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_resolution import native_crop
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_break25_seeds import original_protocol, setup_model
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-crop-detail-v1')
PIXELS = Path('.cache/metafood3d-v2-break25-crop-detail')
PARENT = crop.OUTPUT / 'geometry-seed7/best.pt'


def native_pixels(data, size, folder):
    folder.mkdir(parents=True, exist_ok=True)
    pixel_path = folder / f'crops-{size}.npy'
    marker = pixel_path.with_suffix('.json')
    config = {'dataset': data.fingerprint, 'size': size, 'crop_code': sha256(Path(__file__).with_name('metafood3d_v2_break25_resolution.py'))}
    if pixel_path.exists() and marker.exists():
        stamp = read_json(marker)
        if stamp['config'] != config or stamp['sha256'] != sha256(pixel_path):
            raise ValueError('High-resolution crop cache changed.')
        return pixel_path, stamp['sha256']
    catalog = read_json(data.root / 'dataset.json')
    archive_path = Path(catalog['archive'])
    stat = archive_path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (catalog['archive_size'], catalog['archive_mtime_ns']):
        raise ValueError('Original archive changed.')
    members = [(member, crc) for row in data.objects for member, crc in zip(row['views'], row['view_crc32'], strict=True)]
    temp = pixel_path.with_suffix('.tmp.npy')
    destination = np.lib.format.open_memmap(temp, mode='w+', dtype=np.uint8, shape=(len(members), size, size, 3))
    try:
        with ZipFile(archive_path) as archive, ThreadPoolExecutor(max_workers=8) as pool:
            def decode(item):
                member, crc = item
                if f'{archive.getinfo(member).CRC:08x}' != crc:
                    raise ValueError(f'RGB revision changed for {member}.')
                with Image.open(BytesIO(archive.read(member))) as source:
                    return native_crop(source, size)

            for i, rgb in enumerate(pool.map(decode, members, buffersize=192), 1):
                destination[i - 1] = rgb
                if i % 1536 == 0 or i == len(members):
                    print(f'Native {size}px crops: {i}/{len(members)} RGB frames.', flush=True)
        destination.flush()
    finally:
        del destination
    temp.replace(pixel_path)
    digest = sha256(pixel_path)
    atomic_json(marker, {'config': config, 'sha256': digest})
    return pixel_path, digest


def change_resolution(model, device, size, image_path):
    model.images = torch.as_tensor(np.load(image_path, mmap_mode='c', allow_pickle=False), device=device)
    encoder = model.network
    grid = size // PATCH
    base = encoder.pos_embed[:, 1:].detach().float().transpose(1, 2).reshape(1, WIDTH, PRETRAIN_GRID, PRETRAIN_GRID)
    adjusted = F.interpolate(base, mode='bicubic', scale_factor=(grid + .1) / PRETRAIN_GRID, align_corners=False)
    encoder.position_224 = torch.cat((encoder.pos_embed[:, :1].detach(), adjusted.flatten(2).transpose(1, 2)), 1)


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(value, device=device) for value in (data.train, data.val))
    truth = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    mean = truth[train].mean(0)
    reference, baseline = original_protocol('geometry')
    parent_sha = sha256(PARENT)
    if parent_sha != baseline['sha256']:
        raise ValueError('Seed-7 crop checkpoint changed.')
    if args.size == 336:
        pixel_path, pixel_sha = native_pixels(data, args.size, PIXELS)
    else:
        pixel_path, pixel_sha = None, None
    model, _, (extent,) = setup_model(data, 'geometry', 7, reference, train, labels, truth, device)
    model.load_state_dict(torch.load(PARENT, map_location='cpu', weights_only=True)['model'])
    if pixel_path is not None:
        change_resolution(model, device, args.size, pixel_path)
    model.network.requires_grad_(False)
    model.network.blocks[-2:].requires_grad_(True)
    model.network.norm.requires_grad_(True)
    old = reference_predictions(data, 'previous_plus_mesh_delta')
    current = open_ledger(INCUMBENT, data)
    frames = view_ids(dev)
    anchor = crop.evaluate(model, frames, len(dev))['direct']
    start_score = metrics(data, .5 * (anchor + old), data.val)
    if args.size == 224 and abs(start_score['selection_score'] - baseline['metrics']['direct_avg']['selection_score']) > 1e-7:
        raise ValueError('The 224-pixel control did not replay the original selected checkpoint.')
    folder = args.output / f'{args.size}px'
    folder.mkdir(parents=True, exist_ok=True)
    config = {'seed': 7, 'dataset': data.fingerprint, 'resolution': args.size, 'epochs': args.epochs,
              'source_sha256': sha256(Path(__file__)), 'parent_sha256': parent_sha, 'pixels_sha256': pixel_sha,
              'train_objects': len(train), 'dev_objects': len(dev), 'test_evaluations': 0,
              'images_per_prediction': 1, 'depth_at_inference': 0, 'starting_half_history': start_score}
    signature = fingerprint(config)
    params = [{'params': [p for n, p in model.named_parameters() if not n.startswith('network.') and p.requires_grad], 'lr': .00012},
              {'params': [p for p in model.network.parameters() if p.requires_grad], 'lr': .000005}]
    optimizer = torch.optim.AdamW(params, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.000002)
    last = folder / 'last.pt'
    begin = 1
    top = float('inf')
    history = []
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            raise ValueError('Checkpoint belongs to another configuration.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        restore_random_state(state['rng'])
        begin, top, history = state['epoch'] + 1, state['top'], state['history']
        del state
    atomic_json(folder / 'protocol.json', config)
    print(f'{args.size}px original checkpoint before adjustment: {start_score["selection_score"]:.3%}', flush=True)
    for epoch in range(begin, args.epochs + 1):
        model.train()
        total, count = 0., 0
        for idx in training_batches(train, 3, 12):
            obj = idx // VIEWS
            amount = model(idx)
            current_truth = truth[obj]
            original = crop.objective(*amount, current_truth, labels[obj], extent[obj], mean, .35, 3)
            output = amount[1]
            density = F.smooth_l1_loss(output[:, 1] - output[:, 0],
                                       (current_truth[:, 1] / current_truth[:, 0]).clamp_min(.0001).log(), beta=.3)
            optimization = original + .10 * density
            optimizer.zero_grad(set_to_none=True)
            optimization.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 3., error_if_nonfinite=True)
            optimizer.step()
            total += optimization.item() * len(idx)
            count += len(idx)
        schedule.step()
        raw = crop.evaluate(model, frames, len(dev))
        evaluated = candidates(raw, old, current)
        scores = {name: metrics(data, value, data.val) for name, value in evaluated.items()}
        name = min(scores, key=lambda key: scores[key]['selection_score'])
        score = scores[name]['selection_score']
        row = {'epoch': epoch, 'best_recipe': name, 'metrics': scores, 'train_loss': total / count}
        history.append(row)
        if score < top:
            top = score
            checkpoint, ledger = folder / 'best.pt', folder / 'best-predictions.csv'
            atomic_checkpoint(checkpoint, {'model': model.state_dict(), 'config': config, 'record': row})
            save_predictions(ledger, data, evaluated[name], data.val)
            atomic_json(folder / 'best.json', {**row, 'checkpoint_sha256': sha256(checkpoint), 'ledger_sha256': sha256(ledger)})
        atomic_checkpoint(last, {'model': model.state_dict(), 'signature': signature, 'epoch': epoch,
                                 'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
                                 'history': history, 'rng': random_state(), 'top': top})
        atomic_json(folder / 'history.json', history)
        print(f'{args.size}px e{epoch}/{args.epochs} {score:.3%}, best={top:.3%} {name}', flush=True)
        if top <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--size', required=True, choices=(224, 336), type=int)
    parser.add_argument('--epochs', type=int, default=16)
    run(parser.parse_args())
