"""Compare same-view and multiview supervision from the same seed-7 model."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json
from .common import restore_random_state, seed_everything, sha256
from .metafood3d_v2_break25 import GATE, objective, training_batches, view_ids
from .metafood3d_v2_break25_dense import evaluate
from .metafood3d_v2_break25_large_tune import ANCHOR
from .metafood3d_v2_break25_paths import OUTPUT as EXPORTED
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_break25_same_rgb import OUTPUT as AUGMENTED, embed, load_member, transform
from .metafood3d_v2_break25_seeds import ASSETS, DINO_CACHE, WEIGHTS, load_encoder
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-matched-teacher-v1')
SEED = 7
ARMS = ('no-teacher', 'same-view', 'train-multiview')
ROTATIONS = ('rot-left', 'rot-right')


@torch.no_grad()
def raw_train_quantities(model, train):
    model.eval()
    logits = torch.cat([model(rows)[1] for rows in view_ids(train).split(64)])
    return logits.reshape(len(train), VIEWS, -1)


@torch.no_grad()
def dev_rotations(data, train_rows, dev_rows, device):
    rgb = torch.from_numpy(np.array(data.rgb_cache()[data.view_indices[data.val].ravel()], copy=True)).to(device)
    image_path = ASSETS / 'native-crops.npy'
    native = np.load(image_path, mmap_mode='r', allow_pickle=False)[dev_rows.cpu().numpy()]
    native = torch.as_tensor(native, device=device)
    encoder, _ = load_encoder(WEIGHTS, SEED)
    encoder = encoder.to(device).eval()
    with np.load(DINO_CACHE, allow_pickle=False) as bank:
        original = torch.as_tensor(bank['crop'][train_rows.cpu().numpy()], device=device)
    shift, scale = original.mean(0), original.std(0).clamp_min(1.e-5)
    return {name: (transform(rgb, name), ((embed(encoder, transform(native, name)) - shift) / scale).clamp(-10, 10))
            for name in ROTATIONS}


@torch.no_grad()
def average_predictions(model, dev, rotations):
    rows = view_ids(dev)
    original = model.rgb[rows].clone()
    saved = model.crop[rows].clone()
    collected = [evaluate(model, rows, len(dev))['factor']]
    try:
        for pixels, embeddings in rotations.values():
            model.rgb[rows], model.crop[rows] = pixels, embeddings
            collected.append(evaluate(model, rows, len(dev))['factor'])
    finally:
        model.rgb[rows], model.crop[rows] = original, saved
    return np.mean(collected, axis=0)


def train_arm(args, arm, data, device, targets, labels, train, dev, initial, rotation, ref, starting, teacher, contract):
    seed_everything(SEED)
    model, _ = load_member('averaged', initial, data, train, labels, targets, device)
    model.depth.requires_grad_(False)
    model.encoder.requires_grad_(False)
    model.encoder.blocks[-2:].requires_grad_(True)
    model.encoder.norm.requires_grad_(True)
    optimizer = torch.optim.AdamW([{'params': model.regressor.parameters(), 'lr': 1.2e-4},
                                   {'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': 7.e-6}],
                                  weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=2.e-6)
    params = [p for p in model.parameters() if p.requires_grad]
    means = targets[train].mean(0)
    targets_from_teacher, weight = teacher[arm], 0. if arm == 'no-teacher' else .55
    directory = args.output / arm
    directory.mkdir(parents=True, exist_ok=True)
    protocol = {**contract, 'arm': arm, 'teacher_weight': weight}
    signature = fingerprint(protocol)
    last = directory / 'last.pt'
    history, best, start = [], float('inf'), 1
    if last.exists():
        saved = torch.load(last, weights_only=True, map_location='cpu')
        if saved['signature'] != signature:
            raise ValueError('Resume protocol changed.')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        restore_random_state(saved['rng'])
        history, best, start = saved['history'], saved['best'], saved['epoch'] + 1
        del saved
    atomic_json(directory / 'protocol.json', protocol)
    if best <= GATE:
        return best
    for epoch in range(start, args.epochs + 1):
        model.train()
        accum = 0.
        for batch, ids in enumerate(training_batches(train, 3, 16)):
            original = model.rgb[ids].clone()
            if batch % 3:
                model.rgb[ids] = transform(original, ROTATIONS[(epoch + batch) % 2])
            category, log_quantity, _ = model(ids)
            model.rgb[ids] = original
            obj = ids // VIEWS
            absolute = objective(category, log_quantity, targets[obj], labels[obj], means, 1.1, 3)
            regularize = F.smooth_l1_loss(log_quantity, targets_from_teacher[ids], beta=.24)
            loss = absolute + weight * regularize
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 3., error_if_nonfinite=True)
            optimizer.step()
            accum += loss.item() * len(ids)
        schedule.step()
        prediction = np.maximum(ref + .25 * (average_predictions(model, dev, rotation) - starting), 0.)
        score = metrics(data, prediction, data.val)
        row = {'epoch': epoch, 'metrics': score, 'training_loss': accum / (len(train) * 3)}
        history.append(row)
        if score['selection_score'] < best:
            best = score['selection_score']
            checkpoint, ledger = directory / 'best.pt', directory / 'best-predictions.csv'
            atomic_checkpoint(checkpoint, {'model': model.state_dict(), 'protocol': protocol, 'record': row})
            save_predictions(ledger, data, prediction, data.val)
            atomic_json(directory / 'best.json', {**row, 'checkpoint_sha256': sha256(checkpoint), 'ledger_sha256': sha256(ledger),
                        'paired_vs_reference': paired(data, ref, prediction)})
        atomic_json(directory / 'history.json', history)
        if epoch % 4 == 0 or epoch == args.epochs or best <= GATE:
            atomic_checkpoint(last, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
                                    'rng': random_state(), 'history': history, 'epoch': epoch, 'best': best, 'signature': signature})
        print(f'{arm} epoch {epoch}/{args.epochs}: {score["selection_score"]:.5%}, best={best:.5%}', flush=True)
        if best <= GATE:
            break
    return best


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(SEED)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(split, device=device) for split in (data.train, data.val))
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    initial = read_json(EXPORTED / 'verification.json')['averaged_encoder_export']
    source = AUGMENTED / 'rotate.csv'
    record = read_json(AUGMENTED / 'results.json')
    if (record['protocol']['dataset'] != data.fingerprint or record['protocol']['anchor_sha256'] != sha256(ANCHOR)
            or record['results']['rotate']['ledger_sha256'] != sha256(source)):
        raise ValueError('Same-image rotation baseline changed.')
    ref = open_ledger(source, data)
    model, digest = load_member('averaged', initial, data, train, labels, targets, device)
    rotation = dev_rotations(data, view_ids(train), view_ids(dev), device)
    starting = average_predictions(model, dev, rotation)
    log = raw_train_quantities(model, train)
    train_ensemble = log.median(1, keepdim=True).values.expand_as(log)
    size = (len(data.objects) * VIEWS, log.shape[-1])
    same, multi = [torch.zeros(size, device=device) for _ in range(2)]
    same[view_ids(train)], multi[view_ids(train)] = log.flatten(0, 1), train_ensemble.flatten(0, 1)
    del model
    teacher = {'no-teacher': same, 'same-view': same, 'train-multiview': multi}
    contract = {'seed': SEED, 'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)), 'epochs': args.epochs,
                'student_initialization_sha256': digest, 'rotation_ledger_sha256': sha256(source), 'train_objects': len(train),
                'dev_objects': len(dev), 'test_evaluations': 0, 'images_per_prediction': 1,
                'teacher_data': 'original image rows or same training object view median from the same initialization',
                'reads_training_objects_only': True, 'fixed_replaced_component_weight': .25}
    for arm in args.arms:
        if train_arm(args, arm, data, device, targets, labels, train, dev, initial, rotation, ref, starting, teacher, contract) <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
