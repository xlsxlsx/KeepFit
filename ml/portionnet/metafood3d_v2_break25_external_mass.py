"""Compare external weighed rendered food against matched internal mass supervision."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25 import GATE, objective, training_batches, view_ids
from .metafood3d_v2_break25_dense import evaluate
from .metafood3d_v2_break25_paths import OUTPUT as EXPORTED
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_break25_same_rgb import load_member
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-external-mass-v1')
EXTERNAL = Path('data/prepared/nutritionverse-3d-pilot-v1/renders.npz')
REF = Path('research/portionnet/metafood3d-v2-seed7-moge3-dense-compare-v1/dense3-over-base2.csv')
SEED = 7
ARMS = ('local-heavy', 'independent-heavy')


def training_auxiliary(data, archive, mass, device):
    digest = sha256(archive)
    manifest = read_json(archive.with_name('manifest.json'))
    if (manifest.get('metafood_fingerprint', manifest.get('dataset')) != data.fingerprint
            or manifest['render_bundle_sha256'] != digest):
        raise ValueError('Independent RGB bundle does not match its signed provenance.')
    with np.load(archive, allow_pickle=False) as source:
        rgb, weights, classes, ids = (source[k] for k in ('rgb', 'mass_g', 'classes', 'ids'))
    if (rgb.ndim != 5 or rgb.dtype != np.uint8 or rgb.shape[2:] != (224, 224, 3) or not 1 <= rgb.shape[1] <= VIEWS
            or len(set(ids)) != len(rgb) or len(set(ids)) < 4 or weights.shape != (len(rgb),)
            or classes.shape != weights.shape or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError('Expected at least four independent, provenance-checked food items.')
    view_count = rgb.shape[1]
    local = []
    # Pick comparable training portions from the same category, without any development or reserve labels.
    for label, grams in zip(classes, weights, strict=True):
        group = data.train[data.classes[data.train] == data.labels.index(str(label))]
        if not len(group):
            raise ValueError(f'No same-category training control for {label}.')
        nearest = np.abs(np.log(mass[group]) - np.log(grams)).argmin()
        local.append(int(group[nearest]))
    original = data.rgb_cache()[data.view_indices[np.asarray(local)][:, :view_count]].copy()
    pairs = {'local-heavy': (original, mass[local]), 'independent-heavy': (rgb, weights)}
    output = {}
    for name, (images, y) in pairs.items():
        output[name] = torch.as_tensor(images, device=device).flatten(0, 1), torch.as_tensor(y, device=device).repeat_interleave(view_count)
    return output, {'archive_sha256': digest, 'manifest_sha256': sha256(archive.with_name('manifest.json')),
                    'images_per_external_object': view_count, 'external_ids': ids.tolist(), 'matched_internal_ids': local}


def auxiliary_loss(parent, head, rgb, expected, training_mean):
    feature = parent.encoder(rgb)[:, :768]
    area = (rgb.amax(-1) > 2).float().mean((1, 2)).clamp_min(1.e-5).log()
    estimate = head(torch.cat((feature, area[:, None]), dim=1)).squeeze(1).clamp(-5., 4.)
    target = (expected / training_mean).clamp_min(1.e-4)
    return F.smooth_l1_loss(estimate, target.log(), beta=.24) + .65 * F.smooth_l1_loss(estimate.exp(), target, beta=.14)


def train(args, arm, data, train, dev, truth, labels, pool, reference, start, protocol):
    seed_everything(SEED)
    device = train.device
    model, _ = load_member('averaged', start, data, train, labels, truth, device)
    model.depth.requires_grad_(False)
    model.encoder.requires_grad_(False)
    model.encoder.blocks[-2:].requires_grad_(True)
    model.encoder.norm.requires_grad_(True)
    auxiliary = nn.Sequential(nn.Linear(769, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 1)).to(device)
    opt = torch.optim.AdamW([{'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': 7.e-6},
                             {'params': model.regressor.parameters(), 'lr': 8.e-5},
                             {'params': auxiliary.parameters(), 'lr': 3.e-4}], weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=2.e-6)
    gradient = [p for p in (*model.parameters(), *auxiliary.parameters()) if p.requires_grad]
    means = truth[train].mean(0)
    frames = view_ids(dev)
    initial = evaluate(model, frames, len(dev))['factor']
    images, weights = pool
    picker = torch.Generator(device=device).manual_seed(SEED)
    directory = args.output / arm
    directory.mkdir(parents=True, exist_ok=True)
    info = {**protocol, 'arm': arm, 'auxiliary_weight': .22}
    atomic_json(directory / 'protocol.json', info)
    history = []
    best = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        auxiliary.train()
        totals = np.zeros(2)
        batches = 0
        for rows in training_batches(train, 3, 16):
            obj = rows // VIEWS
            cls, quantity, _ = model(rows)
            selected = torch.randint(len(images), (8,), generator=picker, device=device)
            supervised = objective(cls, quantity, truth[obj], labels[obj], means, 1.1, 3)
            help_mass = auxiliary_loss(model, auxiliary, images[selected], weights[selected], means[2])
            combined = supervised + .22 * help_mass
            opt.zero_grad(set_to_none=True)
            combined.backward()
            nn.utils.clip_grad_norm_(gradient, 3., error_if_nonfinite=True)
            opt.step()
            totals += np.array([supervised.item(), help_mass.item()])
            batches += 1
        schedule.step()
        raw = evaluate(model, frames, len(dev))['factor']
        estimate = np.maximum(reference + .25 * (raw - initial), 0.)
        measured = metrics(data, estimate, data.val)
        score = measured['selection_score']
        row = {'epoch': epoch, 'metrics': measured, 'training_losses': (totals / batches).tolist()}
        history.append(row)
        if score < best:
            best = score
            ckpt, ledger = directory / 'best.pt', directory / 'best-predictions.csv'
            atomic_checkpoint(ckpt, {'model': model.state_dict(), 'auxiliary': auxiliary.state_dict(), 'record': row, 'protocol': info})
            save_predictions(ledger, data, estimate, data.val)
            atomic_json(directory / 'best.json', {**row, 'paired_vs_anchor': paired(data, reference, estimate),
                        'checkpoint_sha256': sha256(ckpt), 'ledger_sha256': sha256(ledger)})
        atomic_json(directory / 'history.json', history)
        print(f'{arm} e{epoch}/{args.epochs} {score:.5%} best={best:.5%}', flush=True)
        if best <= GATE:
            break
    return best


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(SEED)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train_ids, dev_ids = (torch.as_tensor(x, device=device) for x in (data.train, data.val))
    mass = training_mass(data)
    truth = torch.as_tensor(np.column_stack((data.targets, mass)), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    pool, provenance = training_auxiliary(data, args.external, mass, device)
    start = read_json(EXPORTED / 'verification.json')['averaged_encoder_export']
    source = read_json(REF.parent / 'results.json')
    if sha256(REF) != source['candidates']['dense3-over-base2']['ledger_sha256']:
        raise ValueError('Seed-7 reference ledger changed.')
    anchor = open_ledger(REF, data)
    config = {'dataset': data.fingerprint, 'seed': SEED, 'epochs': args.epochs, 'source_sha256': sha256(Path(__file__)),
              'parent_sha256': start['checkpoint_sha256'], 'reference_sha256': sha256(REF),
              'external_supervision': 'specimen grams only', 'external_provenance': provenance,
              'development_external_images': 0, 'images_per_prediction': 1, 'test_evaluations': 0}
    for arm in ARMS:
        if train(args, arm, data, train_ids, dev_ids, truth, labels, pool[arm], anchor, start, config) <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--external', type=Path, default=EXTERNAL)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=10)
    run(parser.parse_args())
