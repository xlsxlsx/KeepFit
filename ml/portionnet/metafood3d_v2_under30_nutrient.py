"""Learn mass and energy density using training annotations and single-view RGB."""

import argparse
import hashlib
from io import BytesIO
import math
import time
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, vit_b_16

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json, restore_random_state
from .common import seed_everything, sha256
from .compare_frozen_students import load_backbones
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_smoke import XLSX_NS
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30 import mean_and_std, metrics, save_predictions
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS


def training_mass(data):
    manifest = read_json(data.root / 'dataset.json')
    with ZipFile(manifest['archive']) as archive:
        book = archive.read(manifest['audit']['workbook_member'])
    if hashlib.sha256(book).hexdigest() != manifest['audit']['workbook_sha256']:
        raise ValueError('Training nutrition table changed after dataset preparation.')
    with ZipFile(BytesIO(book)) as archive:
        sheet = ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
        strings = [''.join(t.text or '' for t in row.findall('.//m:t', XLSX_NS))
                   for row in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
    rows = sheet.findall('.//m:row', XLSX_NS)
    headers = {strings[int(c.findtext('m:v', namespaces=XLSX_NS))]: c.get('r').rstrip('0123456789')
               for c in rows[0] if c.get('t') == 's'}
    column = headers['Weight (g)']
    row_index = {int(row.get('r')): row for row in rows[1:]}
    mass = np.ones(len(data.objects), dtype=np.float32)
    for i in data.train:
        number = data.objects[i]['workbook_row']
        cell = row_index[number].find(f"m:c[@r='{column}{number}']/m:v", XLSX_NS)
        if cell is None or float(cell.text) <= 0:
            raise ValueError(f'Missing positive mass in workbook row {number}.')
        mass[i] = float(cell.text)
    return mass


class CropEncoder(nn.Module):
    def __init__(self, checkpoints):
        super().__init__()
        self.vit = vit_b_16(weights=None)
        self.vit.heads = nn.Identity()
        self.resnet = resnet18(weights=None)
        self.resnet.fc = nn.Identity()
        load_backbones(self, {k: torch.load(p, map_location='cpu', weights_only=True) for k, p in checkpoints.items()})
        self.requires_grad_(False)
        self.vit.encoder.layers[-2:].requires_grad_(True)
        self.vit.encoder.ln.requires_grad_(True)
        self.resnet.layer4.requires_grad_(True)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer('spread', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.resnet.eval()
            self.resnet.layer4.train()
        return self

    def forward(self, crop):
        rgb = crop.permute(0, 3, 1, 2).float() / 255
        if self.training:
            brightness = 1 + .20 * (torch.rand((len(rgb), 1, 1, 1), device=rgb.device) - .5)
            flip = torch.rand((len(rgb), 1, 1, 1), device=rgb.device) < .5
            rgb = torch.where(flip, rgb.flip(-1), rgb).mul(brightness).clamp_(0, 1)
        rgb = (rgb - self.mean) / self.spread
        with torch.autocast(device_type=rgb.device.type, dtype=torch.bfloat16, enabled=rgb.is_cuda):
            return torch.cat([self.vit(rgb), self.resnet(rgb)], -1).float()


class NutrientHead(nn.Module):
    def __init__(self, shape_mean, shape_std, prior):
        super().__init__()
        self.register_buffer('shape_mean', shape_mean)
        self.register_buffer('shape_std', shape_std)
        self.register_buffer('prior', prior)
        self.appearance = nn.Sequential(nn.Linear(2560, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(.25),
                                        nn.Linear(384, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(.15))
        self.geometry = nn.Sequential(nn.Linear(len(shape_mean), 48), nn.LayerNorm(48), nn.GELU())
        self.category = nn.Linear(208, len(prior))
        self.quantity = nn.Sequential(nn.Linear(208, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.15),
                                      nn.Linear(128, 3))
        nn.init.zeros_(self.quantity[-1].weight)
        nn.init.zeros_(self.quantity[-1].bias)

    def forward(self, features, shape):
        joined = torch.cat([self.appearance(features), self.geometry((shape - self.shape_mean) / self.shape_std)], -1)
        logits = self.category(joined)
        volume, mass, density = (logits.softmax(-1) @ self.prior + self.quantity(joined)).unbind(-1)
        scale = 1.5 * shape[:, 0]
        logs = torch.stack([volume + scale, mass + density + scale, mass + scale, density], -1).clamp(-6, 9)
        return logits, logs


def class_prior(labels, targets, shape, train, classes):
    volume, energy, mass = targets[train].log().unbind(-1)
    scale = 1.5 * shape[train, :, 0].mean(1)
    corrections = torch.stack([volume - scale, mass - scale, energy - mass], -1)
    membership = F.one_hot(labels[train], classes).float()
    return (membership.T @ corrections + .5 * corrections.median(0).values) / (membership.sum(0)[:, None] + .5)


@torch.inference_mode()
def evaluate(data, head, encoder, views, full, shape, val_images, labels, batch_size):
    head.eval()
    if encoder is not None:
        encoder.eval()
    logits, records = [], []
    for selected in val_images.split(batch_size):
        crop = views[selected] if encoder is None else encoder(views[selected])
        classification, logs = head(unit_chunks(torch.cat([crop, full[selected]], -1)), shape[selected])
        logits.append(classification.argmax(-1))
        records.append(logs[:, :2].exp())
    prediction = torch.cat(records).cpu().numpy().reshape(len(data.val), VIEWS, 2)
    validation = metrics(data, prediction, data.val)
    validation['top1'] = float(torch.cat(logits).eq(labels[val_images // VIEWS]).float().mean())
    return validation, prediction


def group_pairs(objects):
    views = torch.rand((len(objects), VIEWS), device=objects.device).argsort(1)
    images = (objects[:, None] * VIEWS + views).reshape(-1, 2)
    return images[torch.randperm(len(images), device=images.device)].flatten()


def loss(logits, prediction, targets, labels):
    expected = targets.log()
    log_targets = torch.cat([expected, expected[:, 1:2] - expected[:, 2:3]], -1)
    amount = F.smooth_l1_loss(prediction[:, :2], log_targets[:, :2], beta=.25)
    nutrition = F.smooth_l1_loss(prediction[:, 2:], log_targets[:, 2:], beta=.20)
    pair = F.smooth_l1_loss(prediction[::2], prediction[1::2], beta=.25)
    return .40 * F.cross_entropy(logits, labels, label_smoothing=.05) + amount + .35 * nutrition + .12 * pair


def train(data, args, device, arm, head, encoder, inputs, shape, targets, configuration, epochs, batch_size):
    path = args.output / 'runs' / arm
    path.mkdir(parents=True, exist_ok=True)
    views, full, labels = inputs
    train_objects = torch.as_tensor(data.train, device=device)
    val_objects = torch.as_tensor(data.val, device=device)
    val_images = (val_objects[:, None] * VIEWS + torch.arange(VIEWS, device=device)).flatten()
    shape = shape.flatten(0, 1)
    groups = [{'params': head.parameters(), 'lr': .0008}]
    if encoder is not None:
        groups.append({'params': [p for p in encoder.parameters() if p.requires_grad], 'lr': .000035})
    optimizer = torch.optim.AdamW(groups, weight_decay=.02)
    updates = math.ceil(len(data.train) * VIEWS / batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g['lr'] for g in groups],
                                                   epochs * updates, pct_start=.15)
    config = {**configuration, 'arm': arm, 'epochs': epochs, 'batch_size': batch_size,
              'loss': {'classification': .40, 'log_quantities': 1., 'log_mass_and_density': .35, 'paired_views': .12},
              'rgb_layers_trainable': 'ViT last two layers and normalization, ResNet layer4' if encoder else 'none'}
    stamp = fingerprint(config)
    last, best = path / 'last.pt', path / 'best.pt'
    history, start, best_score = [], 0, float('inf')
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['config_fingerprint'] != stamp:
            raise ValueError(f'Configuration differs from the saved run {arm}.')
        head.load_state_dict(state['head'])
        if encoder is not None:
            encoder.load_state_dict(state['encoder'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        restore_random_state(state['rng'])
        history, start, best_score = state['history'], state['epoch'], state['best_score']
        del state
    atomic_json(path / 'config.json', config)
    for epoch in range(start + 1, epochs + 1):
        head.train()
        if encoder is not None:
            encoder.train()
        began = time.perf_counter()
        total = torch.zeros((), device=device)
        images = group_pairs(train_objects)
        for selected in images.split(batch_size):
            objects = selected // VIEWS
            crop = views[selected] if encoder is None else encoder(views[selected])
            features = unit_chunks(torch.cat([crop, full[selected]], -1))
            logits, prediction = head(features, shape[selected])
            batch_loss = loss(logits, prediction, targets[objects], labels[objects])
            optimizer.zero_grad(set_to_none=True)
            batch_loss.backward()
            nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], 3., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total += batch_loss.detach() * len(selected)
        validation, _ = evaluate(data, head, encoder, views, full, shape, val_images, labels, batch_size)
        entry = {'epoch': epoch, 'train_loss': float(total / len(images)), 'validation': validation,
                 'optimizer_updates': updates * epoch, 'seconds': time.perf_counter() - began}
        history.append(entry)
        weights = {'head': head.state_dict(), 'encoder': encoder.state_dict() if encoder is not None else None}
        if validation['selection_score'] < best_score:
            best_score = validation['selection_score']
            atomic_checkpoint(best, {**weights, 'config': config, 'best': entry})
        atomic_checkpoint(last, {**weights, 'config_fingerprint': stamp, 'epoch': epoch, 'history': history,
                                 'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
                                 'rng': random_state(), 'best_score': best_score})
        atomic_json(path / 'history.json', history)
        print(f"{arm} epoch {epoch}/{epochs} score {validation['selection_score']:.6f}, best {best_score:.6f}, "
              f"volume {validation['volume_mae_ml']:.2f}, energy {validation['energy_mae_kcal']:.2f}.", flush=True)
    state = torch.load(best, map_location='cpu', weights_only=True)
    head.load_state_dict(state['head'])
    if encoder is not None:
        encoder.load_state_dict(state['encoder'])
    result, predictions = evaluate(data, head, encoder, views, full, shape, val_images, labels, batch_size)
    if abs(result['selection_score'] - state['best']['validation']['selection_score']) > 1e-6:
        raise ValueError('The selected checkpoint does not replay the recorded score.')
    save_predictions(path / 'validation-rgb-predictions.csv', data, predictions, data.val)
    summary = {'arm': arm, 'seed': configuration['seed'], 'validation': result, 'best_epoch': state['best']['epoch'],
               'best_checkpoint_sha256': sha256(best), 'last_checkpoint_sha256': sha256(last)}
    atomic_json(path / 'summary.json', summary)
    return summary


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths = [args.assets / f'imagenet-{view}.npy' for view in ('crop', 'full')]
    crop, full = (torch.as_tensor(np.load(p, allow_pickle=False), device=device).flatten(0, 1) for p in paths)
    labels = torch.as_tensor(data.classes, device=device)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    center, spread = mean_and_std(shape[data.train])
    prior = class_prior(labels, targets, shape, data.train, len(data.labels))
    head = NutrientHead(center, spread, prior).to(device)
    configuration = {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'gate': GATE,
                     'source_sha256': sha256(Path(__file__)), 'embeddings_sha256': {p.name: sha256(p) for p in paths}}
    frozen = train(data, args, device, 'factorized_frozen', head, None, (crop, full, labels), shape, targets,
                   configuration, args.frozen_epochs, 128)
    result = [frozen]
    if frozen['validation']['selection_score'] > GATE and args.tune_epochs:
        seed_everything(SCREEN_SEED)
        checkpoints = {key: WEIGHTS / Path(weight.url).name for key, weight in BACKBONES.items()}
        encoder = CropEncoder(checkpoints).to(device)
        crop_path = args.assets / 'native-crops.npy'
        raw_crops = torch.from_numpy(np.load(crop_path, mmap_mode='c', allow_pickle=False)).to(device)
        crop_config = {**configuration, 'initial_head_sha256': frozen['best_checkpoint_sha256'],
                       'native_crops_sha256': sha256(crop_path), 'encoder_sha256': {k: sha256(p) for k, p in checkpoints.items()}}
        result.append(train(data, args, device, 'factorized_tuned', head, encoder, (raw_crops, full, labels), shape, targets,
                            crop_config, args.tune_epochs, args.tune_batch_size))
    atomic_json(args.output / 'nutrient-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': result})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--frozen-epochs', type=int, default=40)
    parser.add_argument('--tune-epochs', type=int, default=18)
    parser.add_argument('--tune-batch-size', type=int, default=48)
    args = parser.parse_args()
    if args.frozen_epochs < 1 or args.tune_epochs < 0 or args.tune_batch_size < 2 or args.tune_batch_size % 2:
        parser.error('Use a positive frozen budget, nonnegative tune budget, and a positive even batch size.')
    run(args)
