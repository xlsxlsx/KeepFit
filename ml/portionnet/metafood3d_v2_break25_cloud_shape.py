"""Use rotation-invariant 3D shape statistics to supervise a single-RGB readout."""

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


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-cloud-shape-v1')
REF = Path('research/portionnet/metafood3d-v2-seed7-ecustfd-density-v1/metaf-direct.csv')
SEED = 7
ARMS = {'no-shape': 0., 'cloud-shape': .50}
QUANTILES = (.10, .25, .50, .75, .90)


def descriptors(data, device):
    geometry = data.root / 'geometry.npz'
    digest = sha256(geometry)
    if digest != read_json(data.root / 'dataset.json')['cache_sha256'][geometry.name]:
        raise ValueError('Original point-cloud cache changed.')
    train = data.view_indices[data.train, 0] // VIEWS
    with np.load(geometry, allow_pickle=False) as f:
        cloud = f['points'][train].astype(np.float64)
        extent = f['extents'][train].astype(np.float64)
    sizes = np.median(extent / np.ptp(cloud, axis=1), axis=1)
    points = cloud * sizes[:, None, None]
    moments = points.transpose(0, 2, 1) @ points / points.shape[1]
    principal_scale = np.sqrt(np.linalg.eigvalsh(moments).clip(1.e-14))
    # Fixed vertex positions are sampled only from each training cloud. Distances are orientation invariant.
    sub = points[:, ::8]
    left, right = np.triu_indices(sub.shape[1], 1)
    distance = np.linalg.norm(sub[:, left] - sub[:, right], axis=2)
    radial = np.linalg.norm(points, axis=2)
    scale_axes = np.sort(extent, axis=1)
    components = [scale_axes, principal_scale, np.quantile(distance, QUANTILES, axis=1).T,
                  np.quantile(radial, QUANTILES, axis=1).T]
    values = np.log(np.concatenate(components, axis=1).clip(1.e-8)).astype(np.float32)
    out = np.zeros((len(data.objects), values.shape[1]), np.float32)
    out[data.train] = (values - values.mean(0)) / values.std(0).clip(.05)
    if not np.isfinite(out).all():
        raise ValueError('Training cloud descriptors must be finite.')
    return torch.as_tensor(out, device=device), digest


class CloudRegressor(nn.Module):
    def __init__(self, reference, n_labels, depth_width):
        super().__init__()
        self.parent = reference
        n_in = n_labels + reference.outline.shape[1] + 11
        self.shared = nn.Sequential(nn.Linear(n_in, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.16))
        self.cloud = nn.Linear(128, depth_width)
        self.adjust = nn.Sequential(nn.Linear(128 + depth_width, 88), nn.LayerNorm(88), nn.GELU(), nn.Linear(88, 4))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, index):
        cls, amount, depth = self.parent(index)
        shape = self.parent.outline[index]
        head = self.parent.regressor
        normalized = ((shape - head.shape_mean) / head.shape_std).clamp(-8, 8)
        frame = self.parent.rgb[index].amax(-1) > 2
        foreground = F.avg_pool2d(frame.float().unsqueeze(1), 14).flatten(1) > .55
        mean = (depth * foreground).sum(1) / foreground.sum(1).clamp_min(1)
        std = ((depth - mean[:, None]).square() * foreground).sum(1) / foreground.sum(1).clamp_min(1)
        local = F.adaptive_avg_pool2d(depth.reshape(-1, 1, 16, 16), (2, 2)).flatten(1)
        spatial = torch.cat((mean[:, None], std.clamp_min(1.e-5).sqrt()[:, None], local), dim=1)
        vector = torch.cat((cls, normalized, amount, spatial), dim=1)
        hidden = self.shared(vector)
        cloud = self.cloud(hidden)
        delta = .45 * self.adjust(torch.cat((hidden, cloud), 1)).tanh()
        volume, energy, mass, density = (amount[:, :4] + delta).unbind(1)
        return cls, torch.stack((volume, energy, mass, density, mass + density), 1).clamp(-7, 9.5), cloud


def train(args, arm, data, fit, dev, truth, labels, target, ref, initial, config):
    seed_everything(SEED)
    parent, _ = load_member('averaged', initial, data, fit, labels, truth, fit.device)
    parent.requires_grad_(False)
    parent.encoder.blocks[-1:].requires_grad_(True)
    parent.encoder.norm.requires_grad_(True)
    means = truth[fit].mean(0)
    rows = view_ids(dev)
    origin = evaluate(parent, rows, len(dev))['factor']
    model = CloudRegressor(parent, len(data.labels), target.shape[1]).to(fit.device)
    opt = torch.optim.AdamW([{'params': [p for p in parent.encoder.parameters() if p.requires_grad], 'lr': 4.e-6},
                             {'params': [*model.adjust.parameters(), *model.shared.parameters(), *model.cloud.parameters()],
                              'lr': 4.5e-4}], weight_decay=.045)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=2.e-6)
    arm_dir = args.output / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    protocol = {**config, 'arm': arm, 'point_cloud_loss_weight': ARMS[arm]}
    atomic_json(arm_dir / 'protocol.json', protocol)
    history = []
    highest = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        parent.eval()
        sums = np.zeros(2)
        for ids in training_batches(fit, 3, 16):
            which = ids // VIEWS
            cls, q, shape = model(ids)
            aux = F.smooth_l1_loss(shape, target[which], beta=.35)
            absolute = objective(cls, q, truth[which], labels[which], means, 1.3, 3)
            loss = absolute + ARMS[arm] * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            opt.step()
            sums += np.array((loss.item(), aux.item())) * len(ids)
        schedule.step()
        model.eval()
        with torch.inference_mode():
            raw = torch.cat([model(ids)[1].exp().cpu() for ids in rows.split(64)]).numpy().reshape(len(dev), VIEWS, 5)
        pred = np.maximum(ref + .25 * (raw[..., (0, 4)] - origin), 0.)
        scores = metrics(data, pred, data.val)
        score = scores['selection_score']
        row = {'epoch': epoch, 'metrics': scores, 'train_total_and_descriptor_loss': (sums / (len(fit) * 3)).tolist()}
        history.append(row)
        if score < highest:
            highest = score
            path, table = arm_dir / 'best.pt', arm_dir / 'best-predictions.csv'
            save_predictions(table, data, pred, data.val)
            atomic_checkpoint(path, {'model': model.state_dict(), 'protocol': protocol, 'record': row})
            atomic_json(arm_dir / 'best.json', {**row, 'checkpoint_sha256': sha256(path), 'ledger_sha256': sha256(table),
                        'paired_vs_reference': paired(data, ref, pred)})
        atomic_json(arm_dir / 'history.json', history)
        print(f'{arm} epoch {epoch}/{args.epochs}: {score:.5%}, best={highest:.5%}', flush=True)
        if highest <= GATE:
            break
    return highest


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(SEED)
    data = Development.load(PREPARED)
    device = torch.device('cuda')
    fit, dev = (torch.as_tensor(split, device=device) for split in (data.train, data.val))
    truth = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    target, digest = descriptors(data, device)
    initial = read_json(EXPORTED / 'verification.json')['averaged_encoder_export']
    winner = read_json(REF.parent / 'results.json')['candidates']['metaf-direct']
    if sha256(REF) != winner['ledger_sha256']:
        raise ValueError('Locked seed-7 reference ledger changed.')
    reference = open_ledger(REF, data)
    protocol = {'dataset': data.fingerprint, 'seed': SEED, 'source_sha256': sha256(Path(__file__)), 'epochs': args.epochs,
                'reference_sha256': sha256(REF), 'point_cloud_cache_sha256': digest,
                'initial_checkpoint_sha256': initial['checkpoint_sha256'], 'dimension': target.shape[1],
                'test_evaluations': 0, 'images_per_prediction': 1, 'training_point_cloud_objects': len(fit),
                'dev_point_cloud_objects': 0, 'geometry_source': 'native-coordinate extents and orientation-invariant distance quantiles'}
    for arm in args.arms:
        if train(args, arm, data, fit, dev, truth, labels, target, reference, initial, protocol) <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=list(ARMS))
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
