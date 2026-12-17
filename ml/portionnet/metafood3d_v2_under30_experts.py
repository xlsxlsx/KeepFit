"""Keep the energy-density predictor independent of projected size."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import atomic_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, foreground_cache, mean_and_std
from .metafood3d_v2_under30_nutrient import class_prior, train, training_mass
from .metafood3d_v2_under30_rgb import ASSETS


class PortionExperts(nn.Module):
    def __init__(self, shape_mean, shape_std, prior, scale_jitter):
        super().__init__()
        self.register_buffer('shape_mean', shape_mean)
        self.register_buffer('shape_std', shape_std)
        self.register_buffer('prior', prior)
        self.scale_jitter = scale_jitter
        self.semantic = nn.Sequential(nn.Linear(1280, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(.25),
                                      nn.Linear(384, 144), nn.LayerNorm(144), nn.GELU(), nn.Dropout(.20))
        self.category = nn.Linear(144, len(prior))
        self.density = nn.Sequential(nn.Linear(144, 64), nn.GELU(), nn.Linear(64, 1))
        self.full_frame = nn.Sequential(nn.Linear(1280, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.30))
        self.outline = nn.Sequential(nn.Linear(len(shape_mean), 48), nn.LayerNorm(48), nn.GELU())
        self.amount = nn.Sequential(nn.Linear(288, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.18), nn.Linear(96, 2))
        for head in (self.density, self.amount):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, embedding, outline):
        semantic = self.semantic(embedding[:, :1280])
        logits = self.category(semantic)
        prior = logits.softmax(-1) @ self.prior
        # No full-frame features or projected dimensions enter the energy-density head.
        density = self.density(semantic) + prior[:, 2:3]
        full = self.full_frame(embedding[:, 1280:])
        zoom = outline.new_zeros((len(outline), 1))
        if self.scale_jitter and self.training:
            zoom = (torch.rand_like(zoom) * 2 - 1) * self.scale_jitter
            outline = outline.clone()
            outline[:, [0, 6, 7]] += 2 * zoom
            outline[:, [1, 2, 4]] += zoom
            origin = outline.new_tensor([0., .5])
            outline[:, 9:11] = (outline[:, 9:11] - origin) * zoom.exp() + origin
            full = full * (torch.rand_like(zoom) > .35)
        shape = self.outline((outline - self.shape_mean) / self.shape_std)
        amount = self.amount(torch.cat([semantic, full, shape], -1)) + prior[:, :2]
        # The synthetic portion changes by the cube of the zoom. Return predictions at the original scale.
        volume, mass = (1.5 * outline[:, :1] + amount - 3 * zoom).split(1, dim=-1)
        return logits, torch.cat([volume, mass + density, mass, density], -1).clamp(-6, 9)


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths = [args.assets / f'imagenet-{view}.npy' for view in ('crop', 'full')]
    crop, full = [torch.as_tensor(np.load(p, allow_pickle=False), device=device).flatten(0, 1) for p in paths]
    labels = torch.as_tensor(data.classes, device=device)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    mean, spread = mean_and_std(shape[data.train])
    prior = class_prior(labels, targets, shape, data.train, len(data.labels))
    baseline = {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'gate': GATE,
                'model': 'PortionExperts', 'source_sha256': sha256(Path(__file__)),
                'shared_training_sha256': sha256(Path(__file__).with_name('metafood3d_v2_under30_nutrient.py')),
                'features_sha256': {p.name: sha256(p) for p in paths}}
    results = []
    for arm, jitter in (('separate_density', 0.), ('separate_density_scale_jitter', .35)):
        seed_everything(SCREEN_SEED)
        model = PortionExperts(mean, spread, prior, jitter).to(device)
        result = train(data, args, device, arm, model, None, (crop, full, labels), shape, targets,
                       {**baseline, 'log_zoom_bound': jitter}, args.epochs, 128)
        results.append(result)
        if result['validation']['selection_score'] <= GATE:
            break
    atomic_json(args.output / 'experts-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=40)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
