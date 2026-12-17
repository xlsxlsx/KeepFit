"""Evaluate category-conditioned nutrient and bulk-density priors."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, seed_everything, sha256
from .metafood3d_v2_under25 import ASSETS, OUTPUT, PREPARED, SCREEN_SEED, Study, original_diagnostics


def median(weights, values):
    order = values.argsort()
    distribution = weights[..., order].cumsum(-1)
    index = (distribution < .5 * distribution[..., -1:]).sum(-1).clamp_max(len(order) - 1)
    return values[order[index]]


def peer_similarity(study, assets):
    scores = []
    for asset, width in (('imagenet-crop.npy', 768), ('spatial-texture.npy', 1280)):
        features = study.tensor(np.load(assets / asset, allow_pickle=False)[..., :width])
        color_center = features[study.data.train].mean((0, 1))
        unit = F.normalize(features - color_center, dim=-1)
        anchor = F.normalize(unit[study.data.train].mean(1), dim=-1)
        scores.append(unit[study.data.val] @ anchor.T)
    return .5 * (scores[0] + scores[1])


def run(args):
    seed_everything(SCREEN_SEED)
    study = Study.load(args.prepared, args.output)
    atomic_json(args.output / 'original-diagnostics.json', original_diagnostics(study))
    data = study.data
    volumes, energy = study.tensor(data.targets[data.train]).unbind(-1)
    grams = study.tensor(study.labels_g[data.train])
    classes = torch.as_tensor(data.classes[data.train], device=study.device)
    counts = torch.bincount(classes, minlength=len(data.labels))
    logits = study.tensor(study.logits[data.val]).masked_fill(counts == 0, float('-inf'))
    probability = (logits / .75).softmax(-1)
    soft = probability[..., classes] / counts[classes]
    top_class = logits.argmax(-1)
    hard = (classes == top_class[..., None]).float()
    texture_likelihood = peer_similarity(study, args.assets)
    peers = (torch.log(soft.clamp_min(1e-12)) + 5 * texture_likelihood).softmax(-1)
    kcal_g, grams_ml, kcal_ml = energy / grams, grams / volumes, energy / volumes
    anchor = study.tensor(study.baseline)
    base_volume, base_energy = anchor.unbind(-1)
    base_mass = study.tensor(study.mass[data.val])
    base_density = base_energy / base_mass
    plan, candidates = {}, {}

    def record(name, volume, mass, kcal, formula):
        candidates[name] = torch.stack((volume, kcal), -1).cpu().numpy(), mass.cpu().numpy()
        plan[name] = formula

    record('calibrated_reference', base_volume, base_mass, base_energy, 'Pinned reference')
    candidates['calibrated_reference'] = study.baseline, study.mass[data.val]
    for name, weights in (('class_mode', hard), ('class_posterior', soft), ('class_appearance', peers)):
        density = median(weights, kcal_g)
        bulk_density = median(weights, grams_ml)
        kcal_per_ml = median(weights, kcal_ml)
        record(f'{name}_nutrient_only', base_volume, base_mass, base_mass * (.5 * base_density + .5 * density),
               'Blend kcal/g 50:50 with the calibrated RGB reference.')
        from_volume = base_volume * bulk_density
        new_mass = torch.sqrt(from_volume * base_mass)
        new_volume = .75 * base_volume + .25 * base_mass / bulk_density
        record(f'{name}_joint_components', new_volume, new_mass, .5 * base_energy + .5 * new_mass * density,
               'Use a geometric mean for grams and a fixed 25% transfer into volume, 50% into energy.')
        record(f'{name}_kcal_per_ml', base_volume, base_mass, .5 * base_energy + .5 * base_volume * kcal_per_ml,
               'Use the training kcal/mL posterior with 50% mixture in the calibrated energy.')
    audit = {'class_top1': float(top_class.eq(torch.as_tensor(data.classes[data.val], device=study.device)[:, None]).float().mean()),
             'class_observations': {data.labels[i]: int(n) for i, n in enumerate(counts.cpu().tolist()) if n},
             'training_source_sha256': sha256(data.root / 'dataset.json')}
    atomic_json(args.output / 'prior-diagnostics.json', audit)
    study.write_stage('priors', candidates, {'source_sha256': sha256(Path(__file__)), 'arms': plan,
                      'temperature': .75, 'texture_similarity_coefficient': 5.,
                      'nutrition_source': 'Measured train-object grams, kcal, and mL',
                      'predefined_mixtures': True, 'inference': 'Single RGB and its frozen reference predictions'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    run(parser.parse_args())
