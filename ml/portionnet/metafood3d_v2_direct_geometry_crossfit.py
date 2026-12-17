"""Estimate point-cloud dimensions first and feed their sum to a quantity readout."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .common import atomic_checkpoint, atomic_json, seed_everything, sha256
from .metafood3d_v2_deep_portion_pairs import references, write_evaluation
from .metafood3d_v2_direct_geometry_labels import OUTPUT, load_geometry, scaled_kernels
from .metafood3d_v2_under25 import ASSETS, OUTPUT as PREVIOUS, PREPARED, SCRATCH, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_validation import bootstrap
from .metafood3d_v2_under30_semantics import appearance_kernel, ridge


PENALTY = .4
BLEND = .35


def image_kernels(views, outline, train, query):
    gram, cross, state = appearance_kernel(views, train, query)
    shape_g, shape_x = scaled_kernels(outline, train, query)
    return gram + .35 * shape_g, cross + .35 * shape_x, state


def fit_extents(gram, cross, area, extent, train, query):
    correction = extent[train] - .50 * area[train].mean(1)
    result, weight, bias = ridge(gram, cross, correction, gram.new_tensor([PENALTY]))
    return result[0] + .5 * area[query], (weight[0].cpu(), bias.cpu())


def run(args):
    study = Study.load(args.prepared, args.output)
    data = study.data
    seed_everything(SCREEN_SEED)
    actual, _, _, provenance = load_geometry(study, args.scratch)
    reference, ref_sha = references(study, args.assets, args.preceding)
    outline = study.tensor(study.outline)
    area = outline[..., :1]
    visuals = [study.tensor(np.load(args.assets / asset, allow_pickle=False)[..., :length])
               for asset, length in (('imagenet-crop.npy', 768), ('spatial-texture.npy', 1280))]
    extents = actual.new_zeros((len(data.objects), 3))
    extents[data.train] = actual
    estimates = actual.new_zeros((len(data.objects), VIEWS, 3))
    area_box = area.new_zeros(area.shape)
    folds = []
    # The box estimates that train the quantity head come from folds that held each object out.
    for trained, held in data.folds(SCREEN_SEED):
        gram, cross, _ = image_kernels(visuals, outline, trained, held)
        estimates[held], _ = fit_extents(gram, cross, area, extents, trained, held)
        box_offset = (extents[trained].sum(-1) - 1.5 * area[trained, :, 0].mean(1)).median()
        area_box[held] = 1.5 * area[held] + box_offset
        folds.append({'fitted_objects': len(trained), 'held_objects': [data.objects[i]['object_id'] for i in held]})
    gram, cross, appearances = image_kernels(visuals, outline, data.train, data.val)
    dev_extents, extent_weights = fit_extents(gram, cross, area, extents, data.train, data.val)
    estimates[data.val] = dev_extents
    oof_box = estimates.sum(-1, keepdim=True)
    truth = actual.sum(-1)[:, None]
    box_error = (oof_box[data.train, :, 0] - truth).abs().mean()
    area_error = (area_box[data.train, :, 0] - truth).abs().mean()
    print(f'Out-of-fold log box MAE: projected area {float(area_error):.4f}, estimated extents {float(box_error):.4f}.',
          flush=True)
    label = study.tensor(np.column_stack((data.targets[data.train, 0], study.labels_g[data.train]))).log()
    base = np.stack(reference[:2], axis=-1)
    mass = study.labels_g.copy()
    mass[data.val] = training_mass(replace(data, train=data.val))[data.val]
    cutoff = float(np.quantile(study.labels_g[data.train], .75))
    folder = args.output / 'crossfit'
    folder.mkdir(parents=True, exist_ok=True)
    regimens, validation, errors = {}, {}, {}
    for arm, scaling in (('projected_area', 1.5 * area), ('predicted_extents', oof_box)):
        goal = label - scaling[data.train].mean(1)
        prediction, coef, offset = ridge(gram, cross, goal, gram.new_tensor([PENALTY]))
        amount = (prediction[0] + scaling[data.val]).clamp(-5., 10.).exp().cpu().numpy().astype(np.float64)
        relative = np.log(amount / base)
        regimens[arm] = {'weight': coef[0].cpu(), 'bias': offset.cpu()}
        for key, strength in ((arm, 1.), (f'{arm}_blend', BLEND)):
            validation[key], errors[key] = write_evaluation(study, folder / key, relative * strength, reference, mass, cutoff)
    fitted = folder / 'readout.pt'
    atomic_checkpoint(fitted, {'extent_weights': extent_weights,
                                'appearance': [(center.cpu(), pooled.cpu()) for center, pooled in appearances],
                                'quantity_models': regimens, 'penalty': PENALTY})
    ledger = folder / 'oof-box.npz'
    np.savez_compressed(ledger, expected=truth.cpu().numpy(), estimated=oof_box[data.train, :, 0].cpu().numpy(),
                        projected_area=area_box[data.train, :, 0].cpu().numpy(), training_indices=data.train)
    atomic_json(folder / 'results.json', {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint,
                'source_sha256': sha256(Path(__file__)), 'geometry_provenance': provenance, 'normalized_reference': ref_sha,
                'validation': validation, 'row_seed_folds': folds, 'depth_or_point_cloud_used_on_development': 0,
                'penalty': PENALTY, 'fixed_blend': BLEND, 'historical_test_inference_runs': 0,
                'extent_log_box_mae': float(box_error), 'area_log_box_mae': float(area_error),
                'out_of_fold_geometry_ledger_sha256': sha256(ledger), 'model_sha256': sha256(fitted),
                'matched_comparisons': {arm: bootstrap(data, errors[ref], errors[arm])
                                        for arm, ref in (('predicted_extents', 'projected_area'),
                                                         ('predicted_extents_blend', 'projected_area_blend'))}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--scratch', type=Path, default=SCRATCH)
    parser.add_argument('--preceding', type=Path, default=PREVIOUS)
    run(parser.parse_args())
