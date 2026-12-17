"""Test an image-level vessel guard and region residuals on the calibrated model."""

import argparse
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_validation import density_design, residual
from .metafood3d_v2_regions import ASSETS, BATCH, OUTPUT, PREPARED, SAM_ASSETS
from .metafood3d_v2_regions import encode, label_views, mask_audit, pooled_features, probability
from .metafood3d_v2_portion_difference import CALIBRATION, load_reference, validation_summary
from .metafood3d_v2_under30 import Development, OUTPUT as REFERENCE, SCREEN_SEED, VIEWS
from .metafood3d_v2_under30 import foreground_cache, mean_and_std, save_predictions
from .metafood3d_v2_under30_components import predict as predict_amounts
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rebalance import crop_embeddings
from .metafood3d_v2_validation import bootstrap, independent_metrics, read_ledger
from .metafood3d_v2_under30_semantics import appearance_kernel, ridge
from .nutrition5k_sam2_foreground import dependencies


EPOCHS = 10
TRAIN_BATCH = 128
LEARNING_RATE = .0004
LOG_BOUND = .22
GUARD_RIDGE = .7
GUARD_START = .35
GUARD_WIDTH = .4
ARMS = {'foreground': (0, 0), 'food_unguarded': (1, 1), 'food_guarded': (2, 2), 'food_and_vessel_guarded': (2, 3)}


def restore_segmenter(path, device):
    state = torch.load(path, weights_only=True, map_location=device)
    center, spread = state['center'], state['spread']
    head = nn.Sequential(nn.Linear(len(center), 64), nn.GELU(), nn.Dropout(.1),
                         nn.Linear(64, 1)).to(device).eval()
    head.load_state_dict(state['head'])
    return head, center, spread


def presence_rows(data, rows, partitions, extra):
    by_id = {row['object_id']: i for i, row in enumerate(data.objects)}
    train = set(data.train)
    labels = {i: int(row['kind'] != 'visible_food_only') for i, row in rows.items()}
    fit = {i for i, row in rows.items() if row['partition'] == 'mask_fit'}
    for obj in read_json(extra)['objects']:
        index = by_id[obj['object_id']]
        if index not in train or index in partitions:
            raise ValueError('Extra guard objects must be distinct and train-only.')
        for view in obj['views']:
            i = index * VIEWS + view
            if not 0 <= view < VIEWS or i in labels:
                raise ValueError('Invalid extra guard image.')
            labels[i] = 0
            fit.add(i)
    return labels, np.asarray(sorted(fit))


@torch.no_grad()
def fit_guard(encoder, pixels, fit, labels, device):
    pooled = []
    for indices in np.array_split(fit, (len(fit) + BATCH - 1) // BATCH):
        dense, support = encode(encoder, pixels[indices], device)
        z = support.flatten(1)
        pooled.append(((z[:, None] @ dense.flatten(1, 2)) / z.sum(-1)[:, None, None].clamp_min(1e-6)))
    features = torch.cat(pooled)
    target = features.new_tensor([labels[i] for i in fit])[:, None]
    idx = np.arange(len(fit))
    gram, cross, states = appearance_kernel([features], idx, idx)
    _, weights, offset = ridge(gram, cross, target, features.new_tensor([GUARD_RIDGE]))
    center, anchors = states[0]
    return center, anchors, weights[0, :, 0], offset[0]


def guard_score(vectors, guard):
    center, anchors, weights, offset = guard
    similarity = F.normalize(vectors - center, dim=-1) @ anchors.T
    kernel = .5 * similarity + torch.exp(3 * (similarity - 1)) + torch.exp(9 * (similarity - 1))
    return (kernel @ weights + offset).clamp(0., 1.)


@torch.no_grad()
def extract(encoder, pixels, data, segmenter, guard, audit_keys, device):
    appearance, geometry, scores, audit = [], [], [], {}
    for start in range(0, len(pixels), BATCH):
        dense, support = encode(encoder, pixels[start:start + BATCH], device)
        p = probability(segmenter, dense)
        base, base_shape = pooled_features(dense, support, p)
        score = guard_score(base[:, 0], guard)
        strength = ((score - GUARD_START) / GUARD_WIDTH).clamp(0., 1.)
        food = 1. - strength[:, None, None] * (1. - p)
        guarded, guarded_shape = pooled_features(dense, support, food)
        appearance.append(torch.cat([base[:, :2], guarded[:, 1:]], dim=1).cpu().numpy())
        geometry.append(torch.cat([base_shape[:, :2], guarded_shape[:, 1:]], dim=1).cpu().numpy())
        scores.append(score.cpu().numpy())
        for pos in audit_keys:
            if start <= pos < start + len(p):
                audit[pos] = food[pos - start].cpu().numpy()
    counts = len(data.objects), VIEWS
    return (np.concatenate(appearance).reshape(*counts, 4, -1), np.concatenate(geometry).reshape(*counts, 4, -1),
            np.concatenate(scores).reshape(*counts), audit)


@torch.inference_mode()
def reference_volume(args, data, shape, device):
    """Replay the two original volume heads for training and development images."""
    prior = read_json(REFERENCE / 'components-results.json')['source_weights']
    scale_path = REFERENCE / 'runs/deeper_scale_head/best.pt'
    texture_path = REFERENCE / 'runs/texture_pooling/best.pt'
    paths = {'scale': scale_path, 'texture': texture_path,
             'spatial_projection': REFERENCE / 'spatial-projection.pt',
             'texture_projection': REFERENCE / 'texture_pooling-projection.pt'}
    hashes = {name: sha256(path) for name, path in paths.items()}
    if hashes['scale'] != prior['deeper_scale_head'] or hashes['texture'] != prior['texture_pooling']:
        raise ValueError('The original volume ensemble weights changed.')
    query = indices(np.arange(len(data.objects)), device)
    model = torch.load(scale_path, weights_only=True, map_location='cpu')
    encoder = model['encoder'] if model.get('encoder') is not None else torch.load(
        REFERENCE / 'runs/spatial_crop_deeper/best.pt', weights_only=True, map_location='cpu')['encoder']
    crop, full = crop_embeddings(args, data, device, paths['spatial_projection'], encoder)
    scale = predict_amounts(model['head'], crop, full, shape, query, device)[..., 0]
    del model, encoder, crop, full
    projection = torch.load(paths['texture_projection'], weights_only=True, map_location=device)
    spatial = torch.as_tensor(np.load(args.assets / 'spatial-texture.npy', allow_pickle=False), device=device)
    crop = torch.as_tensor(np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False)[..., :768], device=device)
    full = torch.as_tensor(np.load(args.assets / 'imagenet-full.npy', allow_pickle=False), device=device).flatten(0, 1)
    projected = ((spatial - projection['mean']) / projection['std']) @ projection['basis']
    crop = torch.cat([crop, projected], dim=-1).flatten(0, 1)
    texture_model = torch.load(texture_path, weights_only=True, map_location='cpu')
    texture = predict_amounts(texture_model['head'], crop, full, shape, query, device)[..., 0]
    return (scale + texture) / 2, hashes


def reference_amounts(data, volume):
    baseline, mass, _ = load_reference(data)
    with np.load(CALIBRATION / 'incumbent.npz', allow_pickle=False) as cache:
        amounts = cache['amounts'].astype(np.float64)
        logits = cache['logits'].astype(np.float64)
    if not np.array_equal(amounts[data.val, :, 2], mass):
        raise ValueError('The checkpoint mass does not replay.')
    probabilities = np.exp(logits - logits.max(-1, keepdims=True))
    probabilities /= probabilities.sum(-1, keepdims=True)
    calibrator = torch.load(CALIBRATION / 'supplemental-calibrator.pt', weights_only=True, map_location='cpu')
    energy_density = amounts[..., 1] / amounts[..., 2]
    density = residual(energy_density, density_design(energy_density, probabilities, calibrator), calibrator['parameters'])
    reference = np.stack([volume, amounts[..., 2] * density], -1)
    if not np.allclose(reference[data.val], baseline, atol=.001, rtol=3e-6):
        raise ValueError('Reference checkpoint differs from the original RGB ledger.')
    reference[data.val] = baseline
    return reference, mass


def indices(objects, device):
    return (torch.as_tensor(objects, device=device)[:, None] * VIEWS + torch.arange(VIEWS, device=device)).flatten()


def fit_residual(appearance, outline, base, target, data, slots, output, device):
    seed_everything(SCREEN_SEED)
    features = torch.cat([*appearance[:2], appearance[2][:, :, slots[0]], appearance[2][:, :, slots[1]],
                          outline[:, :, slots[0]], outline[:, :, slots[1]], base.log()], -1)
    center, spread = mean_and_std(features[data.train])
    spread = spread.clamp_min(.025)
    features = ((features - center) / spread).clamp(-5., 5.).flatten(0, 1)
    model = nn.Sequential(nn.Linear(features.shape[-1], 64), nn.GELU(), nn.Dropout(.20), nn.Linear(64, 2)).to(device)
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=.035)
    train = indices(data.train, device)
    val = indices(data.val, device)
    train_tensor = target[:, None].expand(-1, VIEWS, -1).flatten(0, 1)
    base = base.flatten(0, 1)
    scales = target[data.train].mean(0)
    history = []
    for _ in range(EPOCHS):
        total = 0.
        for batch in train[torch.randperm(len(train), device=device)].split(TRAIN_BATCH):
            correction = model(features[batch]).tanh()
            prediction = base[batch] * (LOG_BOUND * correction).exp()
            fit = F.smooth_l1_loss((prediction - train_tensor[batch]) / scales, torch.zeros_like(prediction), beta=.20)
            loss = fit + .035 * correction.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        history.append(total / len(train))
    model.eval()
    with torch.no_grad():
        prediction = base[val] * (LOG_BOUND * model(features[val]).tanh()).exp()
    atomic_checkpoint(output, {'center': center.cpu(), 'spread': spread.cpu(),
                               'model': model.state_dict(), 'slots': slots, 'train_loss': history})
    return prediction.reshape(len(data.val), VIEWS, 2).cpu().numpy(), history


def run(args):
    start = time.time()
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(args.prepared)
    original = read_json(args.study / 'protocol.json')
    annotations = args.study / 'region-annotations.json'
    extra = args.study / 'guard-food-only.json'
    first_model = args.study / 'segmenter.pt'
    config = {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'epochs': EPOCHS,
              'batch': TRAIN_BATCH, 'learning_rate': LEARNING_RATE, 'log_correction_bound': LOG_BOUND,
              'guard_ridge': GUARD_RIDGE, 'guard_ramp': [GUARD_START, GUARD_START + GUARD_WIDTH],
              'arm_slots': ARMS, 'segmenter_sha256': sha256(first_model), 'guard_labels_sha256': sha256(extra),
              'source_sha256': sha256(Path(__file__)), 'reference_cache_sha256': sha256(CALIBRATION / 'incumbent.npz'),
              'calibrator_sha256': sha256(CALIBRATION / 'supplemental-calibrator.pt')}
    paths = {name: path for name, path in [
        ('annotation_sha256', annotations), ('native_crops_sha256', args.assets / 'native-crops.npy'),
        ('appearance_embeddings_sha256', args.assets / 'imagenet-crop.npy'),
        ('sam2_checkpoint_sha256', SAM_ASSETS / 'sam2.1_hiera_tiny.pt')]}
    if original['dataset_fingerprint'] != data.fingerprint or any(original[name] != sha256(path) for name, path in paths.items()):
        raise ValueError('Refinement inputs differ from the first region experiment.')
    args.output.mkdir(parents=True, exist_ok=True)
    rows, partitions = label_views(data, annotations)
    labels, fit = presence_rows(data, rows, partitions, extra)
    config.update({'guard_objects': len(set(fit // VIEWS)), 'guard_views': len(fit),
                   'guard_positive_views': sum(labels[i] for i in fit)})
    atomic_json(args.output / 'protocol.json', config)
    print(f"Fitting vessel guard from {config['guard_objects']} objects and {len(fit)} frames.", flush=True)
    pixels = np.load(paths['native_crops_sha256'], mmap_mode='r', allow_pickle=False)
    _, sam = dependencies()
    encoder = sam.model.image_encoder.eval()
    segmenter = restore_segmenter(first_model, device)
    guard = fit_guard(encoder, pixels, fit, labels, device)
    atomic_checkpoint(args.output / 'guard.pt', {'state': [value.cpu() for value in guard], 'config': config})
    audit_keys = sorted(set(rows) - set(fit))
    appearance, regions, scores, audit_maps = extract(encoder, pixels, data, segmenter, guard, audit_keys, device)
    audit = mask_audit(pixels, rows, args.output, audit_maps)
    expected = np.asarray([labels[i] for i in audit_keys])
    estimate = scores.flatten()[audit_keys]
    sensitivity = ((estimate[expected == 1] >= .5).mean(), (estimate[expected == 0] < .5).mean())
    audit['presence_detection'] = {'vessel_recall': float(sensitivity[0]), 'bare_recall': float(sensitivity[1]),
                                   'vessel_frames': int(expected.sum()), 'bare_frames': int((expected == 0).sum()),
                                   'views': [{**rows[i], 'guard_score': float(p)} for i, p in zip(audit_keys, estimate, strict=True)]}
    atomic_json(args.output / 'mask-audit.json', audit)
    print(f"Vessel presence recall {sensitivity[0]:.3f}, bare recall {sensitivity[1]:.3f}.", flush=True)
    shape = foreground_cache(data, REFERENCE)
    volume, volume_sources = reference_volume(args, data, torch.as_tensor(shape, device=device).flatten(0, 1), device)
    base, base_mass = reference_amounts(data, volume)
    np.savez_compressed(args.output / 'reference-amounts.npz', volume_energy=base)
    config.update({'reference_volume_sources': volume_sources,
                   'reference_amounts_sha256': sha256(args.output / 'reference-amounts.npz')})
    atomic_json(args.output / 'protocol.json', config)
    print('Both original volume heads and calibrated energy replay the pinned baseline.', flush=True)
    visual = [np.load(paths['appearance_embeddings_sha256'], allow_pickle=False)[..., :768],
              shape, appearance]
    features = [torch.as_tensor(values, dtype=torch.float32, device=device) for values in visual]
    geometry, targets, anchors = (torch.as_tensor(values, dtype=torch.float32, device=device)
                                  for values in (regions, data.targets, base))
    all_predictions = {'calibrated_reference': base[data.val]}
    histories = {}
    for name, slots in ARMS.items():
        all_predictions[name], histories[name] = fit_residual(features, geometry, anchors, targets, data, slots,
                                                              args.output / f'{name}.pt', device)
        print(f"{name} residual training loss {histories[name][0]:.6f} to {histories[name][-1]:.6f}.", flush=True)
    mass_truth = training_mass(replace(data, train=data.val))
    records, errors = {}, {}
    for name, prediction in all_predictions.items():
        record = validation_summary(data, prediction, base_mass, mass_truth, 187.)
        record['density_mae_kcal_per_g'] = float(np.abs(
            prediction[..., 1] / base_mass - data.targets[data.val, None, 1] / mass_truth[data.val, None]).mean())
        ledger = args.output / f'{name}-validation.csv'
        save_predictions(ledger, data, prediction, data.val)
        with ledger.open(encoding='utf-8', newline='') as stream:
            replay, errors[name] = independent_metrics(data, read_ledger(stream, data))
        if any(abs(replay[key] - record[key]) > 1e-8 for key in replay):
            raise ValueError('Refinement replay differs from validation metrics.')
        records[name] = {**record, 'prediction_sha256': sha256(ledger)}
        print(f"{name}: {record['selection_score']:.6f}, V {record['volume_mae_ml']:.3f}, "
              f"E {record['energy_mae_kcal']:.3f}.", flush=True)
    ledger = [{'object_id': data.objects[i]['object_id'], 'rgb_member': member, 'guard_score': float(scores[i, j]),
               'unguarded_food_fraction': float(regions[i, j, 1, 0]), 'guarded_food_fraction': float(regions[i, j, 2, 0])}
              for i in data.val for j, member in enumerate(data.objects[i]['views'])]
    save_csv(args.output / 'guard-view-diagnostics.csv', ledger)
    compared = [(name, ref) for name in ARMS if name != 'foreground' for ref in ('foreground', 'calibrated_reference')]
    compared.append(('food_guarded', 'food_unguarded'))
    intervals = {f'{name}_vs_{ref}': bootstrap(data, errors[ref], errors[name]) for name, ref in compared}
    atomic_json(args.output / 'results.json',
                {'seed': SCREEN_SEED, 'validation': records, 'training_loss': histories, 'mask_audit': audit['by_kind'],
                 'presence_detection': {k: v for k, v in audit['presence_detection'].items() if k != 'views'},
                 'paired_object_bootstrap': intervals, 'elapsed_seconds': time.time() - start,
                 'historical_test_inference_runs': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--study', type=Path, default=OUTPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT / 'refine')
    run(parser.parse_args())
