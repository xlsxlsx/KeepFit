"""Test metric geometry from one RGB with matched object-disjoint comparisons."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_moge_features import FEATURE_NAMES, OUTPUT
from .metafood3d_v2_under30 import Development, SCREEN_SEED, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_rgb import ASSETS


ARMS = ('rgb_outline', 'rgb_outline_moge', 'rgb_outline_shuffled_moge')
ANCHOR = Path('research/portionnet/metafood3d-v2-under30-v1/foreground.npz')
PROFILE = Path('.cache/metafood3d-v2-profile-volume-v1/profiles.npy')
REFERENCE = Path('research/portionnet/metafood3d-v2-mesh-scale-v1/single-rgb-predictions.csv')
REFERENCE_ARM = 'previous_plus_mesh_delta'
MOGE_TRANSFER_STRENGTH = .35


class PortionHead(nn.Module):
    def __init__(self, image_width, shape_width, moge_width):
        super().__init__()
        self.image = nn.Sequential(nn.Linear(image_width, 112), nn.LayerNorm(112), nn.GELU())
        self.geometry = nn.Sequential(nn.Linear(shape_width + moge_width, 56), nn.LayerNorm(56), nn.GELU())
        self.regress = nn.Sequential(nn.Linear(168, 80), nn.GELU(), nn.Dropout(.18), nn.Linear(80, 2))

    def forward(self, image, geometry):
        return self.regress(torch.cat((self.image(image), self.geometry(geometry)), dim=-1))


def standardized(values, fit):
    fit_rows = values[fit].reshape(-1, values.shape[-1])
    center = fit_rows.mean(0)
    spread = fit_rows.std(dim=0, unbiased=False).clamp_min(.0001)
    return ((values - center) / spread).clamp(-5, 5), (center, spread)


def read_features(data, args):
    protocol = read_json(args.output / 'feature-protocol.json')
    path = args.output / 'moge-features.npy'
    metadata = read_json(args.output / 'feature-summary.json')
    if (protocol['dataset'] != data.fingerprint or metadata['features_sha256'] != sha256(path)
            or protocol['test_images'] != 0 or protocol['inference_images_per_row'] != 1
            or tuple(protocol['features']) != FEATURE_NAMES):
        raise ValueError('MoGe features must come from the original single-view development experiment.')
    size = (len(data.objects), VIEWS)
    visual = [args.assets / f'imagenet-{field}.npy' for field in ('crop', 'full')]
    for embedding in visual:
        if read_json(embedding.with_suffix('.json'))['dataset_fingerprint'] != data.fingerprint:
            raise ValueError(f'Source embeddings have a different dataset fingerprint: {embedding}')
    with np.load(args.anchor, allow_pickle=False) as foreground:
        if foreground['fingerprint'].item() != data.fingerprint:
            raise ValueError('Foreground feature fingerprint does not match original RGB.')
        outline = foreground['features']
    if read_json(args.profile.with_suffix('.json'))['source']['dataset'] != data.fingerprint:
        raise ValueError('Silhouette profile fingerprint does not match original RGB.')
    silhouette = np.load(args.profile, allow_pickle=False)
    image = np.concatenate([np.load(f, allow_pickle=False) for f in visual], axis=-1)
    shape = np.concatenate((outline, silhouette), axis=-1)
    moge = np.load(path, allow_pickle=False).reshape(*size, len(FEATURE_NAMES))
    if any(x.shape[:2] != size or not np.isfinite(x).all() for x in (image, shape, moge)):
        raise ValueError('Source feature shapes or values are invalid.')
    provenance = {str(p): sha256(p) for p in [*visual, args.profile, args.anchor, path]}
    return tuple(torch.as_tensor(a, dtype=torch.float32) for a in (image, shape, moge)), provenance


def fit_predict(features, labels, fit, query, mode, args, fold):
    seed_everything(SCREEN_SEED + fold)
    random = np.random.default_rng(SCREEN_SEED + fold)
    normalized = [standardized(x, fit) for x in features]
    image, shape, metric = [values for values, _ in normalized]
    head = PortionHead(image.shape[-1], shape.shape[-1], metric.shape[-1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0015, weight_decay=.06)
    anchor = labels[fit].log1p().mean(0)
    magnitude = labels[fit].mean(0)
    fit_shape = shape[fit]
    q_shape = shape[query]
    if mode == 'rgb_outline':
        fit_metric = torch.zeros_like(metric[fit])
        query_metric = torch.zeros_like(metric[query])
    elif mode == 'rgb_outline_shuffled_moge':
        # Permute groups only in fit; the held query is never used to populate shuffled training values.
        shift = np.random.default_rng(SCREEN_SEED + 100 + fold).integers(1, len(fit))
        fit_metric = metric[np.roll(fit, shift)]
        query_metric = metric[query]
    else:
        fit_metric, query_metric = metric[fit], metric[query]
    fit_shapes = torch.cat((fit_shape, fit_metric), dim=-1).flatten(0, 1)
    fit_images = image[fit].flatten(0, 1)
    target = labels[fit, None, :].expand(-1, VIEWS, -1).flatten(0, 1)
    query_shapes = torch.cat((q_shape, query_metric), dim=-1).flatten(0, 1)
    query_images = image[query].flatten(0, 1)
    total_steps = args.epochs * int(np.ceil(len(target) / args.batch))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps, eta_min=.0001)
    for epoch in range(args.epochs):
        order = torch.from_numpy(random.permutation(len(target)))
        for batch in order.split(args.batch):
            log_prediction = head(fit_images[batch], fit_shapes[batch]) + anchor
            truth = target[batch]
            log_loss = F.smooth_l1_loss(log_prediction, truth.log1p(), beta=.3)
            prediction = log_prediction.clamp(0, 9).expm1()
            amount_loss = F.smooth_l1_loss(prediction / magnitude, truth / magnitude, beta=.07)
            loss = log_loss + .35 * amount_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.5)
            optimizer.step()
            scheduler.step()
    head.eval()
    with torch.no_grad():
        prediction = (head(query_images, query_shapes) + anchor).clamp(0, 9).expm1()
    checkpoint = {'weights': head.state_dict(), 'subtract_and_divide': [norm for _, norm in normalized],
                  'log1p_label_center': anchor, 'feature_arm': mode}
    return prediction.reshape(len(query), VIEWS, 2).numpy(), checkpoint


def paired_effect(data, estimates, indices):
    truth = data.targets[indices, None]
    scale = data.targets[data.train].mean(0)
    first = estimates['rgb_outline_moge']
    random = np.random.default_rng(2718)
    resample = random.integers(len(indices), size=(10000, len(indices)))
    result = {}
    for reference in ('rgb_outline', 'rgb_outline_shuffled_moge'):
        unit_differences = (np.abs(first - truth) - np.abs(estimates[reference] - truth)).mean(1)
        resampled = unit_differences[resample].mean(1)
        score_delta = (unit_differences / scale).mean(1) * 100
        result[reference] = {'delta_volume_ml': float(unit_differences[:, 0].mean()),
                             'delta_energy_kcal': float(unit_differences[:, 1].mean()),
                             'delta_combined_percentage_points': float(score_delta.mean()),
                             'mae_interval_95': np.quantile(resampled, [.025, .975], axis=0).T.tolist(),
                             'combined_interval_95_percentage_points':
                                 np.quantile(score_delta[resample].mean(1), [.025, .975]).tolist()}
    return result


def read_reference(data, source):
    expected = {(data.objects[i]['object_id'], view): (item, frame)
                for item, i in enumerate(data.val) for frame, view in enumerate(data.objects[i]['views'])}
    reference = np.full((len(data.val), VIEWS, 2), np.nan, dtype=np.float64)
    seen = set()
    with source.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['split'] != 'development':
                break
            if row['arm'] == REFERENCE_ARM:
                key = row['object_id'], row['rgb_member']
                if key in seen:
                    raise ValueError('The reference ledger contains a duplicate prediction.')
                seen.add(key)
                reference[expected[key]] = float(row['volume_ml']), float(row['energy_kcal'])
    if not np.isfinite(reference).all():
        raise ValueError('The reference is missing a development RGB prediction.')
    return reference


def run(args):
    torch.set_num_threads(args.threads)
    data = Development.load(args.prepared)
    features, provenance = read_features(data, args)
    labels = torch.as_tensor(data.targets, dtype=torch.float32)
    results = {}
    oof_predictions = {}
    train_indices = {index: i for i, index in enumerate(data.train)}
    for mode in ARMS:
        prediction = np.full((len(data.train), VIEWS, 2), np.nan, dtype=np.float32)
        for fold, (fit, valid) in enumerate(data.folds(SCREEN_SEED), 1):
            estimate, _ = fit_predict(features, labels, fit, valid, mode, args, fold)
            prediction[[train_indices[i] for i in valid]] = estimate
            print(f'{mode} fit fold {fold}/5.', flush=True)
        if not np.isfinite(prediction).all():
            raise ValueError('The training-fold prediction ledger is incomplete.')
        cv = metrics(data, prediction, data.train)
        oof_predictions[mode] = prediction
        results[mode] = {'training_held_by_object': cv}
        save_predictions(args.output / f'{mode}-training-oof.csv', data, prediction, data.train)
        print(f'{mode} training object-fold score {cv["selection_score"]:.6f}.', flush=True)

    selection = min(results, key=lambda name: results[name]['training_held_by_object']['selection_score'])
    atomic_json(args.output / 'moge-fit-lock.json', {'source_sha256': sha256(Path(__file__)),
                'dataset_fingerprint': data.fingerprint, 'train_count': len(data.train),
                'development_count': len(data.val), 'test_count': 0, 'seed': SCREEN_SEED,
                'epochs': args.epochs, 'inputs_per_prediction': 1, 'assets': provenance,
                'fixed_residual_transfer': {'reference_sha256': sha256(args.reference),
                                            'reference_arm': REFERENCE_ARM, 'strength': MOGE_TRANSFER_STRENGTH},
                'training_oof_results': results, 'selected_from_training_oof': selection})
    development_predictions = {}
    for mode in ARMS:
        prediction, state = fit_predict(features, labels, data.train, data.val, mode, args, 0)
        score = metrics(data, prediction, data.val)
        development_predictions[mode] = prediction
        results[mode]['development'] = score
        save_predictions(args.output / f'{mode}-development.csv', data, prediction, data.val)
        torch.save(state, args.output / f'{mode}.pt')
        print(f'{mode} development {score["selection_score"]:.6f}, '
              f'{score["volume_mae_ml"]:.2f} mL / {score["energy_mae_kcal"]:.2f} kcal.', flush=True)
    reference = read_reference(data, args.reference)
    transfer = (development_predictions['rgb_outline_moge'] + 1) / (development_predictions['rgb_outline'] + 1)
    adjusted = np.maximum(0, (reference + 1) * transfer ** MOGE_TRANSFER_STRENGTH - 1)
    result_reference = metrics(data, reference, data.val)
    result_adjusted = metrics(data, adjusted, data.val)
    save_predictions(args.output / 'moge-residual-transfer-development.csv', data, adjusted, data.val)
    print(f'Fixed geometric correction on earlier {result_reference["selection_score"]:.6f} reference '
          f'gives {result_adjusted["selection_score"]:.6f}.', flush=True)
    atomic_json(args.output / 'moge-comparison.json', {'selected_from_training_oof': selection, 'scores': results,
                'paired_training_oof_effect': paired_effect(data, oof_predictions, data.train),
                'paired_development_effect': paired_effect(data, development_predictions, data.val),
                'fixed_earlier_reference_and_residual_transfer': {'reference': result_reference,
                                                                  'transferred': result_adjusted},
                'test_count': 0, 'inputs_per_prediction': 1, 'threshold': .25,
                'passed_training_selected_development_gate': results[selection]['development']['selection_score'] <= .25})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--anchor', type=Path, default=ANCHOR)
    parser.add_argument('--profile', type=Path, default=PROFILE)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=26)
    parser.add_argument('--batch', type=int, default=192)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
