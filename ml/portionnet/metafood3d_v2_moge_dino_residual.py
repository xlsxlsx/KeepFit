"""Calibrate complementary MoGe signal on training folds with DINOv2 single-view features."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_moge_compare import ANCHOR, ARMS, PROFILE, fit_predict, paired_effect
from .metafood3d_v2_moge_features import FEATURE_NAMES, OUTPUT as MOGE
from .metafood3d_v2_under30 import Development, SCREEN_SEED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-moge-dino-residual-v1')
DINO = Path('research/portionnet/metafood3d-v2-break25-neural-v1/dinov2-features.npz')
REFERENCE = Path('research/portionnet/metafood3d-v2-break25-dino-tune-v1/geometry-seed7/best-predictions.csv')
STRENGTHS = np.array([0., .25, .5, .75, 1.])


def prepared_features(data, args):
    dino_meta = read_json(args.dino.with_suffix('.json'))
    if dino_meta['inputs']['dataset'] != data.fingerprint or dino_meta['sha256'] != sha256(args.dino):
        raise ValueError('DINO cache does not match the original single-view dataset.')
    moge_path = args.moge / 'moge-features.npy'
    moge_meta = read_json(args.moge / 'feature-summary.json')
    if (moge_meta['dataset'] != data.fingerprint or moge_meta['features_sha256'] != sha256(moge_path)
            or moge_meta['test_images'] != 0 or moge_meta['inference_images_per_row'] != 1):
        raise ValueError('MoGe cache does not match the original single-view dataset.')
    with np.load(args.dino, allow_pickle=False) as storage:
        visual = np.concatenate([storage[k] for k in ('crop', 'full', 'parts')], axis=-1)
    with np.load(ANCHOR, allow_pickle=False) as storage:
        if storage['fingerprint'].item() != data.fingerprint:
            raise ValueError('The RGB outline cache differs from the experiment dataset.')
        outline = storage['features']
    if read_json(PROFILE.with_suffix('.json'))['source']['dataset'] != data.fingerprint:
        raise ValueError('The RGB profiles differ from the experiment dataset.')
    silhouette = np.load(PROFILE, allow_pickle=False)
    count = len(data.objects)
    features = visual.reshape(count, VIEWS, -1), np.concatenate((outline, silhouette), -1), \
        np.load(moge_path, allow_pickle=False).reshape(count, VIEWS, len(FEATURE_NAMES))
    if any(x.shape[:2] != (count, VIEWS) or not np.isfinite(x).all() for x in features):
        raise ValueError('The combined feature caches contain invalid single-view rows.')
    return tuple(torch.as_tensor(a) for a in features), {str(p): sha256(p) for p in (args.dino, moge_path, ANCHOR, PROFILE)}


def transfer(reference, control, candidate, strength):
    ratio = (candidate.astype(np.float64) + 1) / (control.astype(np.float64) + 1)
    return np.maximum(0, (reference + 1) * ratio ** strength - 1)


def load_reference(data, contents):
    expected = {(data.objects[i]['object_id'], view): (item, frame)
                for item, i in enumerate(data.val) for frame, view in enumerate(data.objects[i]['views'])}
    reference = np.full((len(data.val), VIEWS, 2), np.nan)
    for row in csv.DictReader(contents.splitlines()):
        position = expected[row['object_id'], row['rgb_member']]
        if np.isfinite(reference[position]).any():
            raise ValueError('The reference includes duplicate development predictions.')
        reference[position] = float(row['volume_ml']), float(row['energy_kcal'])
    if not np.isfinite(reference).all():
        raise ValueError('The reference does not cover every original development frame.')
    return reference


def transfer_effect(data, plain, adjusted):
    label = data.targets[data.val, None]
    scale = data.targets[data.train].mean(0)
    deltas = (np.abs(adjusted - label) - np.abs(plain - label)).mean(1)
    delta_pp = (deltas / scale).mean(1) * 100
    samples = np.random.default_rng(2718).integers(len(label), size=(10000, len(label)))
    return {'mae_delta': deltas.mean(0).tolist(), 'combined_delta_pp': float(delta_pp.mean()),
            'combined_interval_95_pp': np.quantile(delta_pp[samples].mean(1), [.025, .975]).tolist()}


def run(args):
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    data = Development.load(args.prepared)
    features, sources = prepared_features(data, args)
    # Take a snapshot of the current independently trained reference before any fitting.
    reference_contents = args.reference.read_text(encoding='utf-8')
    snapshot = args.output / 'reference-snapshot.csv'
    snapshot.write_text(reference_contents, encoding='utf-8', newline='')
    reference = load_reference(data, reference_contents)
    labels = torch.as_tensor(data.targets, dtype=torch.float32)
    positions = {index: i for i, index in enumerate(data.train)}
    oof = {mode: np.full((len(data.train), VIEWS, 2), np.nan, dtype=np.float32) for mode in ARMS}
    for crossfit, (fit, query) in enumerate(data.folds(SCREEN_SEED), 1):
        slots = [positions[i] for i in query]
        for mode in ARMS:
            oof[mode][slots], _ = fit_predict(features, labels, fit, query, mode, args, crossfit)
        print(f'Training object fold {crossfit}/5 completed all three arms.', flush=True)
    if not all(np.isfinite(a).all() for a in oof.values()):
        raise ValueError('Some training objects have no out-of-fold predictions.')
    train_metrics = {mode: metrics(data, predictions, data.train) for mode, predictions in oof.items()}
    control, metric = oof['rgb_outline'], oof['rgb_outline_moge']
    errors = np.array([np.abs(transfer(control, control, metric, s) - data.targets[data.train, None]).mean((0, 1))
                       for s in STRENGTHS])
    strength = STRENGTHS[errors.argmin(0)]
    atomic_json(args.output / 'protocol.json', {'source_sha256': sha256(Path(__file__)),
                'matched_fit_source_sha256': sha256(Path(__file__).with_name('metafood3d_v2_moge_compare.py')),
                'feature_hashes': sources, 'dataset': data.fingerprint, 'seed': SCREEN_SEED, 'epochs': args.epochs,
                'reference_snapshot_sha256': sha256(snapshot), 'reference_original': str(args.reference),
                'train_objects': len(data.train), 'development_objects': len(data.val), 'test_objects': 0,
                'input_images_per_prediction': 1, 'strength_choices': STRENGTHS.tolist(),
                'train_oof_mae_by_strength': errors.tolist(), 'train_oof_selected_strength': strength.tolist()})
    print(f'OOF selected transfer strengths volume={strength[0]:.2f}; energy={strength[1]:.2f}.', flush=True)
    for mode, values in oof.items():
        save_predictions(args.output / f'{mode}-oof.csv', data, values, data.train)
    development = {}
    for mode in ARMS:
        development[mode], weights = fit_predict(features, labels, data.train, data.val, mode, args, 0)
        score = metrics(data, development[mode], data.val)
        print(f'{mode} development: {score["selection_score"]:.6f}', flush=True)
        save_predictions(args.output / f'{mode}-development.csv', data, development[mode], data.val)
        torch.save(weights, args.output / f'{mode}.pt')

    adjustment = transfer(reference, development['rgb_outline'], development['rgb_outline_moge'], strength)
    save_predictions(args.output / 'transfer-development.csv', data, adjustment, data.val)
    final = {'training_oof': train_metrics, 'development': {k: metrics(data, v, data.val) for k, v in development.items()},
             'paired_oof': paired_effect(data, oof, data.train), 'paired_development': paired_effect(data, development, data.val),
             'reference': metrics(data, reference, data.val), 'reference_plus_transfer': metrics(data, adjustment, data.val),
             'paired_reference_transfer': transfer_effect(data, reference, adjustment),
             'train_oof_selected_strength': strength.tolist(), 'test_objects': 0}
    atomic_json(args.output / 'result.json', final)
    print(f'Reference {final["reference"]["selection_score"]:.6f} after MoGe transfer '
          f'{final["reference_plus_transfer"]["selection_score"]:.6f}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--dino', type=Path, default=DINO)
    parser.add_argument('--moge', type=Path, default=MOGE)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--batch', type=int, default=192)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
