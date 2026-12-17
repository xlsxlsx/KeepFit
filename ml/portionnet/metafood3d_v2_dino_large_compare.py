"""Fit and compare frozen image representations using seed 7 and training object folds."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_dino_large import OUTPUT
from .metafood3d_v2_moge_compare import ANCHOR, PROFILE, fit_predict
from .metafood3d_v2_moge_dino_residual import load_reference, transfer_effect
from .metafood3d_v2_under30 import Development, SCREEN_SEED, VIEWS, metrics, save_predictions


BASE = Path('research/portionnet/metafood3d-v2-moge-dino-residual-v1')
REFERENCE = Path('research/portionnet/metafood3d-v2-break25-seeds-v1/seed-7/ensemble-predictions.csv')
STRENGTHS = np.array([0., .125, .25, .5, .75, 1.])


def features(data, path, extra_path):
    meta = read_json(path.with_suffix('.json'))
    if meta['sha256'] != sha256(path) or meta['inputs']['dataset'] != data.fingerprint:
        raise ValueError('DINOv2-L cache does not match the dataset.')
    if meta['inputs']['test_views'] != 0 or meta['inputs']['inference_images_per_row'] != 1:
        raise ValueError('Expected one RGB per prediction and no historical test views.')
    with np.load(path, allow_pickle=False) as archive:
        image = np.concatenate([archive[key] for key in ('crop', 'full', 'parts')], axis=-1)
    if extra_path is not None:
        extra = read_json(extra_path.with_suffix('.json'))
        if extra['sha256'] != sha256(extra_path) or extra['inputs']['dataset'] != data.fingerprint:
            raise ValueError('Base DINO cache does not match the dataset.')
        with np.load(extra_path, allow_pickle=False) as archive:
            image = np.concatenate((image, *[archive[key] for key in ('crop', 'full', 'parts')]), axis=-1)
    image = image.reshape(len(data.objects), VIEWS, -1)
    with np.load(ANCHOR, allow_pickle=False) as archive:
        if archive['fingerprint'].item() != data.fingerprint:
            raise ValueError('Silhouette feature dataset changed.')
        outline = archive['features']
    if read_json(PROFILE.with_suffix('.json'))['source']['dataset'] != data.fingerprint:
        raise ValueError('Silhouette profiles do not match the dataset.')
    contour = np.load(PROFILE, allow_pickle=False)
    # Preserve the dimensionality of the original matched RGB control.
    zero_geometry = np.zeros((len(data.objects), VIEWS, 23), dtype=np.float32)
    return tuple(torch.as_tensor(value, dtype=torch.float32) for value in (image, np.concatenate((outline, contour), -1), zero_geometry))


def ledger_arrays(data, path, objects):
    expected = {(data.objects[i]['object_id'], view): (item, frame)
                for item, i in enumerate(objects) for frame, view in enumerate(data.objects[i]['views'])}
    result = np.full((len(objects), VIEWS, 2), np.nan, dtype=np.float64)
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            slot = expected[(row['object_id'], row['rgb_member'])]
            if np.isfinite(result[slot]).any():
                raise ValueError(f'Duplicate ledger image in {path.name}.')
            result[slot] = float(row['volume_ml']), float(row['energy_kcal'])
    if not np.isfinite(result).all():
        raise ValueError(f'Missing image predictions in {path.name}.')
    return result


def run(args):
    torch.set_num_threads(args.threads)
    data = Development.load(args.prepared)
    if read_json(args.base / 'protocol.json')['epochs'] != args.epochs:
        raise ValueError('The DINOv2-B comparison must have the same number of epochs.')
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = features(data, args.features, args.concat_base_features)
    labels = torch.as_tensor(data.targets, dtype=torch.float32)
    places = {object_index: index for index, object_index in enumerate(data.train)}
    earliest = args.output / 'reference-snapshot.csv'
    earliest.write_bytes(args.reference.read_bytes())
    oof = np.full((len(data.train), VIEWS, 2), np.nan, dtype=np.float32)
    for fold, (fit, held) in enumerate(data.folds(SCREEN_SEED), 1):
        forecast, _ = fit_predict(inputs, labels, fit, held, 'rgb_outline', args, fold)
        oof[[places[i] for i in held]] = forecast
        print(f'{args.candidate} object-disjoint fold {fold}/5 complete.', flush=True)
    if not np.isfinite(oof).all():
        raise ValueError('Candidate training-fold predictions are incomplete.')
    save_predictions(args.output / 'candidate-training-oof.csv', data, oof, data.train)
    base_oof_path = args.base / 'rgb_outline-oof.csv'
    base_dev_path = args.base / 'rgb_outline-development.csv'
    base_oof = ledger_arrays(data, base_oof_path, data.train)
    target = data.targets[data.train, None]
    choices = np.asarray([np.abs(base_oof * (1 - s) + oof * s - target).mean((0, 1)) for s in STRENGTHS])
    strengths = STRENGTHS[choices.argmin(0)]
    atomic_json(args.output / 'fit-lock.json', {'source': sha256(Path(__file__)), 'seed': SCREEN_SEED,
                'epochs': args.epochs, 'candidate': args.candidate, 'features_sha256': sha256(args.features),
                'extra_features_sha256': sha256(args.concat_base_features) if args.concat_base_features else None,
                'base_oof_sha256': sha256(base_oof_path), 'base_dev_sha256': sha256(base_dev_path),
                'reference_sha256': sha256(earliest), 'dataset': data.fingerprint,
                'training_objects': len(data.train), 'development_objects': len(data.val), 'test_objects': 0,
                'candidate_strengths': STRENGTHS.tolist(), 'training_oof_mae_by_strength': choices.tolist(),
                'training_oof_chosen_strength': strengths.tolist(), 'images_per_prediction': 1})
    large, model = fit_predict(inputs, labels, data.train, data.val, 'rgb_outline', args, 0)
    torch.save(model, args.output / 'candidate-readout.pt')
    base = ledger_arrays(data, base_dev_path, data.val)
    baseline = load_reference(data, earliest.read_text(encoding='utf-8'))
    blended = (1 - strengths) * base + strengths * large
    transferred = np.maximum((baseline + 1) * ((blended + 1) / (base + 1)) - 1, 0.)
    predictions = {'base-frozen': base, 'candidate-frozen': large, 'fold-selected-blend': blended,
                   'reference': baseline, 'reference-with-fold-selected-correction': transferred}
    outcomes = {}
    for name, value in predictions.items():
        score = metrics(data, value, data.val)
        save_predictions(args.output / f'{name}-development.csv', data, value, data.val)
        outcomes[name] = score
        print(f'{name} {score["selection_score"]:.5%} {score["volume_mae_ml"]:.2f} mL '
              f'{score["energy_mae_kcal"]:.2f} kcal.', flush=True)
    atomic_json(args.output / 'comparison.json', {'oof_chosen_strengths': strengths.tolist(),
                'training_oof_base': metrics(data, base_oof, data.train),
                'training_oof_candidate': metrics(data, oof, data.train), 'development': outcomes,
                'paired_reference_correction': transfer_effect(data, baseline, transferred),
                'test_objects': 0, 'seed': SCREEN_SEED})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--features', type=Path, default=OUTPUT / 'dinov2-large-features.npz')
    parser.add_argument('--candidate', default='DINOv2-L')
    parser.add_argument('--concat-base-features', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT / 'matched-readout')
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--batch', type=int, default=192)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
