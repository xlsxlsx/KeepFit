"""Join signed seed-7 crop and full-frame forecasts for conditional routing."""

import argparse
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_conditional_router import archived_crops
from .metafood3d_v2_seed7_view_distill import SEED
from .metafood3d_v2_under30 import Development, VIEWS


ROOT = Path('research/portionnet')
FULL = ROOT / 'metafood3d-v2-break25-full-crossfit-v1'
OUTPUT = ROOT / 'metafood3d-v2-seed7-router-joined-v1'
HEADS = ['direct', 'factor', 'half_energy']


def full_frame(data, source):
    manifest_path = source / 'results.json'
    archive = source / 'paired-predictions.npz'
    result = read_json(manifest_path)
    protocol = result['protocol']
    signature = sha256(archive)
    if (result['archive_sha256'] != signature or protocol['head_order'] != HEADS
            or protocol['seed'] != SEED or protocol['dataset'] != data.fingerprint
            or protocol['images_per_prediction'] != 1 or protocol['test_evaluations'] != 0):
        raise ValueError('The full-frame source does not match the required forecast archive.')
    hashes = {str(archive): signature, str(manifest_path): sha256(manifest_path)}
    with np.load(archive, allow_pickle=False) as store:
        if not np.array_equal(store['train_ids'], data.train) or not np.array_equal(store['dev_ids'], data.val):
            raise ValueError('The full-frame object IDs differ from the original training and development IDs.')
        training = store['oof']
        development = store['development_by_fold']
        if (training.shape != (len(data.train), VIEWS, len(HEADS), 2)
                or development.shape != (5, len(data.val), VIEWS, len(HEADS), 2)
                or not np.array_equal(store['development'], development.mean(0))):
            raise ValueError('The full-frame forecast dimensions or fold averaging changed.')
    for index, (fit, held) in enumerate(data.folds(SEED), 1):
        folder = source / f'fold-{index}'
        status_path = folder / 'complete.json'
        values_path = folder / 'predictions.npz'
        status = read_json(status_path)
        configured = status['protocol']
        expected = {**protocol, 'fit_training_objects': fit.tolist(), 'held_training_objects': held.tolist()}
        forecast_sha = sha256(values_path)
        if configured != expected or status['prediction_sha256'] != forecast_sha:
            raise ValueError('The full-frame fold does not match the original fit and held-object order.')
        with np.load(values_path, allow_pickle=False) as values:
            if (not np.array_equal(values['held'], training[np.searchsorted(data.train, held)])
                    or not np.array_equal(values['development'], development[index - 1])):
                raise ValueError('Full-frame archived fold rows differ from the certified individual outputs.')
        hashes.update({str(status_path): sha256(status_path), str(values_path): forecast_sha})
    return training, development, hashes


def run(source, output):
    data = Development.load(PREPARED)
    full_train, full_dev, full_hashes = full_frame(data, source)
    crop_train, crop_dev, crop_heads, crop_hashes = archived_crops(data)
    branches = [*(f'crop_{name}' for name in crop_heads), *(f'full_{name}' for name in HEADS)]
    train = np.concatenate((crop_train, full_train), axis=2)
    development = np.concatenate((crop_dev, full_dev), axis=3)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / 'matched-forecasts.npz'
    np.savez(archive, train_ids=data.train, dev_ids=data.val, train=train, development=development, branches=branches)
    folds = [{'fit_ids': fit.tolist(), 'held_ids': held.tolist()} for fit, held in data.folds(SEED)]
    atomic_json(output / 'forecast-protocol.json', {'dataset': data.fingerprint, 'seed': SEED, 'images_per_prediction': 1,
                'test_evaluations': 0, 'sha256': sha256(archive), 'folds': folds,
                'input_sha256': {**crop_hashes, **full_hashes}, 'source_sha256': sha256(Path(__file__))})
    print(f'Joined {len(branches)} verified crop/full heads for {len(data.train)} train and {len(data.val)} development objects.',
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=FULL)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.source, args.output)
