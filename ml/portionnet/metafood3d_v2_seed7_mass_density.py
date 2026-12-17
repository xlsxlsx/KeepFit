"""Cross-fit independent frozen category banks for mass-preserving energy calibration."""

import argparse
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED, load_index
from .metafood3d_v2_dino_large import OUTPUT as LARGE
from .metafood3d_v2_seed7_density_gate import DINO as BASE, SEED, unit
from .metafood3d_v2_under30 import Development, VIEWS


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'metafood3d-v2-seed7-mass-density-v1'
BANKS = {'base': BASE, 'large': LARGE / 'dinov2-large-features.npz'}
BRANCHES = {'crop': .50, 'full': .25, 'parts': .25}
PENALTY = .14


def load_representations(data, archive):
    metadata = read_json(archive.with_suffix('.json'))
    source = metadata['inputs']
    manifest = load_index(data.root)
    indices = np.array([row['first_view'] for row in manifest['objects'] if row['split'] in ('train', 'val')])[:, None]
    if (source['dataset'] != data.fingerprint or sha256(archive) != metadata['sha256']
            or not np.array_equal(indices + np.arange(VIEWS), data.view_indices)):
        raise ValueError('DINOv2 bank does not match original single-view identity order.')
    if archive == BANKS['large'] and (source['inference_images_per_row'] != 1 or source['test_views'] != 0
                                     or source['full_rgb_sha256'] != manifest['cache_sha256']['rgb.npy']):
        raise ValueError('The signed Large cache no longer represents the original one-RGB input.')
    with np.load(archive, allow_pickle=False) as modules:
        blocks = {name: np.asarray(modules[name], dtype=np.float32) for name in BRANCHES}
    if any(x.ndim != 2 or x.shape[0] != len(data.objects) * VIEWS or not np.isfinite(x).all() for x in blocks.values()):
        raise ValueError('The source RGB embeddings are incomplete or malformed.')
    return {name: value.reshape(len(data.objects), VIEWS, -1) for name, value in blocks.items()}


def similarity_kernel(cosine):
    return cosine + np.exp(3. * (cosine - 1.))


def category_predictions(data, sources, fit, query):
    membership = np.eye(len(data.labels), dtype=np.float64)[data.classes[fit]]
    gram = np.zeros((len(fit), len(fit)), dtype=np.float64)
    cross = np.zeros((len(query) * VIEWS, len(fit)), dtype=np.float64)
    for name, weight in BRANCHES.items():
        values = sources[name]
        prototypes = values[fit].mean(1)
        center = prototypes.mean(0)
        train = unit(prototypes - center)
        rows = unit(values[query].reshape(len(query) * VIEWS, -1) - center)
        gram += weight * similarity_kernel(train @ train.T)
        cross += weight * similarity_kernel(rows @ train.T)
    # Training rows are objects, while query rows are distinct images at every step.
    coefficients = np.linalg.solve(gram + PENALTY * np.eye(len(fit)), membership)
    return (cross @ coefficients).reshape(len(query), VIEWS, len(data.labels)).astype(np.float32)


def build_banks(data, output):
    folds = data.folds(SEED)
    fitted, dev = [], []
    for bank, archive in BANKS.items():
        sources = load_representations(data, archive)
        oof = np.full((len(data.train), VIEWS, len(data.labels)), np.nan, dtype=np.float32)
        frames = []
        for fit, held in folds:
            rows = np.searchsorted(data.train, held)
            if (np.intersect1d(fit, held).size or not np.array_equal(data.train[rows], held)
                    or np.isfinite(oof[rows]).any() or np.intersect1d(fit, data.val).size):
                raise ValueError('The frozen class bank must isolate whole original training objects.')
            query = np.r_[held, data.val]
            scores = category_predictions(data, sources, fit, query)
            oof[rows] = scores[:len(held)]
            frames.append(scores[len(held):])
        if not np.isfinite(oof).all() or not np.isfinite(frames).all():
            raise ValueError('Incomplete train and development class scores.')
        fitted.append(oof)
        dev.append(frames)
        print(f'Frozen DINOv2-{bank} class bank completed five original training folds.', flush=True)
    path = output / 'class-banks.npz'
    oof_scores = np.stack(fitted)
    np.savez(path, train_ids=data.train, dev_ids=data.val, label_names=data.labels, train=oof_scores,
             development=np.stack(dev, axis=0))
    allowed = np.zeros((len(data.train), len(data.labels)), dtype=bool)
    for fit, held in folds:
        allowed[np.searchsorted(data.train, held), :] = np.bincount(data.classes[fit], minlength=len(data.labels)) > 0
    prediction = np.where(allowed[None, :, None], oof_scores, -np.inf).argmax(-1)
    accuracy = (prediction == data.classes[data.train][None, :, None]).mean((1, 2))
    agreement = prediction[0] == prediction[1]
    evidence = {'seed': SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
                'fit_embeddings_averaged_within_training_object': True, 'development_labels_consumed': 0,
                'source_sha256': sha256(Path(__file__)), 'input_sha256': {str(value): sha256(value) for value in BANKS.values()},
                'archive_sha256': sha256(path), 'banks': list(BANKS), 'train_oof_accuracy': accuracy.tolist(),
                'train_oof_agreement': float(agreement.mean()),
                'train_oof_accuracy_when_agree': float((prediction[0] == data.classes[data.train, None])[agreement].mean()),
                'folds': [{'fit_ids': fit.tolist(), 'held_ids': held.tolist()} for fit, held in folds]}
    atomic_json(output / 'class-banks.json', evidence)
    print(f'OOF top-1 accuracy {dict(zip(BANKS, accuracy, strict=True))}; agree {agreement.mean():.4%}.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    build_banks(Development.load(PREPARED), args.output)


if __name__ == '__main__':
    main()
