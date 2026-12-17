"""Evaluate fixed mixtures of complementary single-image predictors."""

import argparse
from pathlib import Path

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, metrics, save_predictions
from .metafood3d_v2_validation import read_ledger


def read_predictions(path, data):
    with path.open(encoding='utf-8', newline='') as file:
        return read_ledger(file, data)


def run(args):
    data = Development.load(args.prepared)
    stage = args.output / 'mix'
    stage.mkdir(exist_ok=True)
    families = [read_json(args.output / f'{key}-results.json')['candidates'] for key in ('rebalance', 'full-tune')]
    best = min(sum(families, []), key=lambda x: x['validation']['selection_score'])['arm']
    base_file = args.output / 'runs' / best / 'validation-rgb-predictions.csv'
    base = read_predictions(base_file, data)
    complements = [('crop_and_texture', .5, args.output / 'runs/texture_pooling/validation-rgb-predictions.csv'),
                   ('crop_and_calibration', .25, args.output / 'calibration/global_calibration-validation.csv')]
    results = []
    for name, weight, path in complements:
        prediction = base * (1 - weight) + read_predictions(path, data) * weight
        validation = metrics(data, prediction, data.val)
        save_predictions(stage / f'{name}-validation.csv', data, prediction, data.val)
        result = {'candidate': name, 'validation': validation, 'complement_weight': weight,
                  'parent_paths': [p.relative_to(args.output).as_posix() for p in (base_file, path)],
                  'parent_prediction_sha256': [sha256(p) for p in (base_file, path)]}
        results.append(result)
        print(f"{name} single-view validation score {validation['selection_score']:.6f}.", flush=True)
    atomic_json(args.output / 'mix-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': results,
                'dataset_fingerprint': data.fingerprint, 'source_sha256': sha256(Path(__file__))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
