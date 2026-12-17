"""Recompute saved single-view predictions and compare fixed research ensembles."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25 import GATE
from .metafood3d_v2_break25_finetune import REFERENCE, reference_predictions
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


RESEARCH = Path('research/portionnet')
OUTPUT = RESEARCH / 'metafood3d-v2-break25-review-v1'
RUNS = {
    'imagenet': 'metafood3d-v2-break25-neural-v1/imagenet-seed7',
    'dinov2_frozen': 'metafood3d-v2-break25-neural-v1/dinov2-seed7',
    'crop_finetune': 'metafood3d-v2-break25-finetune-v1/physical-crop-seed7',
    'no_teacher': 'metafood3d-v2-break25-consensus-v1/no_teacher',
    'oof_teacher': 'metafood3d-v2-break25-consensus-v1/oof_teacher',
    'dino_geometry': 'metafood3d-v2-break25-dino-tune-v1/geometry-seed7',
    'dino_geometry_moge': 'metafood3d-v2-break25-dino-tune-v1/geometry-moge-seed7',
    'dino_geometry_moge_wide': 'metafood3d-v2-break25-dino-tune-v1/geometry-moge-wide-seed7',
    'dino_full_depth': 'metafood3d-v2-break25-dense-v1/dense',
    'dino_full_no_depth': 'metafood3d-v2-break25-dense-v1/no-depth',
}


def open_ledger(path, data):
    table = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['object_id'], row['rgb_member']
            if key in table:
                raise ValueError(f'Duplicate RGB row in {path}: {key}')
            table[key] = tuple(float(row[field]) for field in ('volume_ml', 'energy_kcal', 'true_volume_ml', 'true_energy_kcal'))
    values = np.array([[table[data.objects[i]['object_id'], member] for member in data.objects[i]['views']]
                       for i in data.val], dtype=np.float64)
    if len(table) != len(data.val) * VIEWS:
        raise ValueError(f'Extra RGB rows in {path}')
    if not np.allclose(values[..., 2:], data.targets[data.val, None, :], rtol=1e-7, atol=1e-6):
        raise ValueError(f'Ground truth mismatch in {path}')
    return values[..., :2]


def paired(data, before, after):
    target = data.targets[data.val, None, :]
    scale = data.targets[data.train].astype(np.float64).mean(0)
    prior = np.abs(before - target).mean(1)
    delta = np.abs(after - target).mean(1) - prior
    changes = np.column_stack((delta, (delta / scale).mean(1) * 100))
    gen = np.random.default_rng(7)
    draw = gen.integers(0, len(changes), (10000, len(changes)))
    interval = np.quantile(changes[draw].mean(1), [.025, .975], axis=0)
    return {name: {'change': float(changes[:, i].mean()), 'ci95': interval[:, i].tolist()}
            for i, name in enumerate(('volume_mae_ml', 'energy_mae_kcal', 'composite_percentage_points'))}


def include_ledger(name, which, folder, filename, hash_field, data, reference, records, values):
    ledger = folder / filename
    digest = sha256(ledger)
    if digest != which[hash_field]:
        raise ValueError(f'Prediction ledger hash differs for {name}.')
    prediction = open_ledger(ledger, data)
    score = metrics(data, prediction, data.val)
    if abs(score['selection_score'] - which['metrics']['selection_score']) > 1e-9:
        raise ValueError(f'Secondary prediction ledger scores differ for {name}.')
    values[name] = prediction
    records[name] = {'score': score, 'ledger': str(ledger), 'ledger_sha256': digest,
                     'paired_vs_historical': paired(data, reference, prediction)}


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    data = Development.load(PREPARED)
    reference = reference_predictions(data, 'previous_plus_mesh_delta')
    record = {'historical': {'score': metrics(data, reference, data.val), 'ledger_sha256': sha256(REFERENCE)}}
    values = {'historical': reference}
    for name, relative in RUNS.items():
        folder = RESEARCH / relative
        path = folder / 'best.json'
        if not path.exists():
            continue
        entry = read_json(path)
        candidate = entry.get('choice') or entry.get('recipe') or entry['winner']
        sources = [folder / f'predictions-{candidate}.csv', folder / 'best-predictions.csv']
        ledger = next(p for p in sources if p.exists())
        predicted = open_ledger(ledger, data)
        score = metrics(data, predicted, data.val)
        published = (entry.get('metrics') or entry['scores'])[candidate]
        if abs(score['selection_score'] - published['selection_score']) > 1e-9:
            raise ValueError(f'Replay did not match published result for {name}.')
        saved = entry.get('sha256') or entry.get('weights_sha256') or entry['checkpoint_sha256']
        if args.verify_weights and saved != sha256(folder / 'best.pt'):
            raise ValueError(f'Checkpoint no longer matches {name}. Recheck after training is complete.')
        values[name] = predicted
        record[name] = {'score': score, 'candidate': candidate, 'epoch': entry['epoch'], 'checkpoint_sha256': saved,
                        'ledger_sha256': sha256(ledger), 'ledger': str(ledger), 'paired_vs_historical': paired(data, reference, predicted)}
    folder = RESEARCH / RUNS['dino_geometry_moge']
    replay = folder / 'checkpoint-replay.json'
    if replay.exists():
        published = read_json(replay)
        if published['checkpoint_sha256'] != record['dino_geometry_moge']['checkpoint_sha256']:
            raise ValueError('Same-image augmentation came from another checkpoint.')
        for name, which in published.get('same_image_augmentations', {}).items():
            include_ledger(f'geometry_moge_{name}', which, folder, f'{name}-predictions.csv', 'ledger_sha256',
                           data, reference, record, values)
    for suite, key, digest in (('crossfit', 'results', 'ledger_sha256'), ('calibrate', 'scores', 'predictions_sha256')):
        folder = RESEARCH / f'metafood3d-v2-break25-{suite}-v1'
        if (folder / 'results.json').exists():
            for name, which in read_json(folder / 'results.json')[key].items():
                include_ledger(f'{suite}_{name}', which, folder, f'{name}.csv', digest, data, reference, record, values)
    panels = {'crop_pair': ('dino_geometry', 'dino_geometry_moge'),
              'full_frame_pair': ('dino_full_depth', 'dino_full_no_depth'),
              'crop_and_full_average': ('dino_geometry', 'dino_geometry_moge', 'dino_full_depth', 'dino_full_no_depth')}
    for name, panel in panels.items():
        if not all(part in values for part in panel):
            continue
        prediction = np.stack([values[part] for part in panel])
        schemes = {'equal': prediction.mean(0)}
        if len(panel) > 2:
            schemes['median'] = np.median(prediction, axis=0)
        if all(record[part]['candidate'].endswith(('_avg', '_average')) for part in panel):
            # Each saved prediction already contains one half of the historical prediction.
            raw = np.maximum(2 * prediction - reference, 0.)
            schemes['quarter_historical'] = .25 * reference + .75 * raw.mean(0)
            schemes['zero_historical'] = raw.mean(0)
        for method, candidate in schemes.items():
            key = f'{name}_{method}'
            ledger = args.output / f'{key}.csv'
            save_predictions(ledger, data, candidate, data.val)
            record[key] = {'score': metrics(data, candidate, data.val), 'members': list(panel), 'blend': method,
                           'ledger': str(ledger), 'ledger_sha256': sha256(ledger),
                           'paired_vs_historical': paired(data, reference, candidate)}
    best = min(record, key=lambda key: record[key]['score']['selection_score'])
    result = {'dataset': data.fingerprint, 'threshold': GATE, 'development_objects': len(data.val),
              'development_predictions_per_candidate': len(data.val) * VIEWS,
              'training_objects': len(data.train), 'test_evaluations': 0, 'images_per_prediction': 1,
              'best': best, 'gate_passed': record[best]['score']['selection_score'] <= GATE,
              'weights_verified': args.verify_weights, 'candidates': record}
    atomic_json(args.output / 'verification.json', result)
    for key, row in sorted(record.items(), key=lambda item: item[1]['score']['selection_score']):
        v = row['score']
        print(f'{key}: {v["selection_score"]:.4%} [V {v["volume_mae_ml"]:.3f} mL, E {v["energy_mae_kcal"]:.3f} kcal]')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--verify-weights', action='store_true')
    run(parser.parse_args())
