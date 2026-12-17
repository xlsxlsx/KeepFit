"""Evaluate the fixed final checkpoints with one original RGB per prediction."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, fingerprint, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_joint_geometry_nutrition import ARMS
from .metafood3d_v2_joint_geometry_nutrition_data import ASSETS, OUTPUT, PREPARED, SCALE_STUDY, Inputs
from .metafood3d_v2_joint_geometry_nutrition_model import JointFoodModel
from .metafood3d_v2_mesh_scale_evaluate import metrics, pairwise
from .metafood3d_v2_under25 import SCREEN_SEED, VIEWS


UNITS = ('volume_ml', 'weight_g', 'energy_kcal', 'protein_g', 'fat_g', 'carbs_g')
PHYSICS = ('log_short_side', 'log_middle_side', 'log_long_side', 'fill_fraction', 'bulk_density_g_per_ml',
           'kcal_per_g', 'log_energy_adjustment')
EXISTING = 'previous_best'
FUSED = 'previous_plus_joint_delta'
STRENGTH = .35
DRAWS = 10000


def models(output):
    protocol = read_json(output / 'protocol.json')
    lock = read_json(output / 'locked-models.json')
    if lock['protocol_sha256'] != sha256(output / 'protocol.json') or lock['large_holdout_inference_during_training']:
        raise ValueError('Invalid locked experimental protocol')
    for name, digest in protocol['training_source_hashes'].items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError(f'Training source changed after model lock: {name}')
    paths = {arm: output / arm / 'final.pt' for arm in ARMS}
    for arm, path in paths.items():
        if sha256(path) != lock['arms'][arm]['checkpoint_sha256']:
            raise ValueError(f'Frozen path failed SHA validation: {path}')
    return protocol, lock, paths


@torch.inference_mode()
def infer(path, data, lock, device):
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    arm = path.parent.name
    expected = lock['arms'][arm]['recipe_sha256']
    if fingerprint(saved['protocol']) != expected or saved['protocol_sha256'] != expected:
        raise ValueError('Checkpoint metadata differs from the frozen recipe')
    model = JointFoodModel(saved['setup'])
    model.load_state_dict(saved['model'])
    model = model.to(device=device, memory_format=torch.channels_last).eval()
    quantities, geometry, categories = [], [], []
    for first in range(0, len(data[0]), 80):
        frames = [torch.from_numpy(value[first:first + 80]).to(device) for value in data]
        out = model(*frames, couple=ARMS[arm][0])
        quantities.append(out['totals'].cpu().numpy())
        geometry.append(torch.column_stack((out['log_sides'], out['fill_fraction'], out['bulk_density'],
                                           out['kcal_per_gram'], out['margins'])).cpu().numpy())
        categories.append(out['logits'].argmax(1).cpu().numpy())
    return (np.concatenate(quantities).reshape(-1, VIEWS, len(UNITS)).astype(np.float64),
            np.concatenate(geometry).reshape(-1, VIEWS, len(PHYSICS)).astype(np.float64),
            np.concatenate(categories).reshape(-1, VIEWS))


def previous(args, inputs):
    folder = args.incumbent
    result_path = folder / 'evaluation.json'
    verified = read_json(folder / 'verified-evidence.json')
    result = read_json(result_path)
    ledger = folder / 'single-rgb-predictions.csv'
    if (sha256(result_path) != verified['evaluation_sha256'] or sha256(ledger) != result['predictions_sha256']
            or result['dataset_fingerprint'] != inputs.data.fingerprint):
        raise ValueError('The best existing single-RGB development prediction changed')
    selected = result['best_development_arm']
    with ledger.open(encoding='utf-8', newline='') as stream:
        selected_rows = [row for row in csv.DictReader(stream)
                         if row['split'] == 'development' and row['arm'] == selected]
    query = inputs.split['development']
    expected = [(i, view) for i in query for view in inputs.index['objects'][i]['views']]
    if [(int(row['dataset_index']), row['rgb_member']) for row in selected_rows] != expected:
        raise ValueError('Development benchmark does not match the queried frames')
    amounts = np.array([[float(row[unit]) for unit in UNITS[:3]] for row in selected_rows]).reshape(-1, VIEWS, 3)
    return amounts, {'arm': selected, 'recorded_composite_error': result['best_development_score'],
                     'prediction_sha256': result['predictions_sha256']}


def arrays(inputs, group, paths, lock, device):
    if group == 'development':
        frames = inputs.original_frames(inputs.data.val)
        truth, workbook = inputs.amounts(inputs.data.val)
    else:
        frames = inputs.holdout_frames()
        truth, workbook = inputs.amounts(inputs.split['large_holdout'], heldout=True)
    return truth.astype(np.float64), {arm: infer(path, frames, lock, device) for arm, path in paths.items()}, workbook


def compare_macros(base, joint):
    delta = joint - base
    slots = np.random.default_rng(SCREEN_SEED).integers(len(delta), size=(DRAWS, len(delta)))
    bounds = np.percentile(delta[slots].mean(1), [2.5, 97.5], axis=0).T
    return {name: {'delta': float(value), 'interval_95': bound.tolist()}
            for name, value, bound in zip(UNITS[3:], delta.mean(0), bounds, strict=True)}


def collections(inputs, group, slots, labels, outputs, means):
    metrics_by_arm, errors, by_object = {}, {}, []
    ids = np.asarray(inputs.split['development' if group.startswith('development') else 'large_holdout'])[slots]
    expected = labels[slots]
    for name, (all_predicted, physics, classes) in outputs.items():
        prediction = all_predicted[slots]
        scores, obj_error = metrics(expected[:, :3], prediction[..., :3], means)
        if prediction.shape[-1] == len(UNITS):
            macro_error = abs(prediction[..., 3:] - expected[:, None, 3:]).mean(1)
            actual_density = expected[:, 2] / expected[:, 1]
            density_error = abs(physics[slots, :, 5] - actual_density[:, None])
            scores |= {unit.replace('_g', '_mae_g'): float(error)
                       for unit, error in zip(UNITS[3:], macro_error.mean(0), strict=True)}
            scores['kcal_per_gram_mae'] = float(density_error.mean())
            category = [inputs.data.labels.index(inputs.index['objects'][i]['class_name']) for i in ids]
            scores['top1'] = float((classes[slots] == np.asarray(category)[:, None]).mean())
            obj_error = np.column_stack((obj_error, macro_error))
        metrics_by_arm[name] = scores
        errors[name] = obj_error
        for i, values in zip(ids, obj_error, strict=True):
            row = inputs.index['objects'][i]
            by_object.append({'group': group, 'arm': name, 'object_id': row['object_id'], 'class_name': row['class_name'],
                              **{f'mae_{unit}': values[k] if k < len(values) else '' for k, unit in enumerate(UNITS)}})
        print(f"{group}/{name}: {scores['composite_error']:.4%}, V {scores['volume_mae_ml']:.2f} mL, "
              f"M {scores['weight_mae_g']:.2f} g, E {scores['energy_mae_kcal']:.2f} kcal.", flush=True)
    pairs = [('joint', 'stop_gradient'), ('joint', 'joint_no_geometry_loss')]
    if group.startswith('development'):
        pairs.append((FUSED, EXISTING))
    comparisons = {}
    for candidate, comparator in pairs:
        a, b = errors[comparator], errors[candidate]
        differences = pairwise(a[:, :3], b[:, :3], means)
        if a.shape[1] == b.shape[1] == len(UNITS):
            differences |= compare_macros(a[:, 3:], b[:, 3:])
        comparisons[f'{candidate}_vs_{comparator}'] = differences
    return metrics_by_arm, comparisons, by_object


def write_predictions(path, inputs, scopes):
    rows = []
    for group, (ids, truth, results) in scopes.items():
        for i, index in enumerate(ids):
            obj = inputs.index['objects'][index]
            labels = {f'actual_{unit}': value for unit, value in zip(UNITS, truth[i].tolist(), strict=True)}
            for j, view in enumerate(obj['views']):
                for arm, (amount, geometry, category) in results.items():
                    p = amount[i, j].tolist()
                    g = geometry[i, j].tolist() if geometry is not None else []
                    rows.append({'split': group, 'arm': arm, 'object_id': obj['object_id'],
                                 'dataset_index': index, 'rgb_member': view, 'class_name': obj['class_name'],
                                 'predicted_class': inputs.data.labels[category[i, j]] if category is not None else '',
                                 **labels, **{f'prediction_{unit}': p[k] if k < len(p) else ''
                                               for k, unit in enumerate(UNITS)},
                                 **{name: g[k] if k < len(g) else '' for k, name in enumerate(PHYSICS)}})
    save_csv(path, rows)


def run(args):
    torch.set_num_threads(5)
    output = args.output
    protocol, lock, networks = models(output)
    inputs = Inputs(args.prepared, args.assets, output / 'locked-split.json')
    if inputs.data.fingerprint != protocol['dataset_fingerprint']:
        raise ValueError('Expected the original split from training')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fitted, workbook = inputs.amounts(inputs.data.train)
    means = fitted[:, (0, 2)].astype(np.float64).mean(0)
    actual, dev, dev_book = arrays(inputs, 'development', networks, lock, device)
    held_labels, held, held_book = arrays(inputs, 'locked_large', networks, lock, device)
    if len({workbook, dev_book, held_book, protocol['training_geometry_and_nutrition']['workbook_sha256']}) != 1:
        raise ValueError('Training and evaluation nutrition came from different workbooks')
    old, ref = previous(args, inputs)
    if abs(metrics(actual[:, :3], old, means)[0]['composite_error'] - ref['recorded_composite_error']) > 1e-8:
        raise ValueError('Existing best development result failed replay')
    correction = (dev['joint'][0][..., :3] / dev['stop_gradient'][0][..., :3]) ** STRENGTH
    dev[EXISTING] = (old, None, None)
    dev[FUSED] = (old * correction, None, None)
    split = inputs.split
    dev_query = np.arange(len(actual))
    held_query = np.arange(len(held_labels))
    locked = np.asarray(split['large_holdout'])
    plan = {
        'development': (dev_query, actual, dev),
        'development_large': (dev_query[actual[:, 1] >= split['threshold_g']], actual, dev),
        'locked_large': (held_query, held_labels, held),
        'locked_large_above_class_max': (held_query[np.isin(locked, split['above_class_training_max'])], held_labels, held),
    }
    scores, differences, object_rows = {}, {}, []
    for name, (ids, labels, outputs) in plan.items():
        scores[name], differences[name], selected = collections(inputs, name, ids, labels, outputs, means)
        object_rows.extend(selected)
    ledger = output / 'single-rgb-predictions.csv'
    object_path = output / 'per-object-errors.csv'
    write_predictions(ledger, inputs, {'development': (split['development'], actual, dev),
                                      'locked_large': (split['large_holdout'], held_labels, held)})
    save_csv(object_path, object_rows)
    ranked = sorted(scores['development'], key=lambda arm: scores['development'][arm]['composite_error'])
    best = ranked[0]
    values = scores['development'][best]
    atomic_json(output / 'evaluation.json',
                {'seed': SCREEN_SEED, 'dataset_fingerprint': inputs.data.fingerprint, 'protocol_sha256': lock['protocol_sha256'],
                 'locked_models_sha256': sha256(output / 'locked-models.json'), 'prediction_sha256': sha256(ledger),
                 'object_errors_sha256': sha256(object_path), 'scores': scores, 'comparisons': differences,
                 'ranking': ranked, 'gate_passed': values['composite_error'] <= protocol['gate'],
                 'gate': protocol['gate'], 'source_reference': ref, 'transfer_strength': STRENGTH,
                 'image_inputs_per_prediction': 1, 'test_point_cloud_or_depth_images_read': 0,
                 'historical_benchmark_objects': len(held_labels), 'historical_benchmark_used_before': True,
                 'development_legacy_full_pipeline_only': True, 'volume_energy_train_mean': means.tolist(),
                 'bootstrap_draws': DRAWS})
    print(f"Lowest development composite {values['composite_error']:.4%} ({best}).", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--incumbent', type=Path, default=SCALE_STUDY)
    run(parser.parse_args())
