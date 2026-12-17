"""Evaluate frozen per-food heads on visually confirmed context changes in unseen dates."""

import argparse
import itertools
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .common import atomic_json, fingerprint, read_json, sha256
from .compare_frozen_students import load_backbones
from .dataset import image_tensor
from .generalization_controls import SmallHeadNet
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G, SEEDS, head
from .nutrition5k_pilot_data import OUT, ROOT
from .nutrition5k_unchanged_pairs import CHANGES, MAX_SECONDS, SINGLE, match_added, source_snapshots, timestamp


MANIFEST = Path('research/portionnet/item-context-external-v1/manifest.json')
RUN = Path('models/portionnet/runs/nutrition5k-item-context-consistency-v1')
WEIGHTS = Path('.cache/portionnet-weights/hub/checkpoints')
ARMS = ('whole_rgb', 'whole_rgb_pair_consistency')
REFERENCE = 'training_class_median'
CLASS_INDEX = {key: index for index, (key, _, _) in enumerate(CLASSES)}
CLASS_IDS = {key: ids for key, _, ids in CLASSES}
ENCODER_FILES = {'vit': ('vit_b_16-c867db91.pth', 'c867db91'), 'resnet': ('resnet18-f37072fd.pth', 'f37072fd')}
WIDTH = 2561
EPOCH = 50


def read_cohort(manifest_path):
    manifest = read_json(manifest_path)
    assert manifest['fingerprint'] == fingerprint({k: v for k, v in manifest.items() if k != 'fingerprint'})
    assert all(sha256(path) == digest for path, digest in manifest['sources_sha256'].items())
    frozen_path = manifest_path.with_name('frozen-selection.json')
    frozen = read_json(frozen_path)
    assert manifest['selection_fingerprint'] == frozen['fingerprint']
    assert frozen['fingerprint'] == fingerprint({k: v for k, v in frozen.items() if k != 'fingerprint'})
    assert all(sha256(path) == digest for path, digest in frozen['sources_sha256'].items())
    assert len(manifest['rows']) == len(frozen['rows'])
    assert all(all(row[key] == value for key, value in planned.items())
               for row, planned in zip(manifest['rows'], frozen['rows'], strict=True))
    pilot = read_json(OUT / 'dataset.json')
    assert pilot['fingerprint'] == fingerprint({k: v for k, v in pilot.items() if k != 'fingerprint'})
    pilot_dates = {row['date_group'] for row in pilot['rows']}
    pilot_ids = {row['dish_id'] for row in pilot['rows']}
    source = ROOT / 'dish_metadata_cafe1.csv'
    assert sha256(source) == pilot['sources'][source.name]
    split_sources = [ROOT / name for name in ('depth_train_ids.txt', 'depth_test_ids.txt', 'rgb_test_ids.txt')]
    depth_train, depth_test, rgb_test = (set(path.read_text(encoding='utf-8').split()) for path in split_sources)
    accepted = []
    status_counts = Counter()
    for row in manifest['rows']:
        status = row['review_status']
        assert status in ('confirmed', 'excluded', 'pending') and row['confirmed'] is (status == 'confirmed')
        status_counts[status] += 1
        if row['confirmed']:
            assert row['change'] in CHANGES
            accepted.append(row)
    if not accepted or status_counts['pending']:
        raise ValueError('The external manifest needs completed reviews and at least one confirmed row.')
    before_after = [(r['before_dish_id'], r['after_dish_id']) for r in accepted]
    wanted = set(itertools.chain.from_iterable(before_after))
    assert wanted <= depth_train and not wanted & (pilot_ids | depth_test | rgb_test)
    chronological, records = source_snapshots(wanted)
    adjacency = set(itertools.pairwise(chronological))
    frames, transitions = {}, {}
    checked = []
    for row in accepted:
        before, after = row['before_dish_id'], row['after_dish_id']
        assert row['split'] == 'external_dev' and row['class_key'] in CLASS_INDEX
        before_s, after_s = (timestamp(dish) for dish in (before, after))
        dates = [datetime.fromtimestamp(seconds, timezone.utc).date().isoformat() for seconds in (before_s, after_s)]
        assert dates[0] == dates[1] == row['date_group'] and dates[0] not in pilot_dates
        transition = (before, after)
        assert transition in adjacency and 0 < after_s - before_s <= MAX_SECONDS, transition
        assert row['elapsed_seconds'] == after_s - before_s and row['metadata_tier'] == SINGLE
        assert transitions.setdefault(row['image_pair_id'], transition) == transition
        match = match_added(records[before], records[after])
        assert match is not None, transition
        additions, delta, added_mass = match
        assert len(additions) == 1 and row['added_ingredients'] == additions
        assert row['plate_total_delta_g'] == delta
        added_id = additions[0]['ingredient_id']
        ingredient_ids = CLASS_IDS[row['class_key']]
        assert int(added_id.rsplit('_', 1)[1]) not in ingredient_ids
        target_ids = {key for key in records[before][1] if int(key.rsplit('_', 1)[1]) in ingredient_ids}
        assert target_ids == set(row['item_ids'])
        masses = [float(sum(records[dish][1][key][1] for key in target_ids)) for dish in (before, after)]
        assert masses[0] == masses[1] == row['weight_g'] and masses[0] >= ITEM_MIN_G
        assert masses == [row['before_weight_g'], row['after_weight_g']]
        for position, dish in (('before', before), ('after', after)):
            rgb = Path(row[f'{position}_rgb_path'])
            digest = row[f'{position}_rgb_sha256']
            assert frames.setdefault(dish, (rgb.resolve(), digest)) == (rgb.resolve(), digest)
        checked.append({**row, 'before_true_g': masses[0], 'after_true_g': masses[1],
                        'added_item_id': added_id, 'added_item_g': added_mass})
    assert len({row['pair_id'] for row in accepted}) == len(accepted)
    assert len({(r['before_dish_id'], r['after_dish_id'], r['class_key']) for r in accepted}) == len(accepted)
    assert len(set(transitions.values())) == len(transitions)
    assert len(frames) == 2 * len(transitions), 'The same frame belongs to multiple transitions.'
    for path, digest in frames.values():
        assert sha256(path) == digest, path
    assert all(frames[row['before_dish_id']][1] != frames[row['after_dish_id']][1] for row in checked)
    provenance = {'pilot_fingerprint': pilot['fingerprint'], 'manifest_sha256': sha256(manifest_path),
                  'frozen_selection_sha256': sha256(frozen_path),
                  'scale_metadata_sha256': sha256(source), 'split_sha256': {path.name: sha256(path) for path in split_sources}}
    coverage = {'confirmed_item_pairs': len(checked), 'confirmed_transitions': len(transitions), 'frames': len(frames),
                'manifest_review_status': dict(status_counts),
                'class_items': dict(Counter(r['class_key'] for r in checked)),
                'date_items': dict(Counter(r['date_group'] for r in checked)),
                'date_transitions': dict(Counter(next(r['date_group'] for r in checked if r['image_pair_id'] == pair)
                                                 for pair in transitions))}
    return checked, frames, provenance, coverage


def load_checkpoints(run_dir, pilot_fingerprint):
    config = read_json(run_dir / 'config.json')
    assert config['dataset_fingerprint'] == pilot_fingerprint
    assert (tuple(config['arms']), tuple(config['seeds']), config['epochs']) == (ARMS, SEEDS, EPOCH)
    assert config['official_test_evaluations'] == 0
    stamp = fingerprint(config)
    trials, digests = {}, {}
    for arm, seed in itertools.product(ARMS, SEEDS):
        name = f'{arm}-seed{seed}.pt'
        path = run_dir / name
        record = torch.load(path, map_location='cpu', weights_only=True)
        assert (record['arm'], record['seed'], record['epoch']) == (arm, seed, EPOCH)
        assert record['config_fingerprint'] == stamp
        center, scale = record['mean'], record['scale']
        assert center.shape == scale.shape == (WIDTH,) and torch.isfinite(center).all()
        assert torch.isfinite(scale).all() and (scale > 0).all()
        model = head(WIDTH).eval().requires_grad_(False)
        model.load_state_dict(record['weight'])
        medians = record['training_class_medians_g']
        assert set(medians) == set(CLASS_INDEX) and all(math.isfinite(w) and w >= ITEM_MIN_G for w in medians.values())
        trials[arm, seed] = (model, center, scale, medians)
        digests[name] = sha256(path)
    reference = trials[ARMS[0], SEEDS[0]][3]
    for _, center, scale, medians in trials.values():
        assert medians == reference
        assert torch.equal(center, trials[ARMS[0], SEEDS[0]][1]) and torch.equal(scale, trials[ARMS[0], SEEDS[0]][2])
    return trials, reference, digests, stamp


def encode_rgb(frames):
    weights, digests = {}, {}
    for key, (filename, expected_prefix) in ENCODER_FILES.items():
        path = WEIGHTS / filename
        digest = sha256(path)
        assert digest.startswith(expected_prefix), path
        weights[key] = torch.load(path, map_location='cpu', weights_only=True)
        digests[filename] = digest
    encoder = SmallHeadNet(92).eval().requires_grad_(False)
    load_backbones(encoder, weights)
    image_ids = sorted(frames)
    tensors = []
    for dish in image_ids:
        with Image.open(frames[dish][0]) as image:
            assert image.size == (640, 480), dish
            tensors.append(image_tensor(image))
    with torch.inference_mode():
        features = torch.cat([encoder.encode(batch) for batch in torch.stack(tensors).split(8)])
    assert features.shape == (len(image_ids), 1280) and torch.isfinite(features).all()
    padded = torch.cat([features, features.new_zeros((len(image_ids), WIDTH - 1280))], dim=1)
    return dict(zip(image_ids, padded)), digests


def predict_rows(rows, features, trials, reference):
    before = torch.stack([features[row['before_dish_id']] for row in rows])
    after = torch.stack([features[row['after_dish_id']] for row in rows])
    labels = torch.tensor([CLASS_INDEX[row['class_key']] for row in rows])
    median = torch.tensor([reference[row['class_key']] for row in rows], dtype=torch.float32)
    baseline = median.numpy().astype(np.float64)
    results = {REFERENCE: np.broadcast_to(np.column_stack((baseline, baseline)), (len(SEEDS), len(rows), 2))}
    with torch.inference_mode():
        for arm in ARMS:
            predictions = []
            for seed in SEEDS:
                model, center, scale, _ = trials[arm, seed]
                grams = []
                for inputs in (before, after):
                    residual = model((inputs - center) / scale).gather(1, labels[:, None]).squeeze(1)
                    grams.append(torch.expm1(residual + torch.log1p(median)).clamp_min(0))
                predictions.append(torch.stack(grams, dim=1).numpy().astype(np.float64))
            results[arm] = np.stack(predictions)
            assert np.isfinite(results[arm]).all()
    return results


def metric_arrays(predictions, truth):
    error = predictions - truth[None, :, :]
    drift = predictions[:, :, 1] - predictions[:, :, 0]
    return {'absolute_drift_g': np.abs(drift), 'signed_drift_g': drift,
            'before_mae_g': np.abs(error[:, :, 0]), 'after_mae_g': np.abs(error[:, :, 1]),
            'before_bias_g': error[:, :, 0], 'after_bias_g': error[:, :, 1],
            'both_frames_mae_g': np.abs(error).mean(axis=2)}


def summarize(arrays, weights):
    scores = {arm: {metric: values @ weights for metric, values in metrics.items()} for arm, metrics in arrays.items()}
    paired = {}
    for metric in ('absolute_drift_g', 'before_mae_g', 'after_mae_g', 'both_frames_mae_g'):
        delta = scores[ARMS[0]][metric] - scores[ARMS[1]][metric]
        paired[metric] = {'mean': float(delta.mean()), 'by_seed': dict(zip(SEEDS, delta.tolist())),
                          'improved_seeds': int((delta > 1e-8).sum())}
    return {'n_item_pairs': int(np.count_nonzero(weights)),
            'metrics_by_arm': {arm: {key: {'mean': float(values.mean()), 'by_seed': dict(zip(SEEDS, values.tolist()))}
                                     for key, values in metrics.items()} for arm, metrics in scores.items()},
            'paired_error_reduction_g': paired}


def equal_weights(groups):
    sizes = Counter(groups)
    return np.array([1 / (len(sizes) * sizes[group]) for group in groups])


def masked_weights(weights, selected):
    filtered = weights * selected
    return filtered / filtered.sum()


def evaluate(args):
    rows, frames, provenance, coverage = read_cohort(args.manifest)
    if args.check_only:
        print(json.dumps(coverage, ensure_ascii=False))
        return
    if not (args.run / 'summary.json').is_file():
        raise FileNotFoundError('The fixed-epoch run must finish before loading external evaluation checkpoints.')
    torch.set_num_threads(args.threads)
    trials, reference, checkpoint_sha, stamp = load_checkpoints(args.run, provenance['pilot_fingerprint'])
    features, encoder_sha = encode_rgb(frames)
    predictions = predict_rows(rows, features, trials, reference)
    truth = np.array([[row['before_true_g'], row['after_true_g']] for row in rows])
    arrays = {arm: metric_arrays(values, truth) for arm, values in predictions.items()}
    date_groups = [r['date_group'] for r in rows]
    transition_groups = np.array([r['image_pair_id'] for r in rows])
    change_groups = np.array([r['change'] for r in rows])
    item_weights = np.ones(len(rows)) / len(rows)
    pair_weights = equal_weights(transition_groups)
    by_date = {date: masked_weights(pair_weights, np.array(date_groups) == date) for date in sorted(set(date_groups))}
    date_weights = np.mean(list(by_date.values()), axis=0)
    groups = {'item_equal': summarize(arrays, item_weights), 'transition_equal': summarize(arrays, pair_weights),
              'date_equal': summarize(arrays, date_weights)}
    by_change = {}
    for change in sorted(set(change_groups)):
        selected = change_groups == change
        weights = np.zeros(len(rows))
        weights[selected] = equal_weights(transition_groups[selected])
        by_change[change] = summarize(arrays, weights)
    details = []
    print_fields = ('pair_id', 'image_pair_id', 'class_key', 'date_group', 'before_dish_id', 'after_dish_id',
                    'before_true_g', 'after_true_g', 'added_item_id', 'added_item_g', 'elapsed_seconds', 'change')
    for index, row in enumerate(rows):
        details.append({**{key: row[key] for key in print_fields if key in row}, 'prediction_g': {
            arm: dict(zip(SEEDS, values[:, index, :].tolist())) for arm, values in predictions.items()},
        })
    payload = {
        'scope': 'Frozen CPU inference with known food classes on a visually selected Nutrition5k Cafe1 external development subset.',
        'units': 'Grams. Bias = prediction − measured mass. Drift = after − before. Paired reduction = baseline error − consistency error.',
        'aggregation': 'A transition averages its food items, and date summaries weight transitions equally. Seed-level metrics are averaged after computing errors.',
        'limits': ('The constant training median predicts zero drift and may have large mass error. Segment or classification '
                   'quality is outside this conditional test. Visually accepted transitions are a small nonrandom subset.'),
        'epoch': EPOCH, 'seeds': SEEDS, 'official_test_evaluations': 0, 'coverage': coverage,
        'provenance': {**provenance, 'training_config_fingerprint': stamp, 'checkpoint_sha256': checkpoint_sha,
                       'encoder_sha256': encoder_sha},
        'groups': groups, 'per_date': {date: summarize(arrays, weights) for date, weights in by_date.items()},
        'per_change': by_change,
        'per_transition': {pair: summarize(arrays, masked_weights(item_weights, transition_groups == pair))
                           for pair in sorted(set(transition_groups))},
        'prediction_frame_order': ['before', 'after'], 'rows': details,
    }
    output = args.output or (args.run / 'external-context-summary.json')
    atomic_json(output, payload)
    print(json.dumps({'coverage': coverage, 'transition_equal': groups['transition_equal']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--check-only', action='store_true', help='Verify source rows and RGB hashes without loading models.')
    evaluate(parser.parse_args())
