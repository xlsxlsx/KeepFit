"""Route clearly separated portions to the paired-food readout in isolated RGB renders."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase8_additivity as prior
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_seed7_additive_data import OUTPUT as RENDERS
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase8-component-gate-v1')
SHARES = (.2, .25, .3, .35)
GAPS = (3, 6, 9, 12, 16, 24, 32)
ARMS = ('original-only', 'additive-contrast')


def separated_gap(frame):
    mask = (frame[..., 0] > 2) | (frame[..., 1] > 2) | (frame[..., 2] > 2)
    total = int(mask.sum())
    width = np.zeros(len(SHARES), dtype=np.int32)
    if not total:
        return width
    shares = np.asarray(SHARES)
    for axis in (0, 1):
        count = mask.sum(axis=axis)
        occupied = np.flatnonzero(count)
        if len(occupied) < 2:
            continue
        intervals = np.diff(occupied) - 1
        mass = np.cumsum(count)[occupied[:-1]] / total
        supported = np.minimum(mass, 1. - mass)[:, None] >= shares
        width = np.maximum(width, np.max(supported * intervals[:, None], axis=0))
    return width


def profiles(data, ids):
    rgb = data.rgb_cache()
    return np.asarray([[separated_gap(rgb[key]) for key in row] for row in data.view_indices[ids]])


def choose(gaps, occupied, empty):
    options = []
    for j, share in enumerate(SHARES):
        for gap in GAPS:
            choices = {'min_share_of_foreground': share, 'min_gap_px': gap,
                       'ordinary_rate': float((gaps[..., j] >= gap).mean()),
                       'single_component_rate': float((empty[..., j] >= gap).mean()),
                       'pair_detection_rate': float((occupied[..., j] >= gap).mean())}
            options.append(choices)
    low_false_positive = [x for x in options if x['ordinary_rate'] <= .005 and x['single_component_rate'] <= .005]
    choice = max(low_false_positive, key=lambda x: (x['pair_detection_rate'], -x['ordinary_rate']), default=None)
    return choice, options


def gate(width, rule):
    if rule is None:
        return np.zeros(width.shape[:-1], dtype=bool)
    return width[..., SHARES.index(rule['min_share_of_foreground'])] >= rule['min_gap_px']


def load_pair_ledger(path, data, owners, digest):
    if sha256(path) != digest:
        raise ValueError('The original paired evaluation ledger changed.')
    labels = ('first-alone', 'second-alone', 'two-together')
    output = np.full((len(owners), len(labels), 4, 2), np.nan)
    positions = {tuple(data.objects[key]['object_id'] for key in pair): i for i, pair in enumerate(owners)}
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            key = positions[(row['first'], row['second'])], labels.index(row['state']), int(row['view'])
            if np.isfinite(output[key]).all():
                raise ValueError('Duplicate original rendered RGB.')
            output[key] = [float(row['volume_ml']), float(row['energy_kcal'])]
    if not np.isfinite(output).all():
        raise ValueError('Incomplete paired ledger.')
    return output


def run(stage):
    data = Development.load(PREPARED)
    lock = read_json(prior.OUTPUT / 'training-lock.json')
    renders = RENDERS / 'paired-renders.npz'
    manifest = read_json(RENDERS / 'render-manifest.json')
    if manifest['sha256'] != sha256(renders) or manifest['dataset'] != data.fingerprint:
        raise ValueError('The previously signed combined and separate RGBs changed.')
    with np.load(renders, allow_pickle=False) as z:
        owners = z['parents']
        np.testing.assert_array_equal(owners, lock['pairs'])
        frames = z['rgb']
    protocol = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'parent_lock_sha256': sha256(prior.OUTPUT / 'training-lock.json'),
                'render_archive_sha256': manifest['sha256'], 'query_images': 1, 'historical_test_evaluations': 0}
    record_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if record_path.exists():
            raise FileExistsError(record_path)
        training = profiles(data, data.train)
        pos = np.asarray([separated_gap(x) for x in frames.reshape(-1, *frames.shape[-3:])]).reshape(*frames.shape[:3], -1)
        choices, trials = choose(training, pos[:, 2], pos[:, :2])
        all_routed = np.zeros(pos.shape[:-1], dtype=bool)
        all_gates = np.zeros(training.shape[:-1], dtype=bool)
        for known, held, pair_train, pair_held in prior.object_folds(data, owners):
            k, q = (np.searchsorted(data.train, i) for i in (known, held))
            rule, _ = choose(training[k], pos[pair_train, 2], pos[pair_train, :2])
            all_routed[pair_held] = gate(pos[pair_held], rule)
            all_gates[q] = gate(training[q], rule)
        panels = [load_pair_ledger(prior.OUTPUT / f'held-pairs-{name}.csv', data, owners, lock['ledger_sha256'][name]) for name in ARMS]
        target = prior.pair_targets(data, owners)
        combined = np.where(all_routed[..., None], panels[1], panels[0])
        path = OUTPUT / 'held-pairs-gated.csv'
        OUTPUT.mkdir(parents=True, exist_ok=True)
        prior.export_pairs(path, data, owners, combined)
        inspection = {'ordinary_flagged': int(all_gates.sum()), 'ordinary_training_images': all_gates.size,
                      'combined_flagged': int(all_routed[:, 2].sum()), 'combined_training_images': all_routed[:, 2].size,
                      'separate_flagged': int(all_routed[:, :2].sum()), 'separate_training_images': all_routed[:, :2].size}
        atomic_json(record_path, {**protocol, 'selected': choices, 'trials': trials, 'held_capture': inspection,
                                  'held_pair_scores': prior.score_panels(combined, target), 'held_pairs_sha256': sha256(path),
                                  'fixed_development_evaluations': 0})
        print(choices, inspection, prior.score_panels(combined, target), flush=True)
        return
    record = read_json(record_path)
    if any(record[k] != v for k, v in protocol.items()):
        raise ValueError('The routed readout has lost its original training lock.')
    flags = gate(profiles(data, data.val), record['selected'])
    source = [prior.OUTPUT / f'development-{name}.csv' for name in ARMS]
    signed = read_json(prior.OUTPUT / 'results.json')['development']
    for path, name in zip(source, ARMS, strict=True):
        if signed[name]['ledger_sha256'] != sha256(path):
            raise ValueError('The routed model ledger changed.')
    initial, lifted = (open_ledger(p, data) for p in source)
    output = np.where(flags[..., None], lifted, initial)
    path = OUTPUT / 'gated-development.csv'
    if path.exists():
        raise FileExistsError(path)
    save_predictions(path, data, output, data.val)
    np.testing.assert_array_equal(open_ledger(path, data), output)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'flagged': int(flags.sum()), 'images': flags.size,
                                         'baseline': metrics(data, initial, data.val), 'candidate': metrics(data, output, data.val),
                                         'paired': paired(data, initial, output), 'test_evaluations': 0,
                                         'ledger_sha256': sha256(path), 'training_lock_sha256': sha256(record_path)})
    print(f'Routed {flags.sum()}/{flags.size} original development photos. Score {metrics(data, output, data.val)["selection_score"]:.6%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
