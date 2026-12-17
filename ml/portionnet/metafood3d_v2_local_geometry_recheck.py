"""Re-score frozen single-image students for spatial allocation and integrated thickness."""

import csv

import numpy as np

from . import metafood3d_v2_local_geometry_distill as study
from . import metafood3d_v2_split_localization as split
from .common import atomic_json, read_json, sha256


def spatial_errors(maps, area, references):
    """Keep the four RGB-defined strips fixed, including across scan references."""
    losses = {key: [] for key in references}
    for axis in (1, 2):
        def columns(values):
            return values.reshape(-1, study.GRID, study.GRID).sum(axis).astype(float)[:, None]

        cuts = split.regions(columns(area), 4, True)
        allocation = np.stack([split.share(columns(m), cuts)[:, 0] for m in maps])
        for key, truth in references.items():
            target = split.share(columns(truth), cuts)[:, 0]
            losses[key].append(50 * abs(allocation - target).sum(-1).mean(0))
    return {key: np.mean(axes, axis=0) for key, axes in losses.items()}


def summarize(errors, draw):
    # study.intervals compares after to before, and counts wins for after.
    return {'mean_pct': {k: float(v.mean()) for k, v in errors.items()},
            'aligned_minus_control_pp': {
                k: study.intervals(v, errors['aligned'], draw) for k, v in errors.items()
                if k != 'aligned'}}


def main():
    root = study.OUTPUT
    receipt = read_json(root / 'results.json')
    files = {'map_sha256': root / 'development-maps.npz',
             'prediction_sha256': root / 'development-predictions.csv',
             'dev_scan_sha256': study.rays.OUTPUT / 'dev-maps.npz',
             'training_lock_sha256': root / 'training-lock.json'}
    hashes = {key: sha256(path) for key, path in files.items()}
    if any(receipt[key] != digest for key, digest in hashes.items()):
        raise ValueError('Input differs from the archived development run.')
    lock = read_json(files['training_lock_sha256'])
    if sha256(study.__file__) != lock['source_sha256'] or tuple(lock['seeds']) != study.SEEDS:
        raise ValueError('The student code or seeds changed.')
    with np.load(files['map_sha256']) as saved, np.load(files['dev_scan_sha256']) as scan:
        n = len(scan['ids'])
        views = study.VIEWS
        np.testing.assert_array_equal(saved['ids'], scan['ids'].repeat(views))
        np.testing.assert_array_equal(saved['slots'], np.tile(np.arange(views), n))
        photos = scan['photos'].astype('f4').reshape(n * views, 4, 16, 16)
        _, bands = study.group_pixels(photos)
        support = bands.sum(-1)
        np.testing.assert_array_equal(support, saved['support'])
        area = study.pool_cells(photos[:, 0]).reshape(support.shape) * support
        raw, effective = study.pool_cells(scan['targets'].astype('f4')).reshape(
            n * views, 2, -1).transpose(1, 0, 2)
        np.testing.assert_array_equal(raw, saved['target'])
        maps = {arm: np.stack([saved[f'{arm}_{s}_relative_thickness'] for s in study.SEEDS])
                for arm in ('aligned', 'shuffled', 'wrong_specimen', 'global_profile')}

    draw = np.random.default_rng(784).integers(n, size=(12000, n))
    references = {'raw_foreground': raw * support, 'perspective_foreground': effective * support,
                  'perspective_full_hull': effective}
    target_sum = references['raw_foreground'].sum(-1, dtype=float)
    total = {arm: 100 * abs(values.sum(-1, dtype=float) / target_sum - 1).mean(0)
             for arm, values in maps.items()}
    by_arm = {arm: spatial_errors(values, area, references)
              for arm, values in {**maps, 'visible_area': area[None]}.items()}
    prior = read_json(root / 'regional-results.json')['scores']['4']['misallocated_share_pp']
    for arm, score in prior.items():
        np.testing.assert_allclose(by_arm[arm]['raw_foreground'].mean(), score, atol=1.e-6)

    # Shuffle the same predicted values within contour bands after clipping.
    # This intervenes on location alone. Each seed and each view keeps its own total.
    seeds = list(range(4731, 4763))
    shuffles = []
    aligned = maps['aligned']
    for seed in seeds:
        order = study.permutation(bands, seed)
        moved = np.take_along_axis(aligned, order[None], axis=-1)
        np.testing.assert_array_equal(moved.sum(-1, dtype=float), aligned.sum(-1, dtype=float))
        shuffles.append(spatial_errors(moved, area, references))
    by_arm['aligned_map_permuted'] = {
        k: np.mean([row[k] for row in shuffles], axis=0) for k in references}
    regional = {key: summarize({k: errs[key] for k, errs in by_arm.items()}, draw)
                for key in references}

    with files['prediction_sha256'].open(encoding='utf-8-sig', newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if r['arm'] == 'aligned']
    if len(rows) != n * views * len(study.SEEDS):
        raise ValueError('Missing aligned predictions.')
    normal, permuted, truth = (np.array([float(r[k]) for r in rows]) for k in
                               ('volume_ml', 'permuted_volume_ml', 'true_volume_ml'))
    output = root.parent / 'portionnet-local-geometry-recheck-v1' / 'results.json'
    output.parent.mkdir(exist_ok=True)
    atomic_json(output, {'inputs': hashes, 'source_sha256': sha256(__file__),
                'development_objects': n, 'views_per_object': views, 'seeds': list(study.SEEDS),
                'map_permutation_seeds': seeds, 'bootstrap_seed': 784, 'paired_draws': len(draw),
                'delta_definition': 'paired delta = aligned error minus control, negative favors aligned',
                'raw_thickness_sum_mape': summarize(total, draw),
                'four_strip_misallocated_share': regional,
                'archived_direct_head_permutation': {
                    'mean_absolute_prediction_shift_ml': float(abs(permuted - normal).mean()),
                    'mae_change_ml': float((abs(permuted - truth) - abs(normal - truth)).mean())},
                'historical_test_evaluations': 0, 'training_steps': 0})
    print(output)


if __name__ == '__main__':
    main()
