"""Check whether the distilled map improves allocation to equal-visible-area regions."""

import numpy as np

from . import metafood3d_v2_local_geometry_distill as study
from . import metafood3d_v2_split_localization as split
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


def main():
    data = Development.load(PREPARED)
    ids, slots, _ = study.cells.land.signed_rows(data)
    held = np.isin(ids, data.val)
    ids, slots = ids[held], slots[held]
    path = study.OUTPUT / 'development-maps.npz'
    digest = sha256(path)
    if digest != read_json(study.OUTPUT / 'results.json')['map_sha256']:
        raise ValueError('The held map archive changed.')
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(ids, archive['ids'])
        np.testing.assert_array_equal(slots, archive['slots'])
        support = archive['support']
        truth = archive['target'] * support
        methods = {name: np.stack([archive[f'{name}_{seed}_relative_thickness'] for seed in study.SEEDS])
                   for name in ('global_profile', 'aligned', 'shuffled', 'wrong_specimen')}
    photos = study.photo_features(data, ids, slots)
    area = study.pool_cells(photos[:, 0]).reshape(support.shape) * support
    methods['visible_area'] = np.broadcast_to(area, methods['aligned'].shape)
    # Equal-area cuts only use the photo. Every method allocates the same carried-in volume.
    grid = (-1, study.GRID, study.GRID)
    draw = np.random.default_rng(784).integers(len(data.val), size=(12000, len(data.val)))
    scores = {}
    for count in (2, 4):
        directions = []
        for axis in (1, 2):
            area_columns = area.reshape(grid).sum(axis)
            boundaries = split.regions(area_columns.astype(float), count, True)[:, None]
            def region_shares(cells):
                columns = cells.reshape(grid).sum(axis).astype(float)[:, None]
                return split.share(columns, boundaries)[:, 0]
            expected = region_shares(truth)
            by_arm = {name: np.stack([50 * abs(region_shares(v) - expected).sum(1)
                                      for v in values]).mean(0) for name, values in methods.items()}
            directions.append(by_arm)
        merged = {name: np.mean([row[name] for row in directions], axis=0) for name in methods}
        scores[count] = {'misallocated_share_pp': {k: float(v.mean()) for k, v in merged.items()},
                         'paired_vs_aligned': {k: study.intervals(v, merged['aligned'], draw)
                                               for k, v in merged.items() if k != 'aligned'}}
    atomic_json(study.OUTPUT / 'regional-results.json', {'map_sha256': digest, 'code_sha256': sha256(__file__),
                'dataset': data.fingerprint, 'objects': len(data.val), 'views': len(ids),
                'historical_test_scores': 0, 'scores': scores,
                'target': 'shares of convex scan ray thickness on RGB foreground, equal-visible-area cuts'})
    print(scores, flush=True)


if __name__ == '__main__':
    main()
