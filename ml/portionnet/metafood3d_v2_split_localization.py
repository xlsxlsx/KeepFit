"""Verify single-image regional hull-volume shares against perspective-correct scan projections."""

from itertools import product
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


ROOT = Path('research/portionnet')
PHOTO = ROOT / 'portionnet-conserved-ray-map-v1'
SCAN = ROOT / 'portionnet-registered-ray-maps-v1'
OUTPUT = ROOT / 'portionnet-split-localization-v1'
COUNTS = (2, 4, 8)
AXES = {'left-right': -2, 'top-bottom': -1}


def source(data):
    p = PHOTO / 'single-photo-thickness-and-volume.npz'
    t = SCAN / 'dev-maps.npz'
    geom = read_json(SCAN / 'maps.json')
    if (geom['dataset'] != data.fingerprint or sha256(t) != geom['files']['dev']
            or sha256(p) != read_json(PHOTO / 'results.json')['map_sha256']):
        raise ValueError('Input receipt mismatch.')
    with np.load(p) as pred, np.load(t) as truth:
        np.testing.assert_array_equal(pred['ids'], data.val)
        np.testing.assert_array_equal(truth['ids'], data.val)
        model = pred['cell_scan_hull_volume_native_cubed'].astype(np.float64)
        total = pred['total_hull_native_cubed']
        np.testing.assert_allclose(model.sum((-2, -1)), total, rtol=2.e-6, atol=0.)
        # Channel 1 includes the perspective volume Jacobian for the camera ray.
        answer = truth['targets'][:, :, 1].astype(np.float64)
        area = truth['photos'][:, :, 0].astype(np.float64)
    expected = (len(data.val), VIEWS, geom['grid'], geom['grid'])
    if not all(v.shape == expected and (v >= 0).all() and np.isfinite(v).all() for v in (model, answer, area)):
        raise ValueError('Incomplete projected arrays.')
    return model, answer, area, {'photo_volumes': sha256(p), 'scan_projections': sha256(t)}


def regions(area, parts, equal_area):
    # We use one common image-only division for every method and the reference scan.
    n = area.shape[-1]
    widths = area/area.sum(-1, keepdims=True) if equal_area else np.full_like(area, 1./n)
    end = widths.cumsum(-1)
    start = end - widths
    limits = np.linspace(0., 1., parts + 1)
    overlap = np.maximum(0., np.minimum(end[..., None], limits[1:]) - np.maximum(start[..., None], limits[:-1]))
    fractions = np.divide(overlap, widths[..., None], out=np.zeros_like(overlap), where=widths[..., None] > 0.)
    # A whole empty column can still have scan-hull volume. Assign it to the adjacent band.
    zero = widths == 0
    nearest = np.minimum((np.round(end[zero], 12)*parts).astype(int), parts-1)
    fractions[zero] = np.eye(parts)[nearest]
    np.testing.assert_allclose(fractions.sum(-1), 1., atol=1.e-10, rtol=0.)
    return fractions


def share(cols, boundaries):
    subtotal = np.einsum('nvc,nvck->nvk', cols, boundaries)
    out = subtotal / cols.sum(-1, keepdims=True)
    np.testing.assert_allclose(out.sum(-1), 1., atol=1.e-11)
    return out


def paired_interval(change, boot):
    return {'mean_pp': float(change.mean()), 'ci95_pp': np.quantile(change[boot].mean(1), [.025, .975]).tolist(),
            'improved_equal_worse': [int((change < -1.e-9).sum()), int((abs(change) <= 1.e-9).sum()),
                                     int((change > 1.e-9).sum())]}


def sides(truth, predictions):
    # For halves, the larger side is practically meaningful only if its advantage exceeds ten points.
    ordered = np.sort(truth, axis=-1)
    meaningful = ordered[..., -1] - ordered[..., -2] >= .10
    result = {'n_images': int(meaningful.sum())}
    for tag, est in predictions.items():
        is_max = abs(est - est.max(-1, keepdims=True)) < 1.e-10
        tied_credit = np.take_along_axis(is_max, truth.argmax(-1)[..., None], axis=-1)[..., 0] / is_max.sum(-1)
        result[tag] = float(tied_credit[meaningful].mean()) if meaningful.any() else None
    return result


def run():
    data = Development.load(PREPARED)
    model, true, area, refs = source(data)
    labels = data.targets[data.val, 0]
    upper = float(np.quantile(data.targets[data.train, 0].astype(float), .75))
    lower = float(np.quantile(data.targets[data.train, 0].astype(float), .25))
    groups = {'all': np.ones(len(model), bool), 'small': labels <= lower, 'middle': (labels > lower) & (labels < upper),
              'large': labels >= upper}
    rng = np.random.default_rng(1426)
    boots = {k: rng.integers(mask.sum(), size=(12000, mask.sum())) for k, mask in groups.items()}
    methods = ('uniform', 'visible-area', 'thickness', 'wrong-direction')
    archive, score, by_bands = {}, {}, {}
    for rule, parts in product(('width', 'visible-area'), COUNTS):
        prefix = f'{rule}_{parts}'
        pooled = {k: [] for k in methods}
        for direction, axis in AXES.items():
            key = f'{prefix}_{direction}'
            projected = area.sum(axis=axis)
            bounds = regions(projected, parts, rule == 'visible-area')
            target = share(true.sum(axis=axis), bounds)
            estimated = {'uniform': np.full_like(target, 1/parts), 'visible-area': share(projected, bounds),
                         'thickness': share(model.sum(axis=axis), bounds),
                         'wrong-direction': share(model.sum(axis=axis)[..., ::-1], bounds)}
            if rule == 'visible-area':
                np.testing.assert_allclose(estimated['visible-area'], 1./parts, atol=1.e-10)
            archive[key+'_scan'] = target.astype('f4')
            archive[key+'_thickness'] = estimated['thickness'].astype('f4')
            archive[key+'_visible-area'] = estimated['visible-area'].astype('f4')
            errors = {k: 50*abs(v-target).sum(-1) for k,v in estimated.items()}
            for k,v in errors.items():
                pooled[k].append(v.mean(1))
            score[key] = {'misallocated_share_pp': {k: float(v.mean()) for k,v in errors.items()},
                          'mean_absolute_error_per_band_pp': {k: float(2*v.mean()/parts) for k,v in errors.items()},
                          'p90_image_misallocated_share_pp': {k: float(np.quantile(v,.90)) for k,v in errors.items()},
                          'thickness_minus_area': paired_interval((errors['thickness'] - errors['visible-area']).mean(1), boots['all']),
                          'thickness_minus_uniform': paired_interval((errors['thickness'] - errors['uniform']).mean(1), boots['all']),
                          'identify_largest_if_10pp_clear': sides(target,estimated)}
        combined = {k: np.mean(v,axis=0) for k,v in pooled.items()}
        by_bands[prefix] = {grp: {'foods': int(mask.sum()),
                                  'misallocated_share_pp': {k:float(v[mask].mean()) for k,v in combined.items()},
                                  'thickness_minus_area': paired_interval((combined['thickness']-combined['visible-area'])[mask],boots[grp])}
                            for grp,mask in groups.items()}
        archive[prefix+'_specimen_tv'] = np.stack([combined[k] for k in methods],axis=-1)
    objects = np.array([data.objects[i]['object_id'] for i in data.val])
    eight = archive['width_8_specimen_tv']
    delta = eight[:,2] - eight[:,1]
    examples = []
    for i in np.r_[np.argsort(delta)[:3], np.argsort(-delta)[:3]]:
        examples.append({'food':str(objects[i]),'object_index':int(i),'uniform_tv_pp':float(eight[i,0]),
                         'area_tv_pp':float(eight[i,1]),'thickness_tv_pp':float(eight[i,2]),
                         'change_pp':float(delta[i])})
    OUTPUT.mkdir(parents=True,exist_ok=True)
    path = OUTPUT / 'regional-shares.npz'
    np.savez_compressed(path, ids=data.val, object_names=objects, view_slots=np.arange(VIEWS), **archive)
    params = {'formula':'100 * sum(abs(predicted share - reference share)) / 2 for each single photo and axis',
              'groups_based_on_training_measured_volume_ml':{'q25':lower,'q75':upper}, 'food_bootstrap_draws':12000,
              'bootstrap_seed':1426,'held_objects':len(model),'photos_per_object':VIEWS,'methods':list(methods),
              'reference':'perspective-correct cell volume of reconstructed 1024-point convex hull in scan bounding box',
              'image_features':'same photograph, normalized bounding-box coordinates',
              'within_cell_assumption_for_equal_area':'uniform width inside each of the sixteen columns/rows',
              'history_test_scores':0,'no_change_to_primary_model':True}
    atomic_json(OUTPUT/'results.json',{'dataset':data.fingerprint,'code_sha256':sha256(__file__),'inputs':refs,
                'archive_sha256':sha256(path),'protocol':params,'directions':score,'both_directions':by_bands,
                'best_and_worst_eight_equal_width':examples})
    print('Regional volume share',[(k,v['all']) for k,v in by_bands.items()],flush=True)


if __name__ == '__main__':
    run()
