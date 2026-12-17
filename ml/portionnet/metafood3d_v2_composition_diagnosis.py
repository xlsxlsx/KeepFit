"""Audit training-only density variation in visually and semantically similar foods."""

import numpy as np

from . import metafood3d_v2_composition_mixture as mix
from . import metafood3d_v2_composition_portion_posterior as posterior
from .common import atomic_json, read_json, sha256


def nearest(rgb, recipe, fit, query, slots):
    # The references are instance prototypes seen only in the fitting fold.
    score = None
    for blocks in (rgb, recipe):
        for block, weight in zip(blocks, (.5, .25, .25), strict=True):
            anchor = mix.common.unit(block[fit].mean(1))
            view = mix.common.unit(block[query[:, None], slots])
            sim = (weight / 2.) * (view @ anchor.T)
            score = sim if score is None else score + sim
    ix = score.argmax(-1)
    return fit[ix], np.take_along_axis(score, ix[..., None], -1)[..., 0]


def run():
    data = mix.Development.load(mix.PREPARED)
    mass, _, workbook = mix.mixture_data(data)
    raw = mix.OUTPUT / 'training-oof.npz'
    plock = read_json(mix.OUTPUT / 'training-lock.json')
    if sha256(raw) != plock['oof_sha256']:
        raise ValueError('Unrecognized mixture training outputs.')
    with np.load(raw, allow_pickle=False) as a:
        np.testing.assert_array_equal(a['ids'], data.train)
        slots, parent, alternative = a['slots'], a['parent'][..., 1], a['12__paired__mass-times-density']
    result = mix.apply(parent, alternative, .125, 'both')
    kcal = data.targets[data.train, 1].astype(np.float64)
    density = kcal / mass
    rgb, _, rgb_sha = mix.common.rgb_inputs(data)
    recipe, _ = mix.irclip.verify_features(data, mix.irclip.IR_FEATURES, 768,
                                           ['recipe_crop', 'recipe_full', 'recipe_parts'])
    spread = np.full(len(data.train), np.nan)
    counts = np.zeros(len(data.train), dtype=int)
    neighbor = np.full_like(slots, -1)
    similarity = np.full(slots.shape, np.nan)
    for fit, held in data.folds(7):
        f, h = (np.searchsorted(data.train, group) for group in (fit, held))
        nn, similarity[h] = nearest(rgb, recipe, fit, held, slots[h])
        neighbor[h] = np.searchsorted(data.train, nn)
        for local, idx in enumerate(h):
            same = f[data.classes[fit] == data.classes[held[local]]]
            counts[idx] = len(same)
            if len(same) >= 3:
                spread[idx] = np.ptp(density[same])
    if np.any(neighbor < 0) or np.any(neighbor == np.arange(len(density))[:, None]):
        raise ValueError('Invalid neighbor or within-specimen leakage.')
    gap = abs(density[neighbor] - density[:, None])
    diff = abs(result - kcal[:, None]) - abs(parent - kcal[:, None])
    same = data.classes[data.train[neighbor]] == data.classes[data.train, None]

    def summarize(mask):
        mask = np.broadcast_to(mask, slots.shape)
        return {'photos': int(mask.sum()), 'distinct_foods': int(np.any(mask, 1).sum()),
                'mean_density_gap_kcal_g': float(gap[mask].mean()), 'fraction_same_class': float(same[mask].mean()),
                'baseline_kcal_mae': float(abs(parent - kcal[:, None])[mask].mean()),
                'paired_kcal_mae': float(abs(result - kcal[:, None])[mask].mean()), 'mean_change_kcal': float(diff[mask].mean())}

    high = np.quantile(similarity, .75)
    masks = {'all': np.ones_like(slots, bool), 'few_same_class_examples': (counts < 3)[:, None],
             'class_spread_at_least_one': (spread >= 1.)[:, None],
             'class_spread_under_one': (spread < 1.)[:, None], 'very_similar': similarity >= high,
             'very_similar_large_density_gap': (similarity >= high) & (gap >= 1.),
             'very_similar_small_density_gap': (similarity >= high) & (gap < 1.),
             'any_nearest_large_density_gap': gap >= 1., 'any_nearest_small_density_gap': gap < 1.,
             'same_class_large_density_gap': same & (gap >= 1.)}
    top = np.dstack((gap, similarity))
    records = []
    seen = set()
    flat = np.flatnonzero(masks['very_similar_large_density_gap'].ravel())
    for flat_id in flat[np.argsort(-top[..., 0].ravel()[flat])]:
        i, v = np.unravel_index(flat_id, slots.shape)
        near = neighbor[i, v]
        obj, other = (data.objects[data.train[x]] for x in (i, near))
        pair = tuple(sorted((obj['class_name'], other['class_name'])))
        if pair in seen:
            continue
        seen.add(pair)
        records.append({'food': obj['object_id'], 'neighbor': other['object_id'],
                        'density_kcal_per_g': [float(density[i]), float(density[near])],
                        'similarity': float(similarity[i, v]), 'same_class': bool(same[i, v])})
        if len(records) == 8:
            break
    report = {'dataset': data.fingerprint, 'training_workbook_sha256': workbook, 'images_per_query': 1,
              'training_oof_sha256': sha256(raw), 'rgb_sha256': rgb_sha, 'script_sha256': sha256(__file__),
              'development_reads_for_diagnosis': 0, 'training_foods': len(density), 'training_views': slots.size,
              'appearance_top_quartile': float(high), 'groups': {k: summarize(v) for k, v in masks.items()},
              'sample_pairs': records}
    atomic_json(mix.OUTPUT / 'nutrition-coverage.json', report)
    print(report['groups'], records, flush=True)


if __name__ == '__main__':
    run()
