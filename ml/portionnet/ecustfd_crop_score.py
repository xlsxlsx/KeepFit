"""Score fixed-detection recognition heads by dish and photograph, with paired uncertainty."""

from collections import Counter

import numpy as np


def summarize(records, arms):
    """Return arm -> cohort -> subset. Quantity pairs are ordered volume (mL), mass (g)."""
    records = list(records)
    arms = tuple(arms)
    if not records or 'baseline' not in arms:
        raise ValueError('Need scored photographs and a baseline arm.')
    if len({r['photo'] for r in records}) != len(records):
        raise ValueError('Every photograph should occur once per training setup.')
    truth = np.array([[r['actual_ml'], r['actual_g']] for r in records], dtype=float)
    if not np.all(np.isfinite(truth) & (truth > 0)):
        raise ValueError('Cannot compute percentage errors with invalid measurements.')
    ids = np.array([r['id'] for r in records])
    cohort = np.array([r['cohort'] for r in records])
    view = np.array([r['view'] for r in records])
    known = np.array([str(r['both_known']).lower() == 'true' for r in records])
    expected = [Counter(r['expected'].split('|')) for r in records]

    errors, names_right, counts_right = {}, {}, {}
    for arm in arms:
        pred = np.array([[r[arm + '_ml'], r[arm + '_g']] for r in records], dtype=float)
        if not np.isfinite(pred).all():
            raise ValueError(f'Invalid predictions for {arm}')
        absolute = np.abs(pred - truth)
        errors[arm] = np.column_stack((absolute, 100 * absolute / truth))
        labels = [Counter(filter(None, r[arm + '_labels'].split('|'))) for r in records]
        names_right[arm] = np.array([one == other for one, other in zip(labels, expected)])
        counts_right[arm] = np.array([one.total() == other.total() for one, other in zip(labels, expected)])

    result = {arm: {} for arm in arms}
    ones = np.ones(len(records), dtype=bool)
    for cohort_name, membership in [('all', ones), ('first', cohort == 'first'), ('repeat', cohort == 'repeat')]:
        for arm in arms:
            result[arm][cohort_name] = {}
        for group_name, group in [('all', ones), ('top', view == 'top'), ('side', view == 'side'),
                                 ('both_known', known), ('any_unseen', ~known)]:
            photos = np.flatnonzero(membership & group)
            if not len(photos):
                continue
            plates = np.unique(ids[photos])
            rows_by_plate = [photos[ids[photos] == plate] for plate in plates]
            draws = np.random.default_rng(3031).integers(len(plates), size=(25000, len(plates)))
            # A plate with more photographs is still one observation in the primary endpoint.
            weights = np.zeros((len(draws), len(plates)), dtype=float)
            np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1 / len(plates))
            means = {arm: np.stack([errors[arm][indices].mean(axis=0) for indices in rows_by_plate])
                     for arm in arms}
            for arm in arms:
                by_dish = means[arm]
                diff = by_dish - means['baseline']
                mean, delta = by_dish.mean(axis=0), diff.mean(axis=0)
                photo_mean = errors[arm][photos].mean(axis=0)
                ci = np.quantile(weights @ by_dish, [.025, .975], axis=0).T
                paired_ci = np.quantile(weights @ diff, [.025, .975], axis=0).T
                count = counts_right[arm][photos]
                named = names_right[arm][photos]
                result[arm][cohort_name][group_name] = {
                    'photos': len(photos), 'dishes': len(plates), 'count_correct': int(count.sum()),
                    'all_names_correct': int(named.sum()), 'wrong_count': int((~count).sum()),
                    'wrong_names_at_correct_count': int((count & ~named).sum()),
                    'mae_ml_g_equal_dish': mean[:2].tolist(), 'mape_pct_equal_dish': mean[2:].tolist(),
                    'mae_ml_g_equal_photo': photo_mean[:2].tolist(), 'mape_pct_equal_photo': photo_mean[2:].tolist(),
                    'mae_ci95_by_dish': ci[:2].tolist(), 'mape_ci95_by_dish': ci[2:].tolist(),
                    'within_20_photos': (errors[arm][photos, 2:] <= 20).sum(axis=0).tolist(),
                    'vs_baseline': {'difference_mae': delta[:2].tolist(), 'difference_mape': delta[2:].tolist(),
                                    'mae_ci95': paired_ci[:2].tolist(), 'mape_ci95': paired_ci[2:].tolist()},
                }
    return result
