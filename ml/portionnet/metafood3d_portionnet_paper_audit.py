"""Measure sensitivity to image-level splitting and transformed-space scoring."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_phase7_scale_pairs as source
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_smoke import WORKBOOK, read_workbook
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-paper-protocol-audit-v1')
HELD_SLOTS = np.array([1, 6, 11, 16])


def same_predictions(physical, truth):
    positive = truth > 0.
    out = {}
    for name, inverse in (('physical', lambda x: x), ('log1p', np.log1p)):
        y, guess = inverse(truth), inverse(physical)
        err = np.abs(guess - y)
        mape = np.divide(err, y, out=np.zeros_like(err), where=(y > 0.))
        out[name] = {'mae': err.mean((0, 1)).tolist(),
                     'mape_pct': [float(mape[positive[:, 0, i], :, i].mean() * 100.) for i in (0, 1)]}
    return out


def nearest(data, visual, indexes, held):
    training_objects = indexes // VIEWS
    query_objects = held // VIEWS
    total = np.zeros((len(held), len(indexes)), dtype=np.float32)
    for x, weight in zip(visual, (.5, .25, .25), strict=True):
        rows = x.reshape(-1, x.shape[-1])
        fitted = rows[indexes]
        center = fitted.mean(0)
        total += weight * (common.unit(rows[held] - center) @ common.unit(fitted - center).T)
    picked = training_objects[total.argmax(1)]
    truth, forecast = (data.targets[part].astype(np.float64) for part in (query_objects, picked))
    return (picked == query_objects), (data.classes[picked] == data.classes[query_objects]), np.abs(forecast - truth), truth


def controls(data, visual):
    rng = np.random.default_rng(7)
    available = np.setdiff1d(np.arange(VIEWS), HELD_SLOTS)
    outputs = {'object-isolated': [], 'same-object-other-views-control': []}
    for fit, held in data.folds(7):
        valid = (fit[:, None] * VIEWS + np.arange(VIEWS)).ravel()
        query = (held[:, None] * VIEWS + HELD_SLOTS).ravel()
        permitted = (held[:, None] * VIEWS + available).ravel()
        overlap = np.r_[rng.choice(valid, size=len(valid) - len(permitted), replace=False), permitted]
        if np.intersect1d(query, overlap).size or np.intersect1d(fit, held).size or len(overlap) != len(valid):
            raise ValueError('The held image identities and equal training image counts must be preserved.')
        outputs['object-isolated'].append(nearest(data, visual, valid, query))
        outputs['same-object-other-views-control'].append(nearest(data, visual, overlap, query))
    summary = {}
    for name, vals in outputs.items():
        same, identity, error, truth = [np.concatenate(v) for v in zip(*vals, strict=True)]
        relative = np.divide(error, truth, out=np.zeros_like(error), where=truth > 0.)
        summary[name] = {'rows': len(same), 'same_object_neighbor_pct': float(same.mean() * 100.),
                         'class_accuracy_pct': float(identity.mean() * 100.), 'physical_mae_ml_kcal': error.mean(0).tolist(),
                         'physical_mape_pct': [float(100. * relative[truth[:, j] > 0., j].mean()) for j in (0, 1)]}
    return summary


def workbook_key_audit(data):
    index = read_json(data.root / 'dataset.json')
    with ZipFile(index['archive']) as archive:
        payload = archive.read(WORKBOOK)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != index['audit']['workbook_sha256']:
        raise ValueError('Nutrition workbook changed.')
    rows = [{'row': n, 'category': cls.strip(), 'specimen': name.strip(), 'volume_ml': float(v), 'energy_kcal': float(e)}
            for n, cls, name, v, e in read_workbook(payload)]
    class_lookup = {row['category']: row for row in rows}
    different = sum((r['volume_ml'], r['energy_kcal']) != (class_lookup[r['category']]['volume_ml'], class_lookup[r['category']]['energy_kcal'])
                    for r in rows)
    source = next(r for r in rows if r['category'] == 'Yeast_bread' and r['specimen'] == 'yeast_bread_6')
    max_log = np.log1p(np.array([[r['volume_ml'], r['energy_kcal']] for r in rows]).max(0))
    paper_mape_as_fraction = [.1743, .1536]
    return {'workbook_sha256': digest, 'rows': len(rows), 'keys_with_object_name_only': len(class_lookup),
            'keys_with_category_and_specimen': len({(r['category'], r['specimen']) for r in rows}),
            'rows_with_at_least_one_label_changed_by_last_class_value': different,
            'bread_6_workbook_values': source, 'bread_values_with_class_only_lookup': class_lookup['Yeast_bread'],
            'max_log1p_label_ml_kcal': max_log.tolist(),
            'log_mae_upper_bound_at_paper_mape': (max_log * paper_mape_as_fraction).tolist()}


def run():
    data = Development.load(PREPARED)
    visual, _, digest = common.rgb_inputs(data)
    forecast = open_ledger(source.PARENT, data)
    truth = data.targets[data.val].astype(np.float64)[:, None]
    counts = controls(data, visual)
    comparison = same_predictions(forecast, truth)
    audit = workbook_key_audit(data)
    result = {'dataset': data.fingerprint, 'code_sha256': sha256(__file__), 'image_features_sha256': digest,
              'phase6_ledger_sha256': sha256(source.PARENT), 'test_evaluations': 0,
              'same_fixed_development_predictions': comparison, 'split_control_training_pool_only': counts,
              'reference_workbook_join': audit,
              'control_grouped_folds': 5, 'query_views_per_object': len(HELD_SLOTS),
              'split_control': 'Positive control deliberately adds other views of the inspected object from the original training pool only. '
                               'Held images, descriptor model, nearest-neighbor algorithm and number of fit images remain matched.'}
    atomic_json(OUTPUT / 'results.json', result)
    print(comparison, counts, audit, flush=True)


if __name__ == '__main__':
    run()
