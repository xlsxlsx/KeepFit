"""Test independent measured AAU fruit-volume population moments in a single-image posterior."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from . import metafood3d_v2_phase5_unidepth_reference as current
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase5-aau-volume-v1'
PAPER = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10073754/'
LANDING = 'https://www.aau.at/en/smart-systems-technologies/control-of-networked-systems/datasets/volumeestimation/'
ARCHIVE = 'https://cns-data.aau.at/smartsens/VolumeEstimationDataset.tar'
# Primary study Table 2, converted from dm³ to mL. Use only compatible single items.
PUBLISHED = {'Apple': (143., 324., 187., 77.), 'Avocado': (210., 243., 222., 13.),
             'Banana': (185., 240., 210., 27.), 'Carrot': (29., 82., 49., 20.),
             'Cucumber': (260., 543., 391., 131.), 'Peach': (117., 131., 124., 6.)}
ARMS = ('original', 'raw-moments', 'centered-moments', 'support-moments')
STRENGTHS = (0., .0625, .125, .25, .50, .75, 1.)
GRID = np.linspace(np.log(2.), np.log(5000.), 257)


def density(mean, width):
    shape = np.exp(-.5 * np.square((GRID - mean) / width))
    return shape / shape.sum()


def population(values, published):
    known = np.log(values.astype(np.float64))
    center = np.median(known)
    spread = (np.sqrt((np.square(known - center).sum() + .26 ** 2) / (len(known) + 1))).clip(.12, .78)
    baseline = density(center, spread)
    results = {k: baseline for k in ARMS}
    if published is None:
        return results
    low, upper, mean, std = published
    variance = np.log1p((std / mean) ** 2)
    log_center = np.log(mean) - .5 * variance
    log_scale = max(.095, np.sqrt(variance))
    # Rounded survey moments have limited resolution and only five samples per class. Avoid hard truncation.
    raw = density(log_center, log_scale)
    centered = density(center, log_scale)
    widened = density(center, max(spread, log_scale, (np.log(upper) - np.log(low)) / 3.29))
    for name, prior in zip(ARMS[1:], (raw, centered, widened), strict=True):
        results[name] = .70 * baseline + .30 * prior
    return results


def forecast(data, bank, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Population priors may learn only from original fitting specimens.')
    features, outline, geometry = bank
    visual_a, visual_b = common.visual_kernel(features, fit, held)
    classes = np.unique(data.classes[fit])
    groups = data.classes[fit, None] == classes
    predicted = common.readout(visual_a, visual_b, groups.astype(np.float64))[0]
    category_probability = softmax(12. * predicted, axis=1)
    k, q = visual_a, visual_b
    for measured, fraction in ((outline, .4), (geometry, .3)):
        a, b = common.physical_kernel(measured, fit, held)
        k, q = k + fraction * a, q + fraction * b
    labels = data.targets[fit, 0]
    center = common.readout(k, q, np.log(labels.astype(np.float64)))[0]
    likelihood = np.exp(-.5 * np.square((GRID[None, :] - center[:, None]) / .45))
    class_banks = [population(labels[match], PUBLISHED.get(data.labels[c]))
                   for c, match in zip(classes, groups.T, strict=True)]
    result = {}
    for arm in ARMS:
        priors = np.stack([pr[arm] for pr in class_banks])
        weighted = (category_probability @ priors) * likelihood
        cdf = np.cumsum(weighted, axis=1)
        threshold = cdf[:, -1:] / 2.
        upper = (cdf < threshold).sum(axis=1).clip(1, len(GRID) - 1)
        row = np.arange(len(upper))
        fraction = ((threshold[:, 0] - cdf[row, upper - 1]) / weighted[row, upper].clip(1.e-200)).clip(0., 1.)
        quantile = GRID[upper - 1] + fraction * (GRID[upper] - GRID[upper - 1])
        result[arm] = np.exp(quantile).reshape(len(held), VIEWS)
    return result


def select(data, oof, strong, exact_slots):
    y = data.targets[data.train, 0, None]
    parts = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    exact = np.arange(len(y))[:, None], exact_slots
    rows = []
    for arm in ARMS[1:]:
        control, outcome = oof['original'], oof[arm]
        for s in STRENGTHS:
            references = {'matched': control, 'all_views_proxy': strong,
                          'exact_unidepth_views': strong[exact]}
            statistics = {}
            for name, origin in references.items():
                a, b = (control[exact], outcome[exact]) if name == 'exact_unidepth_views' else (control, outcome)
                moved = common.transfer(origin, a, b, s) if s else origin
                change = (np.abs(moved - y) - np.abs(origin - y)).mean(1)
                folds = [float(change[p].mean()) for p in parts]
                statistics[name] = {'mean_mae_change_ml': float(change.mean()), 'fold_changes_ml': folds,
                                    'fold_wins': sum(f < 0 for f in folds)}
            eligible = not s or all(v['fold_wins'] >= 4 and v['mean_mae_change_ml'] < 0 for v in statistics.values())
            rows.append({'arm': arm, 'strength': s, 'eligible': eligible, 'references': statistics,
                         'worst': max(x['mean_mae_change_ml'] for x in statistics.values())})
    return min((r for r in rows if r['eligible']), key=lambda r: r['worst']), rows


def run(args):
    data = Development.load(common.PREPARED)
    rgb, outline, visual_digest = common.rgb_inputs(data)
    geo, geo_doc = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = rgb, outline, geo
    strong, exact_slots, _ = current.updated_reference(data)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if not set(PUBLISHED) <= set(data.labels):
        raise ValueError('The registered singleton-food mappings must be present in the original data.')
    source = {'doi': '10.1016/j.heliyon.2023.e14722', 'paper': PAPER, 'dataset_page': LANDING, 'bulk_tar': ARCHIVE,
              'tar_size_bytes': 29019873280, 'tar_etag': '6c1b82000-5e216f6539a4f', 'reference': 'Table 2',
              'measurement': '3D scanner or water displacement', 'specimens_per_class': 5, 'specimen_rows_used': 0,
              'values_min_max_mean_sd_ml': {cls: list(row) for cls, row in PUBLISHED.items()}}
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(__file__), 'visual_sha256': visual_digest, 'geometry_sha256': geo_doc['features_sha256'],
            'anchor_sha256': sha256(current.ANCHOR), 'prior_source': source, 'transfer_strengths': list(STRENGTHS)}
    p, o, l = [output / name for name in ('plan.json', 'training-oof.npz', 'training-lock.json')]
    if args.stage == 'train':
        if l.exists():
            raise FileExistsError(l)
        atomic_json(p, plan)
        oof = {arm: np.full((len(data.train), VIEWS), np.nan) for arm in ARMS}
        folds = []
        for fit, held in data.folds(common.SEED):
            forecasts = forecast(data, bank, fit, held)
            j = np.searchsorted(data.train, held)
            for name, values in forecasts.items():
                oof[name][j] = values
            folds.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'AAU external volume fold {len(folds)}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in oof.values()):
            raise ValueError('AAU posterior did not cover each held training RGB.')
        chosen, candidates = select(data, oof, strong[..., 0], exact_slots)
        np.savez_compressed(o, ids=data.train, frames=data.view_indices[data.train], **oof)
        true = data.targets[data.train, 0, None]
        whole = {arm: float(np.abs(values - true).mean()) for arm, values in oof.items()}
        active = np.array([data.labels[i] in PUBLISHED for i in data.classes[data.train]])
        subset = {arm: float(np.abs(values[active] - true[active]).mean()) for arm, values in oof.items()}
        result = {'plan_sha256': sha256(p), 'oof_sha256': sha256(o), 'selected': chosen, 'candidates': candidates,
                  'volume_oof_ml': whole, 'volume_oof_ml_on_covered_classes': subset,
                  'covered_training_specimens': int(active.sum()), 'folds': folds, 'development_evaluations': 0, 'test_evaluations': 0}
        atomic_json(l, result)
        print(whole, subset, chosen, flush=True)
        return
    lock = read_json(l)
    if read_json(p) != plan or lock['plan_sha256'] != sha256(p) or lock['oof_sha256'] != sha256(o):
        raise ValueError('AAU volume study changed after training lock.')
    choice = lock['selected']
    if not choice['strength']:
        print('No independent population prior passed the locked training gate. Development skipped.', flush=True)
        return
    if (output / 'results.json').exists():
        raise FileExistsError('Development candidate already evaluated.')
    values = forecast(data, bank, data.train, data.val)
    base = open_ledger(current.ANCHOR, data)
    shifted = base.copy()
    shifted[..., 0] = common.transfer(base[..., 0], values['original'], values[choice['arm']], choice['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, shifted, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), shifted)
    doc = {'candidate': metrics(data, shifted, data.val), 'baseline': metrics(data, base, data.val),
           'paired': paired(data, base, shifted), 'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(l),
           'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(output / 'results.json', doc)
    print(f"Locked AAU volume composite {doc['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train', 'evaluate'))
    cli.add_argument('--output', type=Path, default=OUTPUT)
    run(cli.parse_args())
