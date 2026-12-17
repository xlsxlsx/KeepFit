"""Independently replay the controlled 40-scene partition comparison."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256


ROOT = Path('research/portionnet')
SOURCE = ROOT / 'metafood3d-v2-phase10-measured-groups-v1'
OUTPUT = ROOT / 'metafood3d-v2-phase10-groups-verification-v1'
CALIBRATION = ROOT / 'metafood3d-v2-phase10-group-calibration-v1'
MANIFEST = Path('data/prepared/metafood3d-v2-reproduction-v1/dataset.json')


def verify(plot):
    data, signed = read_json(MANIFEST), read_json(SOURCE / 'results.json')
    target = np.array([row['targets'] for row in data['objects'] if row['split'] in ('train', 'val')], dtype=np.float32).astype(float)
    split = [row['split'] for row in data['objects'] if row['split'] in ('train', 'val')]
    train = set(np.flatnonzero(np.array(split) == 'train'))
    owners = np.array(signed['owners'])
    participants = owners.ravel()
    if (signed['dataset'] != data['fingerprint'] or signed['test_evaluations'] != 0
            or len(participants) != len(np.unique(participants)) or not set(participants) <= train
            or signed['features_sha256'] != sha256(SOURCE / 'features.npz')):
        raise ValueError('The preselected disjoint measured scene bank changed.')
    held = []
    for fold in signed['folds']:
        if set(fold['fit_objects']) & set(owners[fold['held_scenes']].ravel()):
            raise ValueError('A tested measured object was fitted in its scene fold.')
        held.extend(fold['held_scenes'])
    np.testing.assert_array_equal(np.sort(held), np.arange(len(owners)))
    groups = signed['groups']
    labels = {(s, c, g): target[p[g * (len(p) // c):(g + 1) * (len(p) // c)]].sum(0)
              for s, p in enumerate(owners) for c in groups for g in range(c)}
    views = signed['views']
    row_ids = {(model, scene, view, count, group) for model in signed['results'] for scene, count, group in labels for view in views}
    ledger = SOURCE / 'held-scenes.csv'
    if sha256(ledger) != signed['ledger_sha256']:
        raise ValueError('The measured scene ledger changed.')
    totals = {model: {c: np.zeros((len(owners), len(views), 2)) for c in groups} for model in signed['results']}
    with ledger.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            name = row['model']
            s, v, c, g = [int(row[x]) for x in ('scene', 'view', 'groups', 'group')]
            row_ids.remove((name, s, v, c, g))
            np.testing.assert_array_equal([float(row[x]) for x in ('true_ml', 'true_kcal')], labels[s, c, g])
            x = np.array([float(row[x]) for x in ('pred_ml', 'pred_kcal')])
            if not np.isfinite(x).all() or (x < 0).any():
                raise ValueError('A tested model gave a nonphysical estimate.')
            totals[name][c][s, views.index(v)] += x
    if row_ids:
        raise ValueError('Missing matched group view.')
    truth = np.stack([labels[s, 1, 0] for s in range(len(owners))])[:, None]
    denominator = truth.mean((0, 1))
    folds = [np.asarray(x['held_scenes']) for x in signed['folds']]
    rng = np.random.default_rng(7)
    draws = rng.integers(len(owners), size=(10000, len(owners)))
    scores = {}
    for name, panel in totals.items():
        base = np.abs(panel[1] - truth)
        scores[name] = {}
        for count, p in panel.items():
            err = np.abs(p - truth)
            stats = signed['results'][name][str(count)]
            np.testing.assert_allclose(err.mean((0, 1)), stats['mae_ml_kcal'], rtol=0., atol=1.e-11)
            np.testing.assert_allclose(100. * (err / truth).mean((0, 1)), stats['mape_pct'], rtol=0., atol=1.e-11)
            delta = (err - base).mean(1)
            interval = np.quantile(delta[draws].mean(1), (.025, .975), axis=0).T
            scores[name][count] = {**stats, 'delta_ml_kcal': delta.mean(0).tolist(), 'paired_ci95_ml_kcal': interval.tolist(),
                                   'fold_deltas_ml_kcal': [delta[held].mean(0).tolist() for held in folds],
                                   'whole_scene_relative_mae_pct': float(np.mean(err.mean((0, 1)) / denominator) * 100.)}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    calibrated_rows = calibration_scores(data['fingerprint'], signed['features_sha256'], truth, views, totals['all-group-sizes-trained'])
    result = {'dataset': data['fingerprint'], 'scenes': len(owners), 'unique_measured_objects': len(participants),
              'view_combinations_per_scene': len(views), 'source_max_scene_ml_kcal': truth.max((0, 1)).tolist(),
              'source_mean_scene_ml_kcal': denominator.tolist(), 'verified_rows': len(labels) * len(views) * len(scores),
              'calibration_rows': calibrated_rows, 'test_evaluations': 0, 'scores': scores}
    atomic_json(OUTPUT / 'verification.json', result)
    if plot:
        draw(scores, groups)
    print(f"Verified {result['verified_rows']} rows, targets for every group, and all held-source identities.")


def calibration_scores(dataset, feature_hash, truth, views, baseline):
    record = read_json(CALIBRATION / 'results.json')
    ledger = CALIBRATION / 'held-totals.csv'
    if (record['test_evaluations'] != 0 or record['ledger_sha256'] != sha256(ledger)
            or record['dataset'] != dataset or record['scene_features_sha256'] != feature_hash):
        raise ValueError('The nested calibration inputs or score changed.')
    values = {(method, count): np.full((len(truth), len(views), 2), np.nan)
              for method, panel in record['statistics'].items() for count in panel}
    with ledger.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            name = row['model']
            count = '0' if name == 'whole-split-blend' and row['group_count'] == 'blend' else row['group_count']
            s, v = int(row['scene']), views.index(int(row['view']))
            out = values[name, count]
            np.testing.assert_array_equal([float(row['true_ml']), float(row['true_kcal'])], truth[s, 0])
            if np.isfinite(out[s, v]).any():
                raise ValueError('The same scene and view was duplicated.')
            out[s, v] = [float(row['pred_ml']), float(row['pred_kcal'])]
    for (name, count), out in values.items():
        if not np.isfinite(out).all() or (out < 0.).any():
            raise ValueError('An invalid calibrated total was found.')
        if name == 'uncalibrated':
            np.testing.assert_allclose(out, baseline[int(count)], rtol=0., atol=1.e-10)
        stats = record['statistics'][name][count]
        error = np.abs(out - truth)
        np.testing.assert_allclose(error.mean((0, 1)), stats['mae_ml_kcal'], rtol=0., atol=1.e-10)
        np.testing.assert_allclose(100. * (error / truth).mean((0, 1)), stats['mape_pct'], rtol=0., atol=1.e-10)
    return len(values) * len(truth) * len(views)


def draw(scores, groups):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties

    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    models = {'single-food-trained': ('只用单食物图训练', '#a45144'), 'whole-scene-trained': ('加入整图组合训练', '#4e6483'),
              'all-group-sizes-trained': ('同时训练所有分组大小', '#167f72')}
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 3.6), layout='constrained')
    for idx, (ax, title) in enumerate(zip(axes, ('体积平均相对误差', '热量平均相对误差'), strict=True)):
        for name, (label, color) in models.items():
            ax.plot(range(len(groups)), [scores[name][count]['mape_pct'][idx] for count in groups], label=label,
                    color=color, linewidth=2., marker='o')
        ax.set_xticks(range(len(groups)), labels=[str(x) for x in groups])
        ax.set_xlabel('分组数', fontproperties=font)
        ax.set_ylabel('相对误差（%）', fontproperties=font)
        ax.set_title(title, fontproperties=font, loc='left')
        ax.grid(axis='y', alpha=.17)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(prop=font, frameon=False, fontsize=9)
    fig.savefig(OUTPUT / 'group-errors.png', dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plot', action='store_true')
    verify(p.parse_args().plot)
