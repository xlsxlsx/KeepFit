"""Replay the measured-pair, fixed-camera, and original development Phase 8 ledgers."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_phase3_verify import replay


ROOT = Path('research/portionnet')
BASE = ROOT / 'metafood3d-v2-phase8-additivity-v1'
GATE = ROOT / 'metafood3d-v2-phase8-component-gate-v1'
RATIO = ROOT / 'metafood3d-v2-phase8-portion-ratio-v1'
RENDERS = ROOT / 'metafood3d-v2-seed7-additive-mesh-v1'
CONTROL = ROOT / 'metafood3d-v2-phase8-real-scale-control-v1'
OUTPUT = ROOT / 'metafood3d-v2-phase8-verification-v1'
MANIFEST = Path('data/prepared/metafood3d-v2-reproduction-v1/dataset.json')
STATES = ('first-alone', 'second-alone', 'two-together')


def pair_ledger(path, identities, targets, digest):
    if sha256(path) != digest:
        raise ValueError(f'Unexpected measured-pair ledger at {path}.')
    points = np.full((len(identities), 3, 4, 2), np.nan)
    key_to_position = {key: i for i, key in enumerate(identities)}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            i = key_to_position[row['first'], row['second']]
            j = STATES.index(row['state'])
            k = int(row['view'])
            reference = [float(row['true_volume_ml']), float(row['true_energy_kcal'])]
            np.testing.assert_array_equal(reference, targets[i, j])
            if np.isfinite(points[i, j, k]).any():
                raise ValueError('A matched camera prediction was duplicated.')
            points[i, j, k] = float(row['volume_ml']), float(row['energy_kcal'])
    if not np.isfinite(points).all() or (points < 0).any():
        raise ValueError('Expected finite and nonnegative predictions for every matched RGB.')
    return points


def examine_ratios(points, outcomes, draws, baseline):
    predicted = points[:, :2] / points[:, 2:3].clip(.01)
    actual = outcomes[:, :2, None] / outcomes[:, 2:3, None]
    ratio_err = np.abs(predicted - actual).mean((1, 2)) * 100.
    delta = ratio_err - baseline
    return ratio_err, {'portion_ratio_mae_pp': ratio_err.mean(0).tolist(),
                       'change_vs_original_fit_pp': delta.mean(0).tolist(),
                       'paired_ci95_pp': np.quantile(delta[draws].mean(1), (.025, .975), axis=0).T.tolist()}


def verify(plot):
    manifest = read_json(MANIFEST)
    objects = [x for x in manifest['objects'] if x['split'] in ('train', 'val')]
    train = np.array([i for i, x in enumerate(objects) if x['split'] == 'train'])
    val = [x for x in objects if x['split'] == 'val']
    values = np.asarray([x['targets'] for x in objects], dtype=np.float32).astype(np.float64)
    scale = values[train].mean(0)
    expected = {(row['object_id'], view): np.asarray(row['targets'], dtype=np.float32).astype(np.float64)
                for row in val for view in row['views']}
    readout = read_json(BASE / 'training-lock.json')
    owners = np.asarray(readout['pairs'])
    if (manifest['fingerprint'] != readout['dataset'] or (len(train), len(val), len(expected)) != (456, 51, 1020)
            or not np.isin(owners, train).all() or len(np.unique(owners)) != owners.size):
        raise ValueError('Original object identities for the measured pairs changed.')
    held = []
    for fold in readout['folds']:
        fit, query = fold['fit_ids'], fold['held_ids']
        a, b = fold['fit_pairs'], fold['held_pairs']
        if (np.intersect1d(fit, query).size or not np.array_equal(np.sort(np.r_[fit, query]), train)
                or not np.isin(owners[a], fit).all() or not np.isin(owners[b], query).all()):
            raise ValueError('Fit and held original objects must be disjoint.')
        held.extend(b)
    np.testing.assert_array_equal(np.sort(held), np.arange(len(owners)))
    identities = [tuple(objects[i]['object_id'] for i in pair) for pair in owners]
    individual = values[owners]
    targets = np.concatenate((individual, individual.sum(1, keepdims=True)), axis=1)
    paths = {arm: (BASE / f'held-pairs-{arm}.csv', digest) for arm, digest in readout['ledger_sha256'].items()}
    gate = read_json(GATE / 'training-lock.json')
    paths['component-gap-gate'] = GATE / 'held-pairs-gated.csv', gate['held_pairs_sha256']
    draws = np.random.default_rng(7).integers(len(owners), size=(10000, len(owners)))
    panel = {name: pair_ledger(path, identities, targets, digest) for name, (path, digest) in paths.items()}
    original, _ = examine_ratios(panel['original-only'], targets, draws, 0.)
    scores = {name: examine_ratios(points, targets, draws, original)[1] for name, points in panel.items()}
    for key, score in scores.items():
        expected_pair = (readout['pair_scores'][key] if key in readout['pair_scores'] else gate['held_pair_scores'])
        np.testing.assert_allclose(score['portion_ratio_mae_pp'], expected_pair['fraction_mae_pp'], atol=1.e-10, rtol=0.)
    real = read_json(BASE / 'results.json')
    gated = read_json(GATE / 'results.json')
    development = {name: replay(BASE / f'development-{name}.csv', expected, scale) for name in real['development']}
    development['component-gap-gate'] = replay(GATE / 'gated-development.csv', expected, scale)
    for name, old in real['development'].items():
        if old['ledger_sha256'] != development[name]['sha256']:
            raise ValueError(f'Unsigned original comparison at {name}.')
        np.testing.assert_allclose(development[name]['normalized_mae'], old['metrics']['selection_score'], rtol=0., atol=1.e-12)
    np.testing.assert_allclose(development['component-gap-gate']['normalized_mae'], gated['candidate']['selection_score'], rtol=0., atol=1.e-12)
    if gated['ledger_sha256'] != development['component-gap-gate']['sha256']:
        raise ValueError('The gated ledger differs from its digest.')

    ratio, physical = read_json(RATIO / 'results.json'), read_json(CONTROL / 'results.json')
    if ratio['ledger_sha256'] != sha256(RATIO / 'ratios.csv') or physical['prediction_sha256'] != sha256(CONTROL / 'held-scale-predictions.npz'):
        raise ValueError('A fixed-camera experiment changed.')
    internal = {'dataset': manifest['fingerprint'], 'pair_rows_per_ledger': len(owners) * 3 * 4,
                'paired_ratio_scores': scores, 'cats_fold_pairs': [len(x['held_pairs']) for x in readout['folds']],
                'original_development_scores': development, 'test_evaluations': 0}
    if plot:
        illustration(targets)
    atomic_json(OUTPUT / 'verification.json', internal)
    print(f'Replayed {len(panel)} matched-pair ledgers and {len(development)} 1,020-photo development ledgers.')


def illustration(targets):
    from PIL import Image
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties

    archive = RENDERS / 'paired-renders.npz'
    if read_json(RENDERS / 'render-manifest.json')['sha256'] != sha256(archive):
        raise ValueError('The illustration must use the verified original renders.')
    fractions = targets[:, 0, 0] / targets[:, 2, 0]
    i = int(np.argmin(np.abs(fractions - .5)))
    with np.load(archive, allow_pickle=False) as rgb:
        first, second, together = rgb['rgb'][i, :, 0]
    original = Image.fromarray(first)
    padded = Image.new('RGB', original.size)
    small = original.resize((179, 179), Image.Resampling.BICUBIC)
    padded.paste(small, (22, 22))
    reduced = original.resize((112, 112), Image.Resampling.BICUBIC).resize(original.size, Image.Resampling.BICUBIC)
    y = targets[i]
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    chinese = font_path.exists()
    font = FontProperties(fname=str(font_path)) if chinese else FontProperties()
    notes = (('同一份原图', '同一份缩到 0.8 倍', '同一份降清晰度', '两份都在', '只剩第一份', '只剩第二份')
             if chinese else ('Same portion', 'Zoom out to 0.8x', 'Reduce resolution', 'Two portions', 'First portion only', 'Second portion only'))
    fig, axes = plt.subplots(2, 3, figsize=(8.1, 5.8), layout='constrained')
    for ax, picture, note, (volume, kcal) in zip(axes.flat, (first, padded, reduced, together, first, second), notes,
                                               (y[0], y[0], y[0], y[2], y[0], y[1]), strict=True):
        ax.imshow(picture)
        ax.set_title(f'{note}\n{volume:.1f} mL / {kcal:.1f} kcal', fontproperties=font, fontsize=11)
        ax.set_axis_off()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / 'paired-portion-controls.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot', action='store_true')
    verify(parser.parse_args().plot)
