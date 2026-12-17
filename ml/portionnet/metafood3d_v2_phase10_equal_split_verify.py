"""Replay equal-volume splitting scores and measure same-direction component errors."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import metafood3d_v2_phase10_equal_split as split
from .common import atomic_json, read_json, sha256


DATASET = Path('data/prepared/metafood3d-v2-reproduction-v1/dataset.json')


def component_diagnostics(panel, labels, mask, scores):
    start = 0
    output = {}
    first_area = mask[:, :, 0].sum((2, 3))
    for count in split.COUNTS:
        stop = start + count
        total = panel[:, :, start:stop].sum(2)
        ratio = mask[:, :, start:stop].sum((2, 3, 4)) / first_area
        delta = panel[:, :, start:stop] - labels[:, None, None] / count
        total_error = np.abs(total - labels[:, None])
        np.testing.assert_allclose(total_error.mean((0, 1)), scores[str(count)]['sum-parts']['mae_ml_kcal'], atol=1.e-12, rtol=0.)
        same_sign = (delta >= 0.).all(2) | (delta <= 0.).all(2)
        measures = {'all_parts_error_same_sign_pct_ml_kcal': (same_sign.mean((0, 1)) * 100.).tolist(),
                    'absolute_error_remaining_after_aggregation_pct_ml_kcal': (total_error.sum((0, 1))
                                                                               / np.abs(delta).sum((0, 1, 2)) * 100.).tolist(),
                    'median_foreground_area_ratio_vs_whole': float(np.median(ratio))}
        output[str(count)] = measures
        start = stop
    return output


def contact_sheet(rows, samples, output):
    box = 144
    canvas = Image.new('RGB', (box * len(split.COUNTS), (box + 20) * len(samples) + 28), '#f5f5f4')
    draw = ImageDraw.Draw(canvas)
    for col, count in enumerate(split.COUNTS):
        draw.text((col * box + 12, 8), f'{count} part' if count == 1 else f'{count} parts', fill='#101010')
    union = split.grouped_images(rows)
    for y, (index, name) in enumerate(samples):
        for x, variant in enumerate((0, 15, 16, 17)):
            image = Image.fromarray(union[index, 0, variant]).resize((box, box), Image.Resampling.LANCZOS)
            canvas.paste(image, (x * box, y * (box + 20) + 28))
        draw.text((12, y * (box + 20) + box + 30), name, fill='#101010')
    canvas.save(output)


def run():
    out = split.OUTPUT
    meta = read_json(out / 'render-manifest.json')
    source = read_json(DATASET)
    result = read_json(out / 'results.json')
    feature = read_json(out / 'features.json')
    render_file = out / 'physical-renders.npz'
    predictions_file = out / 'held-predictions.npz'
    if (sha256(render_file) != meta['render_sha256'] or sha256(predictions_file) != result['prediction_sha256']
            or sha256(out / 'render-features.npz') != feature['feature_sha256']
            or feature['render_sha256'] != meta['render_sha256'] or result['features_sha256'] != feature['feature_sha256']
            or result['render_spec_sha256'] != sha256(out / 'render-manifest.json')
            or sha256(split.__file__) != result['source_sha256']):
        raise ValueError('Found altered render images, features, or predictions.')
    objects = [row for row in source['objects'] if row['split'] in ('train', 'val')]
    for fold in result['fitting_folds']:
        if set(fold['fit_ids']) & set(fold['held_render_ids']):
            raise ValueError('A rendered owner appears in its own fit group.')
        if any(objects[i]['split'] != 'train' for i in fold['fit_ids'] + fold['held_render_ids']):
            raise ValueError('Both the refit and this simulation must use the original training pool only.')
    with np.load(render_file, allow_pickle=False) as bank:
        raw = bank['rgb']
        ids = bank['ids']
    np.testing.assert_array_equal(ids, [x['id'] for x in meta['accepted']])
    np.testing.assert_array_equal(np.sort(ids), sorted(fact for fold in result['fitting_folds'] for fact in fold['held_render_ids']))
    mask = raw.max(-1) > 2
    cursor = 0
    for count in split.COUNTS:
        group = mask[:, :, cursor:cursor + count]
        assert not (group.sum(2) > 1).any()
        assert (group.sum((3, 4)) >= split.MIN_AREA).all()
        assert not any(side.any() for side in (group[:, :, :, :2], group[:, :, :, -2:], group[:, :, :, :, :2], group[:, :, :, :, -2:]))
        cursor += count
    with np.load(predictions_file, allow_pickle=False) as archive:
        np.testing.assert_array_equal(ids, archive['ids'])
        target = np.asarray([objects[i]['targets'] for i in ids], dtype=np.float32).astype(float)
        np.testing.assert_array_equal(archive['target'], target)
        diagnostics = {name: component_diagnostics(archive[name], target, mask, values) for name, values in result['models'].items()}
    contact_sheet(raw, [(3, meta['accepted'][3]['class']), (9, meta['accepted'][9]['class'])], out / 'equal-split-contact-sheet.png')
    atomic_json(out / 'verification.json', {'prediction_sha256': result['prediction_sha256'], 'render_sha256': meta['render_sha256'],
                 'analysis_sha256': sha256(__file__), 'component_error_diagnostics': diagnostics,
                 'objects': len(ids), 'viewpoints_per_object': raw.shape[1], 'all_masks_disjoint': True,
                 'historical_test_evaluations': 0})
    print(diagnostics, flush=True)


if __name__ == '__main__':
    run()
