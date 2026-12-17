"""Compare two existing single-RGB forecasts on the same frame at comparable box coverage."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import ecustfd_controlled_occlusion as oc
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


ROOT = Path('research/portionnet')
BLIND = ROOT / 'ecustfd-blind-card-placement-v1'
TARGET = ROOT / 'ecustfd-adjacent-rescue-v1'
OUT = ROOT / 'ecustfd-matched-card-coverage-v1'
ORDER = ['left', 'right', 'center', 'upper-left']


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def build_pairs():
    target_scores = read_json(TARGET / 'results.json')
    blind_scores = read_json(BLIND / 'results.json')
    assert blind_scores['frozen_rescue'] == target_scores['lock'] == sha256(TARGET / 'training-lock.json')
    assert blind_scores['ledger'] == sha256(BLIND / 'predictions.csv')
    assert blind_scores['render_lock'] == sha256(BLIND / 'render-lock.json')
    render = read_json(BLIND / 'render-lock.json')
    assert render['procedure'] == sha256(BLIND / 'placement-rule.json')
    rectangles = {(r['photo'], r['condition']): r['rect'] for r in render['rows']}
    blind = read_rows(BLIND / 'predictions.csv')
    targeted = {}
    for phase, info in target_scores['phases'].items():
        path = TARGET / (phase + '-predictions.csv')
        assert info['ledger'] == sha256(path)
        for r in read_rows(path):
            if r['condition'] in ('original', 'food40'):
                targeted[r['photo'], r['condition']] = dict(r, phase=phase)
    assert len(targeted) == 216 and len(blind) == 540
    first_placements = {r['photo']: r for r in read_json(oc.OUTPUT / 'intervention.json')['photo_plan']
                        if r['condition'] == 'food40'}
    release = oc.crop.source.release
    _, files, commit = oc.crop.source.dataset.package()
    box_geometry = {}
    for photo, condition in targeted:
        if condition != 'food40':
            continue
        w, h, objects = release.boxes(files['Annotations/' + Path(photo).stem + '.xml'])
        foods = sorted((o for o in objects if o['name'] not in release.COINS),
                       key=lambda o: oc.rect_area(o['bbox_xyxy']))
        assert len(foods) == 2
        small, large = [o['bbox_xyxy'] for o in foods]
        coins = [o['bbox_xyxy'] for o in objects if o['name'] in release.COINS]
        rect, _, _ = oc.place(small, [large, *coins], (h, w), .4)
        if photo in first_placements:
            assert rect == first_placements[photo]['rect'] and small == first_placements[photo]['target_box']
        box_geometry[photo] = small, large, coins, rect
    results = []
    for b in blind:
        name, condition = b['photo'], b['condition']
        if condition == 'original':
            t = targeted[name, 'original']
            assert Counter(t['baseline'].split('|')) == Counter(b['baseline'].split('|'))
            np.testing.assert_allclose(float(t['rescued_ml']), float(b['rescued_ml']), atol=.1, rtol=0)
            continue
        t = targeted[name, 'food40']
        assert t['id'] == b['id'] and t['phase'] == b['cohort']
        np.testing.assert_array_equal([float(t['actual_ml']), float(t['actual_g'])],
                                      [float(b['actual_ml']), float(b['actual_g'])])
        small, large, coins, target_rect = box_geometry[name]
        rect = rectangles[name, condition]
        def overlaps(card):
            return [oc.overlap(card, food) / oc.rect_area(food) for food in (small, large)]
        fc, tc = overlaps(rect), overlaps(target_rect)
        np.testing.assert_allclose([max(fc), min(fc)], [float(b['max_cover']), float(b['min_cover'])])
        assert .39 < tc[0] < .41
        row = {'id': t['id'], 'photo': name, 'view': b['view'], 'phase': b['cohort'], 'condition': condition,
               'small_box_fixed': fc[0], 'large_box_fixed': fc[1],
               'small_box_targeted': tc[0], 'large_box_targeted': tc[1],
               'fixed_hits_coin': any(oc.overlap(rect, c) > 0 for c in coins),
               'targeted_hits_coin': any(oc.overlap(target_rect, c) > 0 for c in coins),
               'coin_annotated': bool(coins), 'names_consistent': b['xml_names_match'] == 'True',
               'actual_ml': float(b['actual_ml']), 'actual_g': float(b['actual_g'])}
        for label, prediction in [('fixed', b), ('targeted', t)]:
            for method in ('baseline', 'rescued'):
                for unit in ('ml', 'g'):
                    row[f'{label}_{method}_{unit}'] = float(prediction[f'{method}_{unit}'])
                row[f'{label}_{method}_count'] = len(prediction[method].split('|'))
                row[f'{label}_{method}_correct_names'] = Counter(prediction[method].split('|')) == Counter(prediction['expected'].split('|'))
        results.append(row)
    return results, commit


def match(rows, tolerance, subgroup):
    candidates = defaultdict(list)
    for r in rows:
        small, large = r['small_box_fixed'], r['large_box_fixed']
        cover = max(small, large)
        if abs(cover - .4) > tolerance + 1e-9:
            continue
        same_only = small > 0 and large == 0 and r['large_box_targeted'] == 0
        no_coin = r['coin_annotated'] and not (r['fixed_hits_coin'] or r['targeted_hits_coin'])
        if subgroup == 'small_only' and not same_only:
            continue
        if subgroup == 'small_only_clear_coin' and not (same_only and no_coin):
            continue
        if subgroup == 'large_only' and not (large > 0 and small == 0):
            continue
        if subgroup == 'both' and not (large > 0 and small > 0):
            continue
        candidates[r['photo']].append((abs(cover - r['small_box_targeted']), ORDER.index(r['condition']), r))
    return [min(choices, key=lambda c:c[:2])[2] for _, choices in sorted(candidates.items())]


def summarize(pairs):
    if not pairs:
        return {'photos': 0, 'dishes': 0}
    ids = np.array([r['id'] for r in pairs])
    unique = sorted(set(ids))
    y = np.array([[r['actual_ml'], r['actual_g']] for r in pairs])
    stats = {'photos': len(pairs), 'dishes': len(unique), 'view': dict(Counter(r['view'] for r in pairs)),
             'box_fixed': dict(Counter('both' if min(r['small_box_fixed'], r['large_box_fixed']) > 0 else
                                       ('small' if r['small_box_fixed'] else 'large') for r in pairs)),
             'dishes_by_photo_count': dict(Counter(ids.tolist())),
             'covered_target_vs_fixed_mean': [np.mean([r['small_box_targeted'] for r in pairs]),
                                               np.mean([max(r['small_box_fixed'], r['large_box_fixed']) for r in pairs])]}
    by_dish = {}
    for kind in ('targeted', 'fixed'):
        for method in ('baseline', 'rescued'):
            k = f'{kind}_{method}'
            pred = np.array([[r[k + '_ml'], r[k + '_g']] for r in pairs])
            ape = abs(pred - y) / y * 100
            by_dish[k] = np.stack([ape[ids == i].mean(0) for i in unique])
            stats[k] = {'dish_mape_ml_g': by_dish[k].mean(0).tolist(),
                        'correct_count': sum(r[k + '_count'] == 2 for r in pairs),
                        'correct_names': sum(r[k + '_correct_names'] for r in pairs)}
    delta = by_dish['fixed_rescued'] - by_dish['targeted_rescued']
    stats['fixed_minus_targeted_ml_g_pp'] = delta.mean(0).tolist()
    rng = np.random.default_rng(51241)
    pick = rng.integers(len(unique), size=(30000, len(unique)))
    stats['paired_dish_ci95_ml_g'] = np.quantile(delta[pick].mean(1), [.025,.975], axis=0).T.tolist()
    return stats


def run():
    full, commit = build_pairs()
    OUT.mkdir(parents=True, exist_ok=True)
    save_csv(OUT / 'candidate-pairs.csv', full)
    output, selected = {}, []
    for name, tolerance in [('35_45', .05), ('30_50', .10)]:
        for kind in ('all', 'small_only', 'small_only_clear_coin', 'large_only', 'both'):
            pairs = match(full, tolerance, kind)
            key = name + '_' + kind
            selected.extend({'group': key, 'photo': r['photo'], 'condition': r['condition']} for r in pairs)
            output[key] = summarize(pairs)
    save_csv(OUT / 'selected-pairs.csv', selected)
    atomic_json(OUT / 'results.json', {'source_commit': commit, 'method': sha256(__file__),
                                       'target_ledgers': read_json(TARGET / 'results.json')['phases']['first']['ledger'],
                                       'repeat_target_ledger': sha256(TARGET / 'repeat-predictions.csv'),
                                       'fixed_ledger': sha256(BLIND / 'predictions.csv'),
                                       'groups': output})
    for key, s in output.items():
        print(key, s['photos'], s['dishes'], *(round(s[k]['dish_mape_ml_g'][0],2) for k in
            ['targeted_baseline','targeted_rescued','fixed_baseline','fixed_rescued'] if k in s), s.get('paired_dish_ci95_ml_g', [[]])[0])


if __name__ == '__main__':
    run()
