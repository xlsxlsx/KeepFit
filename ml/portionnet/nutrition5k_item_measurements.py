"""Check item measurements against the raw Nutrition5k weights."""
import math
from datetime import datetime, timezone

from .common import sha256
from .nutrition5k_item_weight import CLASSES
from .nutrition5k_unchanged_pairs import RAW, source_snapshots, timestamp

TOLERANCE_G = 1e-4


def verify_measurements(rows):
    ids = {row[f'{side}_dish_id'] for row in rows for side in ('before', 'after')}
    train = set((RAW / 'depth_train_ids.txt').read_text().split())
    excluded = set().union(*(set((RAW / name).read_text().split())
                             for name in ('depth_test_ids.txt', 'rgb_test_ids.txt')))
    assert ids <= train and not ids & excluded
    _, scale_rows = source_snapshots(ids)
    for row in rows:
        before, after = row['before_dish_id'], row['after_dish_id']
        assert timestamp(before) < timestamp(after)
        dates = {datetime.fromtimestamp(timestamp(dish), timezone.utc).date().isoformat() for dish in (before, after)}
        assert dates == {row['date_group']}
        before_total, before_ingredients = scale_rows[before]
        after_total, after_ingredients = scale_rows[after]
        if row['delta_g'] == 0:
            ids_for_class = {f'ingr_{i:010d}' for i in next(ids for key, _, ids in CLASSES if key == row['class_key'])}
            raw_ids = set(row.get('item_ids', ids_for_class & before_ingredients.keys()))
            assert raw_ids and raw_ids == ids_for_class & before_ingredients.keys()
            assert raw_ids == ids_for_class & after_ingredients.keys()
            assert all(before_ingredients[key] == after_ingredients[key] for key in raw_ids)
            mass = float(sum(before_ingredients[key][1] for key in raw_ids))
            assert math.isclose(mass, row['before_weight_g'], abs_tol=TOLERANCE_G)
            assert math.isclose(mass, row['after_weight_g'], abs_tol=TOLERANCE_G)
            continue
        ingredient = row['target_ingredient_id']
        assert before_ingredients.keys() == after_ingredients.keys()
        name1, mass1 = before_ingredients[ingredient]
        name2, mass2 = after_ingredients[ingredient]
        assert name1 == name2 == row['target_ingredient_name']
        assert math.isclose(float(mass1), row['before_weight_g'], abs_tol=TOLERANCE_G)
        assert math.isclose(float(mass2), row['after_weight_g'], abs_tol=TOLERANCE_G)
        assert mass2 > mass1 > 0
        assert math.isclose(float(mass2 - mass1), row['delta_g'], abs_tol=TOLERANCE_G)
        assert abs(float((after_total - before_total) - (mass2 - mass1))) <= .010001
        assert all(abs(float(after_ingredients[key][1] - value[1])) <= .010001
                   for key, value in before_ingredients.items() if key != ingredient)
        for side in ('before', 'after'):
            rgb = row.get(f'{side}_rgb_path')
            digest = row.get(f'{side}_rgb_sha256')
            if rgb or digest:
                assert rgb and digest and sha256(rgb) == digest
    return {'unique_source_dishes': len(ids), 'n_pairs_checked_against_raw_weights': len(rows),
            'all_in_official_depth_train': True, 'official_test_evaluations': 0}
