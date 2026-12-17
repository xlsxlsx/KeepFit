"""Test how sharing category bounds changes coverage on fixed estimates."""

from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_phase6_audit import ANCHOR, VERIFICATION, summarize
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/metafood3d-v2-phase6-range-audit-v1/results.json')
GROUPS = {
    'bowl': ('Almond(bowl)', 'Blueberry(bowl)', 'Corn(bowl)'),
    'bread': ('Bagel', 'Biscuits', 'Croissant', 'Quickbread', 'Yeast_bread'),
    'griddled': ('Pancake', 'Waffle', 'French_toast'),
    'pastry': ('Brownies', 'Cake', 'Cinnamon_Roll', 'Cookies', 'Doughnut', 'Muffin', 'Pie'),
    'chicken_parts': ('Chicken_Nugget', 'Chicken_breast', 'Chicken_tender', 'Chicken_thighs', 'Chicken_wings'),
    'crucifer': ('Broccoli', 'Cabbage', 'Cauliflower'),
    'fruit': ('Apple', 'Avocado', 'Banana', 'Kiwi', 'Mango', 'Papaya', 'Peach', 'Pineapple'),
    'sandwich': ('Burger', 'Corn dog', 'Frankfurter_Sandwich', 'Peanut butter and jelly sandwiches', 'Sandwich'),
    'wrapped': ('Burrito', 'Quesadilla', 'Taco'),
    'meat': ('Meatloaf', 'Pork_Chop', 'Pork_Rib', 'Steak', 'Stew_Beef'),
    'rice': ('Rice', 'Fried_rice'),
    'potato': ('Baked_Potato', 'French_Fry', 'Hashbrown', 'Mashed_Potato', 'Sweet Potato'),
    'beans': ('Beans', 'Edamame', 'Green_Bean', 'Green_beans'),
    'dairy': ('Cottage cheese', 'Ice_cream', 'Pudding', 'Yogurt'),
}


def bounds(banks):
    return np.array([[bank.min(0), bank.max(0)] for bank in banks])


def covered(limits, target):
    return (target >= limits[:, 0]) & (target <= limits[:, 1])


def run():
    data = Development.load(PREPARED)
    source = read_json(VERIFICATION)
    digest = sha256(ANCHOR)
    if source['dataset'] != data.fingerprint or source['scores']['phase5-unidepth']['sha256'] != digest:
        raise ValueError('Expected the verified Phase 5 reference ledger.')

    train = data.targets[data.train].astype(np.float64)
    dev = data.targets[data.val].astype(np.float64)
    classes = [row['class_name'] for row in data.objects]
    train_classes = np.array(classes)[data.train]
    dev_classes = np.array(classes)[data.val]
    group_labels = {name: group for group, names in GROUPS.items() for name in names}
    sizes = {name: int((train_classes == name).sum()) for name in np.unique(train_classes)}
    related = [GROUPS[group_labels[name]] if name in group_labels else (name,) for name in dev_classes]
    if set(dev_classes).difference(sizes) or set(group_labels).difference(sizes):
        raise ValueError('A class has no original training objects.')

    base_bounds = bounds(train[train_classes == name] for name in dev_classes)
    group_bounds = bounds(train[np.isin(train_classes, names)] for names in related)
    global_bounds = bounds(train for _ in dev_classes)
    base = covered(base_bounds, dev)
    family = covered(group_bounds, dev)
    overall = covered(global_bounds, dev)
    scale = train.mean(0)
    error = open_ledger(ANCHOR, data) - dev[:, None]
    scenarios = {'same_class': base, 'group_volume': np.column_stack((family[:, 0], base[:, 1])),
                 'group_both': family, 'all_classes': overall}
    result = {'dataset': data.fingerprint, 'anchor_sha256': digest, 'same_predictions_for_all_scenarios': True,
              'development_objects': len(data.val), 'training_objects': len(data.train),
              'training_classes': len(sizes), 'median_training_objects_per_class': float(np.median(list(sizes.values()))),
              'classes_with_at_most_four_training_objects': sum(n <= 4 for n in sizes.values()),
              'illustrative_groups': GROUPS, 'test_evaluations': 0, 'scenarios': {}}
    for name, limit in scenarios.items():
        good = limit.all(1)
        added = good & ~base.all(1)
        object_ids = [data.objects[i]['object_id'] for i in data.val[added]]
        result['scenarios'][name] = {'in_range': summarize(good, error, scale),
                                     'out_of_range': summarize(~good, error, scale),
                                     'newly_in_range': summarize(added, error, scale),
                                     'newly_in_range_ids': object_ids,
                                     'inside_by_endpoint_ml_kcal': limit.sum(0).tolist()}

    result['example_objects'] = [{'id': data.objects[i]['object_id'], 'true_ml_kcal': dev[k].tolist(),
                                  'class_bounds': base_bounds[k].tolist(), 'group_bounds': group_bounds[k].tolist(),
                                  'error_pct': float((np.abs(error[k]) / scale).mean() * 100)}
                                 for k, i in enumerate(data.val) if classes[i] in ('Pancake', 'Yeast_bread', 'Almond(bowl)')]
    atomic_json(OUTPUT, result)
    print([(name, v['in_range']['objects'], v['in_range']['composite_pct']) for name, v in result['scenarios'].items()])


if __name__ == '__main__':
    run()
