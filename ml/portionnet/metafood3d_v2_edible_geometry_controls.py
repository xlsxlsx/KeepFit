"""Hold the footprint fixed while changing the region used for depth."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_direct_geometry import context
from .metafood3d_v2_edible_geometry import BLEND, EPOCHS, MASKS, PREVIOUS, anchor, evaluate, fit_head
from .metafood3d_v2_edible_geometry import fold_probe, load_inputs
from .metafood3d_v2_edible_geometry_inputs import OUTPUT
from .metafood3d_v2_under25 import ASSETS, PREPARED, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_validation import bootstrap


REGIONS = ('foreground_depth', 'food_depth', 'area_matched_depth')
MODES = ('absolute_depth', 'surface_relief')
OUTPUT_POLICIES = {'blended': (BLEND, BLEND), 'volume_only': (BLEND, 0.), 'weight_only': (0., BLEND)}


def uniform_footprint(inputs, remove_absolute_depth):
    new = inputs.copy()
    for key in ('rgb', 'teacher'):
        items = inputs[key].copy()
        items[..., :6] = items[..., :1, :6]
        items[..., 11] = items[..., 0] + items[..., 10]
        if remove_absolute_depth:
            items[..., 6:9] = 0
        new[key] = items
    return new


def run(args):
    study = Study.load(args.prepared, args.output)
    data = study.data
    full, stamp = load_inputs(study, args.output)
    reference, baseline = anchor(study, args.preceding)
    main = read_json(args.output / 'protocol.json')
    rng = np.random.default_rng(SCREEN_SEED)
    plan = [rng.permutation(len(data.train) * VIEWS) for _ in range(args.epochs)]
    plan_stamp = hashlib.sha256(np.stack(plan).tobytes()).hexdigest()
    if plan_stamp != main['data_order_sha256'] or args.epochs != main['epochs']:
        raise ValueError('Fixed-footprint controls must match the first experiment’s training schedule.')
    root = args.output / 'fixed-footprint'
    root.mkdir(parents=True, exist_ok=True)
    config = {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'epochs': args.epochs,
              'input_sha256': stamp['descriptor_sha256'], 'sources_sha256': sha256(Path(__file__)),
              'predecessor_results_sha256': sha256(args.output / 'results.json'), 'baseline': baseline,
              'data_order_sha256': plan_stamp, 'regions': list(REGIONS), 'relative_geometry': list(MODES),
              'develop_geometry_input_count': 0, 'historical_test_inference_runs': 0, 'blend_policies': OUTPUT_POLICIES}
    atomic_json(root / 'protocol.json', config)
    visual, base, _ = context(study)
    output, training = {}, {}
    for kind in MODES:
        scoped = argparse.Namespace(output=root / kind, assets=args.assets)
        scoped.output.mkdir(parents=True, exist_ok=True)
        inputs = uniform_footprint(full, kind == 'surface_relief')
        if kind == 'surface_relief':
            fold_probe(study, scoped, inputs)
        for arm in REGIONS:
            values = fit_head(study, scoped, arm, visual, base, inputs, plan, {**config, 'mode': kind})
            key = f'{kind}/{arm}'
            output[key], training[key] = values[:3], {'checkpoint_sha256': values[3], 'history': values[4]}
    actual = study.labels_g.copy()
    actual[data.val] = training_mass(replace(data, train=data.val))[data.val]
    area_footprint = [v[2] for v in output.values()]
    if any(not np.array_equal(footprint, area_footprint[0]) for footprint in area_footprint[1:]):
        raise ValueError('A fixed footprint was changed by the mask.')
    volume_base, weight_base = np.moveaxis(base[data.val].cpu().numpy().astype(np.float64), -1, 0)
    records, errors = {}, {}
    for key, (quantities, _, _) in output.items():
        for policy, (scale_v, scale_w) in OUTPUT_POLICIES.items():
            volume = volume_base * (quantities[..., 0] / volume_base) ** scale_v
            kcal_weight = (quantities[..., 1] / weight_base) ** scale_w
            kcal = reference[..., 1] * kcal_weight
            grains = weight_base * (quantities[..., 1] / weight_base) ** BLEND
            variant = f'{key}/{policy}'
            records[variant], errors[variant] = evaluate(study, root / 'evaluation' / variant, variant,
                np.stack((volume, kcal), -1), grains, actual, reference, full['registration'][data.val])
    delta = {f'{mode}/food_depth/{policy} vs {mode}/{arm}/{policy}': bootstrap(
                 data, errors[f'{mode}/{arm}/{policy}'], errors[f'{mode}/food_depth/{policy}'])
             for mode in MODES for policy in OUTPUT_POLICIES for arm in ('foreground_depth', 'area_matched_depth')}
    path = root / 'quantities.npz'
    np.savez_compressed(path, development_objects=data.val, shared_projected_area=area_footprint[0],
                        **{key.replace('/', '_'): v[0] for key, v in output.items()})
    atomic_json(root / 'results.json',
                {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'stress_test': 'Fixed full-image footprint and extent',
                 'validation': records, 'paired_comparisons': delta, 'training': training,
                 'prediction_quantities_sha256': sha256(path), 'development_geometry_input_count': 0,
                 'historical_test_inference_runs': 0, 'other_seeds_started': []})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--preceding', type=Path, default=PREVIOUS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    run(parser.parse_args())
