"""Check whether amount-conditioned shrinkage preserves the large-portion branch."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_validation import read_amounts
from .metafood3d_v2_focused_cafsd import ARMS, OUTPUT
from .metafood3d_v2_focused_cafsd_nutrition import GEOMETRY_STRENGTHS, subgroup_info
from .metafood3d_v2_under25 import PREPARED, SCREEN_SEED, Study
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_validation import bootstrap


def run(args):
    study = Study.load(args.prepared, args.output)
    data = study.data
    joint = read_json(args.output / 'results.json')
    small, large = joint['mass_cutoffs_g']
    density_cutoff = joint['kcal_per_gram_train_q75']
    middle = float(np.median(study.labels_g[data.train]))
    actual = study.labels_g.copy()
    actual[data.val] = training_mass(replace(data, train=data.val))[data.val]
    plans, control_errors, windows = {}, {}, {}
    for branch in GEOMETRY_STRENGTHS:
        directory = args.output / 'evaluation' / branch
        key = f'{branch}/previous_cafsd'
        base, weight, error = read_amounts(directory / 'previous_cafsd', data, actual, joint['validation'][key])
        # Scale apparent grams using two quantiles of the original fitting specimens.
        blend = ((np.log(middle) - np.log(weight)) / (np.log(middle) - np.log(small))).clip(0., 1.)
        windows[branch] = {'mean_strength': float(blend.mean()), 'zero_strength_fraction': float((blend == 0).mean()),
                           'full_strength_fraction': float((blend == 1).mean())}
        control_errors[key] = error
        for name in ARMS:
            arm = f'{name}_selected_prior'
            result, replay_weight, _ = read_amounts(directory / arm, data, actual, joint['validation'][f'{branch}/{arm}'])
            if not np.array_equal(weight, replay_weight) or not np.array_equal(base[..., 0], result[..., 0]):
                raise ValueError(f'{branch} confounds volume or mass when combining kcal predictions.')
            cond = base[..., 1] + blend * (result[..., 1] - base[..., 1])
            plans[f'{branch}/{name}_conditional'] = base[..., 0], cond, weight
            # The same paired outputs under a single global coefficient.
            fixed = base[..., 1] + .35 * (result[..., 1] - base[..., 1])
            plans[f'{branch}/{name}_fixed'] = base[..., 0], fixed, weight
    output = args.output / 'quantity-gated'
    output.mkdir(parents=True, exist_ok=True)
    # Only the prediction and metrics path is reused. This analysis has no new classifier calls.
    scoped = argparse.Namespace(output=output)
    record, errors, _ = subgroup_info(study, scoped, plans, {}, None, small, large, density_cutoff)
    comparisons = {}
    for branch in GEOMETRY_STRENGTHS:
        for name in ARMS:
            arm = f'{branch}/{name}_conditional'
            previous = f'{branch}/previous_cafsd'
            fixed = f'{branch}/{name}_fixed'
            comparisons[f'{arm} vs {previous}'] = bootstrap(data, control_errors[previous], errors[arm])
            comparisons[f'{arm} vs {fixed}'] = bootstrap(data, errors[fixed], errors[arm])
    atomic_json(output / 'results.json',
                {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'source_sha256': sha256(Path(__file__)),
                 'previous_evaluation_sha256': sha256(args.output / 'results.json'), 'large_cutoff_g': large,
                 'strength_knots_predicted_grams': [small, middle], 'fixed_comparison': .35,
                 'food_amount_windows': windows, 'actual_development_weights_used_for_strength': False,
                 'historical_test_inference_runs': 0, 'selection_status': 'Post-hoc same-split diagnostic',
                 'validation': record, 'matched_comparisons': comparisons})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
