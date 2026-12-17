"""Check mass and density selection with genuinely held-object predictions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_calibration import OUTPUT, load_inputs, mass_candidates, density_candidates
from .metafood3d_v2_calibration_supplement import evaluate_groups, read_predictions
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import GATE, SCREEN_SEED, metrics, save_predictions
from .metafood3d_v2_under30_rgb import ASSETS


def pure_predictors(i, train, query, stage):
    generate = mass_candidates if stage == 'mass' else density_candidates
    prefix = ('rgb_scale-', 'box_supervised-') if stage == 'mass' else ('density_texture-',)
    return {name: row for name, row in generate(i, train, query).items() if name.startswith(prefix) and name.endswith('-1')}


def fit(i, stage, output):
    data = i.data
    labels = i.log_labels
    component = labels[:, 2].exp() if stage == 'mass' else (labels[:, 1] - labels[:, 2]).exp()
    denominator = labels[:, 1].exp() / component
    oof = {}
    for j, (train, held) in enumerate(data.folds(SCREEN_SEED), 1):
        for name, (value, _) in pure_predictors(i, train, held, stage).items():
            if name not in oof:
                oof[name] = torch.zeros_like(i.mass)
            oof[name][held] = value
        print(f'Independent {stage} held-object fold {j}/5.', flush=True)
    use = data.train
    tail = component[use] >= torch.quantile(component[use], .75)
    ranked = []
    for name, views in oof.items():
        component_error = (views[use] - component[use, None]).abs()
        energy_error = component_error * denominator[use, None]
        ranked.append({'recipe': name, 'component_mae': float(component_error.mean()),
                       'energy_equivalent_mae_kcal': float(energy_error.mean()),
                       'upper_quartile_energy_equivalent_mae_kcal': float(energy_error[tail].mean())})
    ranked.sort(key=lambda row: (row['energy_equivalent_mae_kcal'], row['recipe']))
    winner = ranked[0]['recipe']
    atomic_json(output / f'independent-{stage}-selection.json', {'seed': SCREEN_SEED, 'selected': winner,
                'rule': 'Select the smallest energy-equivalent MAE on training objects held out by physical object; '
                        'use their known counterpart exclusively for scoring the component.', 'training_cv': ranked})
    values, state = pure_predictors(i, data.train, data.val, stage)[winner]
    file = output / f'independent-{stage}.pt'
    atomic_checkpoint(file, {'recipe': winner, 'parameters': state, 'dataset_fingerprint': data.fingerprint,
                             'seed': SCREEN_SEED, 'train': [data.objects[k]['object_id'] for k in data.train]})
    return values.cpu().numpy(), winner, sha256(file)


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    i = load_inputs(args)
    data, output = i.data, args.output
    prior = read_json(output / 'final-gate.json')
    path = output / 'final-validation.csv'
    if prior['selected_predictions_sha256'] != sha256(path) or prior['seed'] != SCREEN_SEED:
        raise ValueError('Prior selected seed-7 ledger does not match the result.')
    selected = read_predictions(path, data)
    mass = i.mass[data.val].cpu().numpy()
    if prior['selected_recipe']['mass'] != 'incumbent':
        mass = read_predictions(output / 'mass-validation.csv', data)[..., 1] / i.density[data.val].cpu().numpy()
    density = selected[..., 1] / mass
    records = []
    for stage in ('mass', 'density'):
        value, winner, checkpoint_hash = fit(i, stage, output)
        weights = (1.0, .35)
        incumbent = mass if stage == 'mass' else density
        candidates = []
        for fraction in weights:
            adjusted = (1 - fraction) * incumbent + fraction * value
            energy = adjusted * (density if stage == 'mass' else mass)
            trial = np.stack((selected[..., 0], energy), -1)
            info = metrics(data, trial, data.val)
            ledger = output / f'independent-{stage}-{fraction:g}-validation.csv'
            save_predictions(ledger, data, trial, data.val)
            candidates.append((info['selection_score'], fraction, adjusted, trial))
            record = {'stage': stage, 'recipe': winner, 'fixed_fraction': fraction, 'validation': info,
                      'checkpoint_sha256': checkpoint_hash, 'predictions': ledger.name, 'predictions_sha256': sha256(ledger)}
            records.append(record)
            print(f'Independent {stage} blend {fraction:g}, seed-7 score {info["selection_score"]:.8f}.', flush=True)
        score, fraction, value, trial = min(candidates, key=lambda row: row[0])
        key = f'independent_{stage}'
        if score < metrics(data, selected, data.val)['selection_score'] - 1e-9:
            if stage == 'mass':
                mass = value
            else:
                density = value
            selected = trial
            prior['selected_recipe'][key] = {'recipe': winner, 'fraction': fraction}
        else:
            prior['selected_recipe'][key] = None
    atomic_json(output / 'independent-results.json', {'seed': SCREEN_SEED, 'candidates': records, 'source_sha256': sha256(Path(__file__))})
    outcome = metrics(data, selected, data.val)
    file = output / 'confirmed-validation.csv'
    save_predictions(file, data, selected, data.val)
    atomic_json(output / 'confirmed-gate.json', {**prior, 'score': outcome['selection_score'], 'validation': outcome,
                'passed': outcome['selection_score'] <= GATE, 'selected_predictions_sha256': sha256(file)})
    extras = read_json(output / 'supplemental-results.json')['records']
    atomic_json(output / 'confirmed-coverage.json', evaluate_groups(i, selected, extras))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
