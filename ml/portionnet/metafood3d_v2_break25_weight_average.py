"""Compare fixed parameter averages with output averages for seed-7 full-image models."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25 import view_ids
from .metafood3d_v2_break25_dense import OUTPUT as DENSE, evaluate
from .metafood3d_v2_break25_depth_readout import INCUMBENT, candidates
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_ordinal import OUTPUT as ORDINAL
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_break25_seeds import original_protocol, setup_model
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-weight-average-v1')
SOURCES = {'dense': DENSE / 'dense', 'no-depth': DENSE / 'no-depth',
           'ordinal': ORDINAL / 'ordinal', 'no-ordinal': ORDINAL / 'no-ordinal'}
GROUPS = {'supervised-depth-pair': ('dense', 'no-depth'), 'ordinal-pair': ('ordinal', 'no-ordinal'),
          'four-full-frame': ('dense', 'no-depth', 'ordinal', 'no-ordinal')}


def compatible_state(name, expected):
    folder = SOURCES[name]
    checkpoint = folder / 'best.pt'
    best = read_json(folder / 'best.json')
    digest = sha256(checkpoint)
    if digest != (best.get('sha256') or best.get('checkpoint_sha256')):
        raise ValueError(f'Checkpoint checksum changed for {name}.')
    raw = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)['model']
    if name in ('ordinal', 'no-ordinal'):
        raw = {key.replace('regressor.amount.', 'regressor.', 1) if key.startswith('regressor.amount.') else key: val
               for key, val in raw.items() if not key.startswith('regressor.') or key.startswith('regressor.amount.')}
    if set(raw) != set(expected) or any(raw[key].shape != tensor.shape for key, tensor in expected.items()):
        raise ValueError(f'Unexpected trainable network structure for {name}.')
    return raw, {'checkpoint_sha256': digest, 'selected_epoch': best['epoch']}


def mean_state(states, anchor=None):
    anchor = anchor or states[0]
    output = {}
    for key, value in anchor.items():
        if not value.is_floating_point() or (anchor is not states[0] and not key.startswith('encoder.')):
            output[key] = value
        else:
            total = states[0][key].clone()
            for state in states[1:]:
                total.add_(state[key])
            output[key] = total.div_(len(states))
    return output


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(i, device=device) for i in (data.train, data.val))
    quantities = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    recipe, _ = original_protocol('dense')
    model, _, _ = setup_model(data, 'dense', 7, recipe, train, labels, quantities, device)
    model.eval()
    frames = view_ids(dev)
    historical = reference_predictions(data, 'previous_plus_mesh_delta')
    incumbent = open_ledger(INCUMBENT, data)
    requested = [*dict.fromkeys(name for group in args.groups for name in GROUPS[group])]
    states, provenance = {}, {}
    predictions = {}
    for name in requested:
        weights, provenance[name] = compatible_state(name, model.state_dict())
        states[name] = weights
        model.load_state_dict(weights)
        predictions[name] = evaluate(model, frames, len(dev))
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    scores = {}
    for group in args.groups:
        names = GROUPS[group]
        members = [states[name] for name in names]
        for mode in ('output-average', 'all-parameters', 'encoder-only'):
            if mode == 'output-average':
                estimates = {key: np.mean([predictions[name][key] for name in names], axis=0)
                             for key in predictions[names[0]]}
            else:
                averaged = mean_state(members, anchor=states[names[-1]] if mode == 'encoder-only' else None)
                model.load_state_dict(averaged)
                estimates = evaluate(model, frames, len(dev))
                del averaged
            for name, value in candidates(estimates, historical, incumbent).items():
                key = f'{group}--{mode}--{name}'
                scores[key] = {'metrics': metrics(data, value, data.val), 'mode': mode, 'members': names}
                p = folder / f'{key}.csv'
                save_predictions(p, data, value, data.val)
                scores[key]['ledger_sha256'] = sha256(p)
    best = min(scores, key=lambda key: scores[key]['metrics']['selection_score'])
    atomic_json(folder / 'results.json', {'seed': 7, 'dataset': data.fingerprint, 'test_evaluations': 0,
                'images_per_prediction': 1, 'source_sha256': sha256(Path(__file__)), 'best': best,
                'incumbent_score': metrics(data, incumbent, data.val), 'source_checkpoints': provenance, 'candidates': scores})
    for name in sorted(scores, key=lambda key: scores[key]['metrics']['selection_score'])[:9]:
        print(f'{name}: {scores[name]["metrics"]["selection_score"]:.6%}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', nargs='+', choices=tuple(GROUPS), default=list(GROUPS))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
