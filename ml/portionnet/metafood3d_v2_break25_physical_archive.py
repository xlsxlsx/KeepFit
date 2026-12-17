"""Export RGB-derived mass and class signals from verified specimen-disjoint folds."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, seed_everything, sha256
from .dinov2_rgb import load_encoder
from .metafood3d_v2_break25 import SingleViewRegressor, model_inputs, priors_from_train, view_ids
from .metafood3d_v2_break25_dense import FullFrameDepthModel
from .metafood3d_v2_break25_full_crossfit import OUTPUT as FOLD_OUTPUT, SEED, prepare
from .metafood3d_v2_break25_seeds import WEIGHTS
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-physical-archive-v1')


@torch.inference_mode()
def predict(model, indices, device):
    frames = view_ids(torch.as_tensor(indices, device=device))
    result = [model(batch)[:2] for batch in frames.split(64)]
    return tuple(torch.cat(parts).float().cpu().numpy().reshape(len(indices), VIEWS, -1) for parts in zip(*result, strict=True))


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(SEED)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    main = read_json(args.folds / 'results.json')
    original_archive = args.folds / 'paired-predictions.npz'
    if (main['protocol']['seed'] != SEED or main['protocol']['dataset'] != data.fingerprint
            or main['archive_sha256'] != sha256(original_archive) or main['protocol']['test_evaluations'] != 0):
        raise ValueError('The original matched validation archive changed.')
    with np.load(original_archive, allow_pickle=False) as f:
        full_v_e = f['oof']
        dev_v_e = f['development_by_fold']
        if not np.array_equal(f['train_ids'], data.train) or not np.array_equal(f['dev_ids'], data.val):
            raise ValueError('Full-frame RGB identities changed.')
    images, context, _, hashes = prepare(data, device)
    shape, features = context
    truth = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    if hashes != main['protocol']['input_sha256']:
        raise ValueError('The runtime does not match the original checkpoint inputs.')
    logs = np.full((len(data.train), VIEWS, len(data.labels)), np.nan, np.float32)
    amounts = np.full((len(data.train), VIEWS, 5), np.nan, np.float32)
    dev_logs, dev_amounts, certificates = [], [], []
    maximum_drift = 0.
    for fold, (fit, held) in enumerate(data.folds(SEED), 1):
        directory = args.folds / f'fold-{fold}'
        record = read_json(directory / 'complete.json')
        protocol = record['protocol']
        path = directory / 'fold.pt'
        if (protocol != {**main['protocol'], 'fit_training_objects': fit.tolist(), 'held_training_objects': held.tolist()}
                or record['checkpoint_sha256'] != sha256(path)):
            raise ValueError(f'Full-frame fold {fold} provenance mismatch.')
        saved = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
        if saved['protocol'] != protocol:
            raise ValueError(f'Checkpoint provenance mismatch for fold {fold}.')
        state = saved['model']
        fit_objects = torch.as_tensor(fit, device=device)
        normalization_rows = view_ids(fit_objects)
        visual = model_inputs(features, normalization_rows)
        dims = {'full': 768, 'surface': 768, 'crop': 768, 'texture': visual['texture'].shape[1]}
        head = SingleViewRegressor(dims, shape[normalization_rows].mean(0), shape[normalization_rows].std(0).clamp_min(.003),
                                   priors_from_train(fit_objects, labels, truth, shape, len(data.labels)))
        encoder, _ = load_encoder(WEIGHTS, SEED)
        model = FullFrameDepthModel(encoder, head, images, visual['crop'], visual['texture'], shape, 4).to(device).eval()
        model.load_state_dict(state)
        rows = np.searchsorted(data.train, held)
        logs[rows], amounts[rows] = predict(model, held, device)
        l, q = predict(model, data.val, device)
        dev_logs.append(l)
        dev_amounts.append(q)
        expected = ((amounts[rows], full_v_e[rows]), (q, dev_v_e[fold - 1]))
        for values, reference in expected:
            raw = torch.as_tensor(values).exp().numpy()
            direct = raw[..., :2]
            factor = raw[..., (0, 4)]
            replay = np.stack((direct, factor, .5 * (direct + factor)), axis=2)
            if not np.allclose(replay, reference, rtol=1.e-6, atol=.002):
                raise ValueError(f'Fold {fold} replay drift: {np.abs(replay - reference).max((0, 1)).tolist()}, '
                                 f'first replay {replay[0, 0].tolist()}, original {reference[0, 0].tolist()}.')
            maximum_drift = max(maximum_drift, float(np.abs(replay - reference).max()))
        certificates.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist(), 'checkpoint_sha256': record['checkpoint_sha256']})
        print(f'Exported measured-independent RGB mass and category outputs from fold {fold}.', flush=True)
        del model, saved, state, encoder
    if not all(np.isfinite(values).all() for values in (logs, amounts, dev_logs, dev_amounts)):
        raise ValueError('Missing or nonfinite RGB physical output rows.')
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / 'physical.npz'
    stage = archive.with_suffix('.tmp.npz')
    np.savez(stage, train_ids=data.train, dev_ids=data.val, train_class_logits=logs, train_log_amount=amounts,
             dev_class_logits_by_fold=dev_logs, dev_log_amount_by_fold=dev_amounts)
    stage.replace(archive)
    atomic_json(args.output / 'manifest.json', {'dataset': data.fingerprint, 'seed': SEED, 'sha256': sha256(archive),
                'source_sha256': sha256(Path(__file__)), 'fold_archive_sha256': main['archive_sha256'], 'folds': certificates,
                'images_per_prediction': 1, 'test_evaluations': 0, 'max_replay_drift': maximum_drift,
                'log_amount_columns': ['mL', 'direct_kcal', 'grams', 'kcal_per_gram', 'mass_times_kcal_per_gram']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', type=Path, default=FOLD_OUTPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
