"""Fit an object-disjoint DINOv2 ensemble and calibrate it using only training predictions."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .dinov2_rgb import META_NAME, MODEL_DIR, load_encoder
from .metafood3d_v2_break25 import GATE, OUTPUT as CACHED, PROFILES, SingleViewRegressor
from .metafood3d_v2_break25 import model_inputs, priors_from_train, training_batches, view_ids
from .metafood3d_v2_break25_dino_tune import GeometryDino, evaluate, geometry, objective
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rgb import ASSETS


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-crossfit-v1')
MOGE = Path('research/portionnet/metafood3d-v2-moge-v1/moge-features.npy')


def arrays(data, device):
    dino_path = CACHED / 'dinov2-features.npz'
    dino_metadata = read_json(dino_path.with_suffix('.json'))
    moge_metadata = read_json(MOGE.with_name('feature-summary.json'))
    mosha = sha256(MOGE)
    if (dino_metadata['inputs']['dataset'] != data.fingerprint or dino_metadata['sha256'] != sha256(dino_path)
            or moge_metadata['dataset'] != data.fingerprint or moge_metadata['features_sha256'] != mosha):
        raise ValueError('The frozen one-image feature caches changed.')
    with np.load(dino_path, allow_pickle=False) as store:
        full = torch.as_tensor(store['full'], device=device)
    texture = torch.as_tensor(np.load(ASSETS / 'spatial-texture.npy', allow_pickle=False), device=device).flatten(0, 1)
    images = torch.as_tensor(np.load(ASSETS / 'native-crops.npy', mmap_mode='c', allow_pickle=False), device=device)
    shape = np.concatenate((foreground_cache(data, OLD), np.load(PROFILES, allow_pickle=False),
                            np.load(MOGE, allow_pickle=False).reshape(len(data.objects), VIEWS, -1)), -1)
    return images, full, texture, torch.as_tensor(shape, device=device).flatten(0, 1), {
        'dino_sha256': dino_metadata['sha256'], 'moge_sha256': mosha, 'profiles_sha256': sha256(PROFILES)}


def train_fold(data, args, device, fold, train, held, dev, inputs, truth, labels, placement, provenance):
    seed_everything(7)
    folder = args.output / f'fold-{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    train, held = (torch.as_tensor(x, device=device) for x in (train, held))
    crops, full, texture, shape = inputs
    fitted_frames = view_ids(train)
    vision = model_inputs({'full': full, 'texture': texture}, fitted_frames)
    info = {'fold': fold, 'source_sha256': sha256(Path(__file__)), 'dataset': data.fingerprint, 'epochs': args.epochs,
            'training_ids': train.cpu().tolist(), 'held_training_ids': held.cpu().tolist(), 'inputs': provenance,
            'inference_images': 1, 'test_evaluations': 0}
    complete = folder / 'complete.json'
    predictions = folder / 'predictions.npz'
    weights = folder / 'last.pt'
    if complete.exists():
        record = read_json(complete)
        if record['configuration'] != info or record['predictions_sha256'] != sha256(predictions):
            raise ValueError('Completed fold does not match this run.')
        with np.load(predictions, allow_pickle=False) as values:
            return values['fold'], values['development']
    head = SingleViewRegressor({'crop': 768, 'parts': 768, 'full': 768, 'texture': texture.shape[1]},
                               shape[fitted_frames].mean(0), shape[fitted_frames].std(0).clamp_min(.003),
                               priors_from_train(train, labels, truth, shape, len(data.labels)))
    encoder, _ = load_encoder(args.weights, 7)
    model = GeometryDino(encoder, head, crops, vision['full'], vision['texture'], shape, 4, placement[train].mean(0)).to(device)
    params = [{'params': [p for n, p in model.named_parameters() if not n.startswith('network.') and p.requires_grad], 'lr': .0008},
              {'params': [p for p in model.network.parameters() if p.requires_grad], 'lr': .000022}]
    optimizer = torch.optim.AdamW(params, weight_decay=.04)
    means = truth[train].mean(0)
    history = []
    start = 1
    if weights.exists():
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        if checkpoint['configuration'] != info:
            raise ValueError('Fold configuration changed. Use a new output directory.')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        history = checkpoint['history']
        start = len(history) + 1
        del checkpoint
    for epoch in range(start, args.epochs + 1):
        torch.manual_seed(7 * 100_003 + epoch)
        model.train()
        start_time = time.perf_counter()
        count, total = 0, 0.
        for ix in training_batches(train, 3, 16):
            obj = ix // VIEWS
            loss = objective(*model(ix), truth[obj], labels[obj], placement[obj], means, .35, 3)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 3., error_if_nonfinite=True)
            optimizer.step()
            count += len(ix)
            total += loss.item() * len(ix)
        piece = {'epoch': epoch, 'loss': total / count, 'seconds': time.perf_counter() - start_time}
        history.append(piece)
        atomic_checkpoint(weights, {'configuration': info, 'history': history,
                                    'optimizer': optimizer.state_dict(), 'model': model.state_dict()})
        atomic_json(folder / 'training-history.json', history)
        print(f'Fold {fold}/5 epoch {epoch}/{args.epochs}, train loss {piece["loss"]:.5f}, {piece["seconds"]:.1f}s', flush=True)
    check = evaluate(model, view_ids(held), len(held))
    candidate = evaluate(model, view_ids(dev), len(dev))
    a = np.stack(list(check.values()), 2)
    b = np.stack(list(candidate.values()), 2)
    np.savez(predictions, fold=a, development=b)
    atomic_json(complete, {'configuration': info, 'weights_sha256': sha256(weights),
                          'predictions_sha256': sha256(predictions), 'candidate_axes': list(check)})
    return a, b


def calibrate(oof, actual, development):
    choices = {}
    estimates = []
    for quantity in range(2):
        # Choose the head and a restrained global scaling strictly on the held training objects.
        prediction = oof[..., quantity]
        truth = actual[:, None, quantity]
        possibilities = []
        for mixture in (*np.eye(oof.shape[2]), np.full(oof.shape[2], 1 / oof.shape[2])):
            value = prediction @ mixture
            for scale in (.85, .925, 1., 1.075, 1.15):
                score = np.abs(value * scale - truth).mean()
                possibilities.append((score, tuple(mixture), scale))
        score, vector, scale = min(possibilities)
        estimates.append((development[..., quantity] @ np.asarray(vector)) * scale)
        choices[('volume', 'energy')[quantity]] = {'head_weights': vector, 'scale': scale, 'train_oof_mae': score}
    return np.stack(estimates, -1), choices


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    if not torch.cuda.is_available():
        raise RuntimeError('DINOv2 fold training requires CUDA.')
    device = torch.device('cuda')
    args.output.mkdir(parents=True, exist_ok=True)
    data = Development.load(PREPARED)
    truth = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    placement, geometry_hash = geometry(data, device)
    *inputs, provenance = arrays(data, device)
    provenance.update({'teacher_point_cloud_sha256': geometry_hash, 'encoder_weights_sha256': sha256(args.weights)})
    dev = torch.as_tensor(data.val, device=device)
    oof = np.full((len(data.objects), VIEWS, 4, 2), np.nan, dtype=np.float32)
    predictions = []
    for i, (fit, held) in enumerate(data.folds(7), 1):
        if set(fit) & set(held) or set(held) & set(data.val) or np.isfinite(oof[held]).any():
            raise ValueError('Leaked or repeated object in fold assignment.')
        a, b = train_fold(data, args, device, i, fit, held, dev, inputs, truth, labels, placement, provenance)
        oof[held] = a
        predictions.append(b)
    if not np.isfinite(oof[data.train]).all() or np.isfinite(oof[data.val]).any():
        raise ValueError('OOF archive does not cover exactly the original training objects.')
    mean = np.mean(predictions, 0)
    trained, choices = calibrate(oof[data.train], data.targets[data.train], mean)
    reference = reference_predictions(data, 'previous_plus_mesh_delta')
    strongest_path = Path('research/portionnet/metafood3d-v2-break25-dino-tune-v1/geometry-moge-seed7/best-predictions.csv')
    from .metafood3d_v2_break25_review import open_ledger, paired

    strongest = open_ledger(strongest_path, data)
    alternatives = {'fold_ensemble': trained, 'historical_equal': (trained + reference) * .5,
                    'current_equal': (trained + strongest) * .5}
    results = {}
    for key, candidate in alternatives.items():
        dest = args.output / f'{key}.csv'
        save_predictions(dest, data, candidate, data.val)
        results[key] = {'metrics': metrics(data, candidate, data.val), 'ledger_sha256': sha256(dest),
                        'paired_vs_current': paired(data, strongest, candidate)}
    best = min(results, key=lambda k: results[k]['metrics']['selection_score'])
    np.savez(args.output / 'training-oof.npz', ids=data.train, predicted=oof[data.train])
    atomic_json(args.output / 'results.json', {'source_sha256': sha256(Path(__file__)), 'dataset': data.fingerprint,
                'inputs': provenance, 'seed': 7, 'folds': 5, 'epochs': args.epochs, 'train_only_calibration': choices,
                'calibration_heads': ['direct', 'factor', 'size_fusion', 'mean'], 'test_evaluations': 0,
                'best': best, 'gate': GATE, 'passed': results[best]['metrics']['selection_score'] <= GATE,
                'current_ledger_sha256': sha256(strongest_path), 'results': results})
    for name, item in results.items():
        print(name, item['metrics'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=MODEL_DIR / META_NAME)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=12)
    run(parser.parse_args())
