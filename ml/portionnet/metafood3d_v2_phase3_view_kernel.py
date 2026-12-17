"""Compare per-view and pooled single-image readouts on grouped MetaFood3D folds."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import metafood3d_v2_seed7_depthpro_mass_energy as mass_energy
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_paired_rgb_compare as paired_rgb
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase3-view-kernel-v1'
ANCHOR = mass_energy.OUTPUT / 'positive-gate-mass-energy.csv'
ARMS = ('pooled', 'view-set', 'independent-interaction', 'aligned-interaction')
CONTRASTS = (('pooled', 'view-set'), ('independent-interaction', 'aligned-interaction'),
             ('pooled', 'aligned-interaction'))
STRENGTHS = (0., .125, .25, .50, .75, 1.)
INTERACTION_WEIGHT = .45
CHUNK = 256


def standardize(x, fit):
    low, center, high = np.quantile(x[fit].reshape(-1, x.shape[-1]), (.05, .5, .95), axis=0).astype(np.float32)
    return ((x - center) / ((high - low) / 3.2897).clip(.025)).clip(-5., 5.)


def physical_similarity(left, right):
    width = left.shape[-1]
    dot = (left @ right.T) / width
    distance = (left.square().mean(1, keepdim=True) + right.square().mean(1) - 2. * dot).clamp_min(0.)
    return .25 * dot + torch.exp(-.65 * distance)


@torch.inference_mode()
def view_kernels(rgb, outline, geometry, fit, held, device):
    """Average kernels over training views. Each held kernel row uses exactly one RGB."""
    ids = np.concatenate((fit, held))
    visual = [F.normalize(torch.as_tensor((x[ids] - x[fit].mean((0, 1))).reshape(len(ids) * VIEWS, -1),
                                          device=device), dim=1) for x in rgb]
    shape = [torch.as_tensor(standardize(x, fit)[ids].reshape(len(ids) * VIEWS, -1), device=device)
             for x in (outline, geometry)]
    n = len(fit) * VIEWS
    weights = (.5, .25, .25)
    values = {arm: [] for arm in ARMS[1:]}
    independent_factors = []
    for lo in range(0, len(ids) * VIEWS, CHUNK):
        rows = slice(lo, lo + CHUNK)
        visual_sim = 0.
        for x, weight in zip(visual, weights, strict=True):
            cosine = x[rows] @ x[:n].T
            visual_sim = visual_sim + weight * (cosine + torch.exp(3. * (cosine - 1.)))
        outline_sim, geom_sim = (physical_similarity(x[rows], x[:n]) for x in shape)

        def pool(z):
            return z.reshape(-1, len(fit), VIEWS).mean(2)

        visual_pool = pool(visual_sim)
        outline_pool, geom_pool = pool(outline_sim), pool(geom_sim)
        marginal = visual_pool + .4 * outline_pool + common.GEO_WEIGHT * geom_pool
        physical_pool = .5 * outline_pool + .5 * geom_pool
        independent = visual_pool * physical_pool
        if lo < n:
            independent_factors.append((visual_pool[:n - lo].cpu().numpy(), physical_pool[:n - lo].cpu().numpy()))
        aligned = pool(visual_sim * (.5 * outline_sim + .5 * geom_sim))
        for arm, kernel in zip(ARMS[1:], (marginal, marginal + INTERACTION_WEIGHT * independent,
                                        marginal + INTERACTION_WEIGHT * aligned), strict=True):
            values[arm].append(kernel.cpu().numpy())
    kernels = {}
    for arm, chunks in values.items():
        kernel = np.concatenate(chunks)
        gram = kernel[:n].reshape(len(fit), VIEWS, len(fit)).mean(1)
        if arm == 'independent-interaction':
            # For training, multiply the separate object-to-object similarities.
            # A test query has only one view to contribute to each factor.
            visual_gram, physical_gram = [np.concatenate(blocks).reshape(len(fit), VIEWS, len(fit)).mean(1)
                                         for blocks in zip(*independent_factors, strict=True)]
            gram = kernels['view-set'][0] + INTERACTION_WEIGHT * visual_gram * physical_gram
        if not np.allclose(gram, gram.T, rtol=1.e-4, atol=1.e-4):
            raise ValueError(f'Asymmetric specimen Gram matrix: {arm}')
        kernels[arm] = ((gram + gram.T) * .5, kernel[n:])
    return kernels


def predict(data, features, fit, held, device):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('All of an object’s views must remain together in the original training folds.')
    rgb, outline, geometry = features
    kernels = view_kernels(rgb, outline, geometry, fit, held, device)
    visual_fit, visual_held = common.visual_kernel(rgb, fit, held)
    outline_fit, outline_held = common.physical_kernel(outline, fit, held)
    geom_fit, geom_held = common.physical_kernel(geometry, fit, held)
    kernels['pooled'] = (visual_fit + .4 * outline_fit + common.GEO_WEIGHT * geom_fit,
                         visual_held + .4 * outline_held + common.GEO_WEIGHT * geom_held)
    labels = np.log1p(data.targets[fit].astype(np.float64))
    result = {}
    for name, (gram, cross) in kernels.items():
        fitted, _ = common.readout(gram, cross, labels)
        result[name] = np.expm1(fitted.clip(0., 9.3)).reshape(len(held), VIEWS, 2)
    return result


def strong_reference(data):
    path = paired_rgb.OUTPUT / 'training-oof.npz'
    recipe = read_json(paired_rgb.OUTPUT / 'results.json')
    lock_path = paired_rgb.OUTPUT / 'training-lock.json'
    if (recipe['dataset'] != data.fingerprint or recipe['training_lock_sha256'] != sha256(lock_path)
            or read_json(lock_path)['training_oof_sha256'] != sha256(path)):
        raise ValueError('The original image-keyed training OOF predictions changed.')
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], data.train)
        anchors = common.transfer(archive['strong_anchor'], archive['virtual-scale'], archive['rgb-full'],
                                  [item['strength'] for item in recipe['choices']])

    slots = mass_energy.comparison.train_view_slots(data)
    prior, provenance, _ = mass_energy.signed_reference(data, slots)
    energy_path = mass_energy.OUTPUT / 'training-oof.npz'
    last_lock = mass_energy.OUTPUT / 'positive-gate-lock.json'
    before_lock = mass_energy.OUTPUT / 'training-lock.json'
    latest = read_json(last_lock)
    if (latest['dataset'] != data.fingerprint or latest['training_lock_sha256'] != sha256(before_lock)
            or read_json(before_lock)['held_predictions_sha256'] != sha256(energy_path)):
        raise ValueError('The final three-view energy correction archive changed.')
    with np.load(energy_path, allow_pickle=False) as energy:
        np.testing.assert_array_equal(energy['ids'], data.train)
        np.testing.assert_array_equal(energy['view_slots'], slots)
        chosen = latest['chosen']
        values = common.transfer(prior, energy['energy_moge3'], energy[f"energy_{chosen['arm']}"], chosen['strength'])
    return anchors, slots, values, {'full_oof_sha256': sha256(path), 'mass_energy_oof_sha256': sha256(energy_path),
                                    'mass_energy_lock_sha256': sha256(last_lock), 'earlier_energy': provenance}


def select(data, oof, strong, slots, energy):
    y = data.targets[data.train, None, :]
    parts = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    chosen, trials = [], []
    straddled = np.arange(len(data.train))[:, None], slots
    for target in (0, 1):
        records = []
        for control, arm in CONTRASTS:
            before, after = (oof[name][..., target] for name in (control, arm))
            for weight in STRENGTHS:
                references = [(before, before, after), (strong[..., target], before, after)]
                if target == 1:
                    references.append((energy, before[straddled], after[straddled]))
                evidence = []
                for base, matched, candidate in references:
                    transferred = common.transfer(base, matched, candidate, weight) if weight else base
                    truth = y[..., target]
                    change = (np.abs(transferred - truth) - np.abs(base - truth)).mean(1)
                    folds = [float(change[part].mean()) for part in parts]
                    evidence.append({'mean_change': float(change.mean()), 'fold_changes': folds,
                                     'fold_wins': sum(value < 0. for value in folds)})
                eligible = weight == 0. or all(v['fold_wins'] >= 4 and v['mean_change'] < 0 for v in evidence)
                records.append({'control': control, 'arm': arm, 'strength': weight, 'eligible': eligible,
                                'evidence_matched_strong_extra_energy': evidence,
                                'worst_change': max(v['mean_change'] for v in evidence)})
        chosen.append(min((x for x in records if x['eligible']), key=lambda x: x['worst_change']))
        trials.append(records)
    return chosen, trials


def run(stage, output, device):
    data = Development.load(common.PREPARED)
    rgb, outline, visual_hash = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    features = rgb, outline, geometry
    anchor_result = read_json(mass_energy.OUTPUT / 'positive-gate-results.json')
    anchor_hash = sha256(ANCHOR)
    if anchor_result['prediction_ledger_sha256'] != anchor_hash or anchor_result['dataset'] != data.fingerprint:
        raise ValueError('The current development reference changed.')
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'test_evaluations': 0, 'images_per_prediction': 1,
            'device': str(device), 'rgb_sha256': visual_hash, 'outline_sha256': sha256(common.FOREGROUND),
            'moge_sha256': stamp['features_sha256'], 'source_sha256': sha256(Path(__file__)),
            'anchor_sha256': anchor_hash, 'training_views_per_object': VIEWS, 'arms': list(ARMS),
            'interaction_weight': INTERACTION_WEIGHT, 'penalty': common.PENALTY,
            'criterion': 'pooled MAE improves and at least 4/5 grouped folds improve on every matched and strong reference'}
    lock_path, archive_path = output / 'training-lock.json', output / 'training-oof.npz'
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=True)
        if lock_path.exists() or archive_path.exists():
            raise FileExistsError('The output directory already contains training results.')
        atomic_json(output / 'plan.json', plan)
        oof = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ARMS}
        partitions = []
        for fit, held in data.folds(common.SEED):
            values = predict(data, features, fit, held, device)
            rows = np.searchsorted(data.train, held)
            for name, pred in values.items():
                oof[name][rows] = pred
            partitions.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist()})
            print(f'View kernel fold {len(partitions)}/5 complete.', flush=True)
        if not all(np.isfinite(v).all() for v in oof.values()):
            raise ValueError('Incomplete original training view predictions.')
        strong, slots, energy, provenance = strong_reference(data)
        chosen, trials = select(data, oof, strong, slots, energy)
        np.savez_compressed(archive_path, ids=data.train, source_frames=data.view_indices[data.train],
                            strong=strong, energy_slots=slots, strong_energy=energy, **oof)
        lock = {'plan_sha256': sha256(output / 'plan.json'), 'held_sha256': sha256(archive_path),
                'dev_evaluations': 0, 'test_evaluations': 0, 'chosen': chosen, 'trials': trials,
                'strong_oof': provenance, 'partitions': partitions,
                'mae_ml_kcal': {k: np.abs(v - data.targets[data.train, None]).mean((0, 1)).tolist() for k, v in oof.items()}}
        atomic_json(lock_path, lock)
        print('Training-only lock:', lock['mae_ml_kcal'], [(r['arm'], r['strength']) for r in chosen], flush=True)
        return

    if read_json(output / 'plan.json') != plan:
        raise ValueError('The experiment inputs differ from the frozen plan.')
    lock = read_json(lock_path)
    if lock['plan_sha256'] != sha256(output / 'plan.json') or lock['held_sha256'] != sha256(archive_path):
        raise ValueError('Training OOF archive differs from the frozen lock.')
    if not any(r['strength'] for r in lock['chosen']):
        print('No nonzero correction passed the training gate. Development scoring skipped.', flush=True)
        return
    if (output / 'results.json').exists():
        raise FileExistsError('The locked candidate has already been evaluated.')
    predictions = predict(data, features, data.train, data.val, device)
    anchor = open_ledger(ANCHOR, data)
    adjusted = anchor.copy()
    for j, recipe in enumerate(lock['chosen']):
        if recipe['strength']:
            adjusted[..., j] = common.transfer(anchor[..., j], predictions[recipe['control']][..., j],
                                               predictions[recipe['arm']][..., j], recipe['strength'])
    path = output / 'locked-predictions.csv'
    save_predictions(path, data, adjusted, data.val)
    replay = open_ledger(path, data)
    np.testing.assert_array_equal(replay, adjusted)
    result = {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, replay, data.val),
              'paired': paired(data, anchor, replay), 'training_lock_sha256': sha256(lock_path),
              'prediction_sha256': sha256(path), 'images_per_prediction': 1, 'test_evaluations': 0}
    atomic_json(output / 'results.json', result)
    print(f"Locked development composite {result['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.stage, args.output, torch.device(args.device))
