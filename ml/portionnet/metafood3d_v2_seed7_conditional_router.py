"""Choose convex combinations of matched single-image heads on seed-7 object folds."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25_crossfit import MOGE, OUTPUT as CROSSFIT
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_rank_calibration import descriptors, standardize
from .metafood3d_v2_seed7_view_distill import ANCHOR, SEED, load_features
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-conditional-router-v1')
CHARGES = (.03, .3)
CASES = [('static', 0.), *((mode, weight) for mode in ('amounts', 'geometry') for weight in CHARGES)]
AGREEMENT_BAND = .35
MAX_STEPS = 100


def archived_crops(data):
    oof_path = CROSSFIT / 'training-oof.npz'
    with np.load(oof_path, allow_pickle=False) as store:
        if not np.array_equal(store['ids'], data.train):
            raise ValueError('Incorrect original training row ordering.')
        oof = store['predicted'][..., :3, :]
    development = []
    hashes = {str(oof_path): sha256(oof_path)}
    for index, (fit, held) in enumerate(data.folds(SEED), 1):
        folder = CROSSFIT / f'fold-{index}'
        status_path = folder / 'complete.json'
        status = read_json(status_path)
        config = status['configuration']
        predictions = folder / 'predictions.npz'
        digest = sha256(predictions)
        if (config['dataset'] != data.fingerprint or config['inference_images'] != 1
                or config['test_evaluations'] != 0 or status['predictions_sha256'] != digest
                or not np.array_equal(config['training_ids'], fit) or not np.array_equal(config['held_training_ids'], held)
                or status['candidate_axes'] != ['direct', 'factor', 'size_fusion', 'mean']):
            raise ValueError('Archived fold identity, signature, or split does not match seed 7.')
        with np.load(predictions, allow_pickle=False) as store:
            if not np.array_equal(store['fold'][..., :3, :], oof[np.searchsorted(data.train, held)]):
                raise ValueError('Training forecast does not match the archived held-object fold.')
            development.append(store['development'][..., :3, :])
        hashes[str(predictions)] = digest
        hashes[str(status_path)] = sha256(status_path)
    return oof, np.stack(development), ['direct', 'factor', 'size_fusion'], hashes


def signed_forecasts(data, archive, manifest):
    expected = read_json(manifest)
    digest = sha256(archive)
    required = {'seed': SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
                'sha256': digest}
    if any(expected[name] != value for name, value in required.items()):
        raise ValueError('The matched forecast archive has another split, seed, or signature.')
    folds = [{'fit_ids': fit.tolist(), 'held_ids': held.tolist()} for fit, held in data.folds(SEED)]
    if folds != expected['folds']:
        raise ValueError('The forecast archive must attest exact fitting and held object IDs for seed 7.')
    with np.load(archive, allow_pickle=False) as store:
        if not np.array_equal(store['train_ids'], data.train) or not np.array_equal(store['dev_ids'], data.val):
            raise ValueError('Forecast object IDs differ from the original split.')
        return store['train'], store['development'], store['branches'].tolist(), {str(archive): digest, str(manifest): sha256(manifest)}


def feature_matrix(prediction, shape, mode):
    log = np.log1p(prediction)
    center = log.mean(-2, keepdims=True)
    relative = (log - center).reshape(*prediction.shape[:2], -1)
    ratio = center[..., 0, 1:2] - center[..., 0, :1]
    values = [center[..., 0, :], ratio, relative]
    if mode == 'geometry':
        values.append(shape)
    return np.concatenate(values, axis=-1)


class Mixture(nn.Module):
    """Softmax head weights are bounded, with every output between existing forecasts."""

    def __init__(self, channels, dimension):
        super().__init__()
        self.intercept = nn.Parameter(torch.zeros((channels, 2)))
        self.slope = nn.Parameter(torch.zeros((dimension, channels, 2)))

    def forward(self, branches, features):
        logit = self.intercept + (features @ self.slope.flatten(1)).view(-1, *self.intercept.shape)
        weight = logit.softmax(dim=1)
        return (weight * branches).sum(1), weight


def fit_mixture(forecast, shape, expected, scale, mode, regularization):
    seed_everything(SEED)
    channels = forecast.shape[2]
    fit_features = feature_matrix(forecast, shape, mode)
    matrix = torch.from_numpy(standardize(fit_features, fit_features[:1])[0].astype(np.float32))
    if mode == 'static':
        matrix = matrix[:, :0]
    branch = torch.from_numpy((forecast.reshape(-1, channels, 2) / scale).astype(np.float32))
    target = torch.from_numpy((np.repeat(expected, VIEWS, axis=0) / scale).astype(np.float32))
    model = Mixture(channels, matrix.shape[1])
    optimizer = torch.optim.LBFGS(model.parameters(), lr=.6, max_iter=MAX_STEPS, tolerance_grad=1.e-7,
                                  line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        output, _ = model(branch, matrix)
        loss = F.smooth_l1_loss(output, target, beta=.04) + .001 * model.intercept.square().mean()
        if matrix.shape[1]:
            loss = loss + regularization * model.slope.square().mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    return model.eval(), fit_features


@torch.inference_mode()
def apply_mixture(model, fit_features, forecast, shape, scale, mode):
    query = feature_matrix(forecast, shape, mode)
    matrix = torch.from_numpy(standardize(fit_features, query)[1].astype(np.float32))
    if mode == 'static':
        matrix = matrix[:, :0]
    channels = forecast.shape[2]
    branch = torch.from_numpy((forecast.reshape(-1, channels, 2) / scale).astype(np.float32))
    result, weights = model(branch, matrix)
    result = result.numpy().reshape(*forecast.shape[:2], 2) * scale
    lo, hi = forecast.min(2), forecast.max(2)
    if ((result < lo - .001) | (result > hi + .001)).any():
        raise ValueError('A convex router prediction left the available one-image branch range.')
    return result, weights.numpy().reshape(forecast.shape)


def fit_training(data, forecast, shape, scale):
    oof = {case: np.full(forecast.shape[:2] + (2,), np.nan) for case in CASES}
    for index, (fit, held) in enumerate(data.folds(SEED), 1):
        fi = np.searchsorted(data.train, fit)
        hi = np.searchsorted(data.train, held)
        if np.intersect1d(fit, held).size or not np.array_equal(data.train[fi], fit) or not np.array_equal(data.train[hi], held):
            raise ValueError('Second-stage calibration requires distinct training objects for each validation fold.')
        for mode, charge in CASES:
            model, normalizer = fit_mixture(forecast[fi], shape[fit], data.targets[fit], scale, mode, charge)
            oof[(mode, charge)][hi], _ = apply_mixture(model, normalizer, forecast[hi], shape[held], scale, mode)
        print(f'Conditional router training fold {index}/5 complete.', flush=True)
    if any(not np.isfinite(x).all() for x in oof.values()):
        raise ValueError('Incomplete out-of-fold results.')
    truth = data.targets[data.train, None]
    error = {case: (np.abs(active - truth).mean(1) / scale).mean(1) for case, active in oof.items()}
    static = error[CASES[0]]
    review = []
    for case, errors in error.items():
        fold_changes = [float((errors - static)[np.searchsorted(data.train, held)].mean()) for _, held in data.folds(SEED)]
        score = float(errors.mean())
        review.append({'mode': case[0], 'regularization': case[1], 'score': score, 'objective': score + .4 * np.std(fold_changes),
                       'metrics': metrics(data, oof[case], data.train), 'fold_changes': fold_changes})
    conditionals = [row for row in review if row['mode'] != 'static']
    return min(review, key=lambda row: row['objective']), min(conditionals, key=lambda row: row['objective']), review, oof


def predict_dev(data, forecast, shape, dev, scale, choice, output, label):
    model, normalizer = fit_mixture(forecast, shape[data.train], data.targets[data.train], scale, *choice)
    # Each fold provides a different estimate for the same supplied dev image. No image is combined across views.
    pieces = [apply_mixture(model, normalizer, values, shape[data.val], scale, choice[0]) for values in dev]
    atomic_checkpoint(output / f'{label}.pt', {'router': model.state_dict(), 'mode': choice[0], 'charge': choice[1],
                                              'fit_features': torch.from_numpy(normalizer), 'scale': torch.from_numpy(scale)})
    return np.mean([y for y, _ in pieces], axis=0), np.mean([w for _, w in pieces], axis=(0, 1, 2))


def transfer(incumbent, baseline, estimate):
    log_incumbent, log_baseline = np.log1p(incumbent), np.log1p(baseline)
    agreement = np.exp(-.5 * ((log_incumbent - log_baseline) / AGREEMENT_BAND) ** 2)
    return np.expm1(log_incumbent + agreement * (np.log1p(estimate) - log_baseline)).clip(0.)


def run(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = Development.load(PREPARED)
    forecast, dev, branches, hashes = (signed_forecasts(data, args.forecasts, args.manifest) if args.forecasts
                                       else archived_crops(data))
    if (forecast.shape != (len(data.train), VIEWS, len(branches), 2) or len(branches) < 2
            or dev.shape != (5, len(data.val), VIEWS, len(branches), 2)
            or not np.isfinite(forecast).all() or not np.isfinite(dev).all() or min(forecast.min(), dev.min()) < 0.):
        raise ValueError('Malformed matched single-image branch forecast matrices.')
    _, geometry, _ = load_features(data)
    shape = descriptors(data, geometry)
    scale = data.targets[data.train].astype(np.float64).mean(0)
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {'seed': SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
                  'train_objects': len(data.train), 'development_objects': len(data.val), 'source_sha256': sha256(Path(__file__)),
                  'baseline_sha256': sha256(args.incumbent), 'inputs_sha256': {**hashes, str(MOGE): sha256(MOGE)},
                  'branches': branches, 'configurations': CASES, 'transfer_agreement_band': AGREEMENT_BAND}
    atomic_json(args.output / 'protocol.json', provenance)
    winner, conditional, review, calibration_oof = fit_training(data, forecast, shape, scale)
    atomic_json(args.output / 'training-lock.json', {'protocol': provenance, 'winner': winner, 'conditional': conditional,
                'candidates': review})
    for case, prediction in calibration_oof.items():
        save_predictions(args.output / f'training-{case[0]}-{case[1]:g}.csv', data, prediction, data.train)
    baseline, base_weight = predict_dev(data, forecast, shape, dev, scale, CASES[0], args.output, 'static')
    conditional_config = (conditional['mode'], conditional['regularization'])
    routed, weights = predict_dev(data, forecast, shape, dev, scale, conditional_config, args.output, 'conditional')
    incumbent = open_ledger(args.incumbent, data)
    result = {'protocol': provenance, 'winner': winner, 'conditional': conditional, 'scores': {},
              'mean_weights': {'static': base_weight.tolist(), 'conditional': weights.tolist()}}
    pairs = [('static', baseline, baseline), ('conditional', routed, baseline), ('incumbent', incumbent, incumbent),
             ('transfer', transfer(incumbent, baseline, routed), incumbent)]
    for name, prediction, reference in pairs:
        ledger = args.output / f'{name}.csv'
        save_predictions(ledger, data, prediction, data.val)
        result['scores'][name] = {'metrics': metrics(data, prediction, data.val), 'paired': paired(data, reference, prediction),
                                  'sha256': sha256(ledger)}
        print(name, result['scores'][name]['metrics'], flush=True)
    atomic_json(args.output / 'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--incumbent', type=Path, default=ANCHOR)
    parser.add_argument('--forecasts', type=Path)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if bool(args.forecasts) != bool(args.manifest):
        parser.error('--forecasts and --manifest must be provided together.')
    run(args)
