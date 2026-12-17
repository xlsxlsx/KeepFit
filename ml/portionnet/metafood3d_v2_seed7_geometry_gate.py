"""Learn a bounded single-image gate from matched MoGe out-of-fold predictions."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_seed7_moge_capacity as matched
from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_dino_large import OUTPUT as DINO_LARGE
from .metafood3d_v2_moge3_dense_features import OUTPUT as DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


ROOT = Path('research/portionnet')
SOURCE = ROOT / 'metafood3d-v2-seed7-moge3-dense-compare-v1'
ANCHOR = ROOT / 'metafood3d-v2-seed7-area-shape-slopes-v1/shape-conditioned.csv'
OUTPUT = ROOT / 'metafood3d-v2-seed7-neural-geometry-gate-v1'
HEADS = ('moge2-base-400', 'moge3-dense-1225')
REF_WEIGHT = np.array([.5, .25], dtype=np.float32)
SEED = 7
EPOCHS = 24
KINDS = ('geometry', 'appearance')


def train_ledger(data, path):
    expected = {(data.objects[i]['object_id'], image): (p, j) for p, i in enumerate(data.train)
                for j, image in enumerate(data.objects[i]['views'])}
    out = np.full((len(data.train), VIEWS, 2), np.nan)
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            p, j = expected.pop((row['object_id'], row['rgb_member']))
            truth = np.array([row['true_volume_ml'], row['true_energy_kcal']], dtype=np.float64)
            if not np.allclose(truth, data.targets[data.train[p]], rtol=1.e-7, atol=1.e-7):
                raise ValueError('Training ledger changed the original label.')
            out[p, j] = float(row['volume_ml']), float(row['energy_kcal'])
    if expected or not np.isfinite(out).all():
        raise ValueError('Training ledger does not cover all original RGB rows.')
    return out


def paired_inputs(data):
    prior = read_json(SOURCE / 'results.json')
    lock = read_json(SOURCE / 'training-lock.json')
    if (prior['dataset'] != data.fingerprint or prior['seed'] != SEED or prior['images_per_prediction'] != 1
            or prior['test_evaluations'] != 0 or prior['training_lock_sha256'] != sha256(SOURCE / 'training-lock.json')
            or not np.array_equal(lock['oof_locked_strengths']['dense3-over-base2'], REF_WEIGHT)):
        raise ValueError('Matched V3/Base2 training protocol changed.')
    training = []
    proof = {}
    for name in HEADS:
        path = SOURCE / f'{name}-oof.csv'
        values = train_ledger(data, path)
        if abs(metrics(data, values, data.train)['selection_score'] - lock['oof'][name]['selection_score']) > 1.e-9:
            raise ValueError(f'{name} OOF score changed.')
        training.append(values)
        proof[name] = sha256(path)
    sources = [matched.checked_moge(matched.BASE, data, matched.BASE_SHA), matched.checked_moge(DENSE, data, WEIGHT_SHA256)]
    base, latest = (a[0] for a in sources)
    appearance = DINO_LARGE / 'dinov2-large-features.npz'
    stamp = read_json(appearance.with_suffix('.json'))
    if (stamp['inputs']['dataset'] != data.fingerprint or stamp['inputs']['test_views'] != 0
            or stamp['inputs']['inference_images_per_row'] != 1 or stamp['sha256'] != sha256(appearance)):
        raise ValueError('Frozen appearance source changed.')
    with np.load(appearance, allow_pickle=False) as bank:
        visual = np.concatenate((bank['full'], bank['crop']), axis=1).reshape(len(data.objects), VIEWS, -1)
    with np.load(matched.FOREGROUND, allow_pickle=False) as bank:
        if bank['fingerprint'].item() != data.fingerprint:
            raise ValueError('RGB outline source changed.')
        outline = bank['features']
    geometric = np.concatenate((base, latest, latest - base, outline[..., :16]), axis=-1).astype(np.float32)
    inputs = {'geometric': torch.from_numpy(geometric), 'appearance': torch.from_numpy(visual)}
    info = {'oof_ledgers_sha256': proof, 'feature_sha256': [s[1]['features_sha256'] for s in sources],
            'dino_large_sha256': stamp['sha256'], 'outline_sha256': sha256(matched.FOREGROUND),
            'oof_lock_sha256': prior['training_lock_sha256']}
    return np.log1p(np.stack(training, axis=-2)).astype(np.float32), inputs, prior, info


def make_features(inputs, amounts, fit, active):
    standard = []
    geo = inputs['geometric']
    med = geo[fit].flatten(0, 1).median(0).values
    q = torch.quantile(geo[fit].flatten(0, 1), torch.tensor([.05, .95]), dim=0)
    scale = ((q[1] - q[0]) / 3.2897).clamp_min(.035)
    standard.append(((geo - med) / scale).clamp(-6., 6.))
    lg = torch.from_numpy(amounts)
    training = lg[fit].flatten(0, 2)
    amount_center, amount_scale = training.mean(0), training.std(0).clamp_min(.1)
    standard.append(((lg - amount_center) / amount_scale).flatten(2))
    files = {'metric_center': med, 'metric_scale': scale, 'amount_center': amount_center, 'amount_scale': amount_scale}
    if active == 'appearance':
        raw = inputs['appearance']
        average = raw[fit].mean(1)
        center = average.mean(0)
        _, _, projector = torch.pca_lowrank(average - center, q=18, center=False, niter=3)
        embedding = (raw - center) @ projector
        stretch = embedding[fit].flatten(0, 1).std(0).clamp_min(.02)
        standard.append((embedding / stretch).clamp(-6., 6.))
        files.update({'dino_center': center, 'dino_projector': projector, 'dino_scale': stretch})
    return torch.cat(standard, -1), files


class Gate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(.25),
                                 nn.Linear(48, 24), nn.LayerNorm(24), nn.GELU(), nn.Linear(24, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('ref', torch.from_numpy(REF_WEIGHT.copy()))

    def forward(self, flattened):
        return (self.ref + .65 * self.net(flattened).tanh()).clamp(0, 1)


def fit_model(data, amounts, inputs, fit, query, active):
    seed_everything(SEED)
    feature, normalization = make_features(inputs, amounts, fit, active)
    fit_image = feature[fit].flatten(0, 1)
    y = torch.from_numpy(data.targets[fit].repeat(VIEWS, axis=0))
    quantity = torch.from_numpy(amounts[fit]).flatten(0, 1)
    end, offset = quantity[:, 0], quantity[:, 1] - quantity[:, 0]
    normalizer = y.mean(0).clamp_min(1.)
    model = Gate(fit_image.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00007)
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        model.train()
        for index in torch.randperm(len(fit_image), generator=generator).split(192):
            weight = model(fit_image[index])
            log_value = end[index] + weight * offset[index]
            measured = log_value.expm1().clamp_min(0.)
            loss = ((measured - y[index]) / normalizer).abs().mean()
            loss = loss + .12 * F.smooth_l1_loss(log_value, y[index].log1p()) + .045 * (weight - model.ref).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    model.eval()
    with torch.inference_mode():
        result = model(feature[query].flatten(0, 1)).reshape(len(query), VIEWS, 2).numpy()
    return result, {'model': model.state_dict(), 'normalization': normalization, 'kind': active}


def run():
    torch.set_num_threads(4)
    data = Development.load(matched.PREPARED)
    train_log, inputs, prior, stamps = paired_inputs(data)
    shape = (len(data.objects), VIEWS, 2, 2)
    amounts = np.zeros(shape, np.float32)
    amounts[data.train] = train_log
    fold_specs = [pair for pair in data.folds(SEED)]
    folds = [np.searchsorted(data.train, held) for _, held in fold_specs]
    fitted = {kind: np.full_like(train_log[..., 0, :], np.nan) for kind in KINDS}
    for i, (fit, held) in enumerate(fold_specs):
        for name in KINDS:
            weights, _ = fit_model(data, amounts, inputs, fit, held, name)
            fitted[name][folds[i]] = weights
        print(f'Neural geometric gate training fold {i + 1}/5 complete.', flush=True)
    mean = data.targets[data.train].astype(np.float64).mean(0)
    start = train_log[..., 0, :]
    change = train_log[..., 1, :] - start
    absolute = data.targets[data.train, None]
    base = np.abs(np.expm1(start + change * REF_WEIGHT) - absolute)
    rules = []
    for name in KINDS:
        for mix in (.50, 1.):
            gate = REF_WEIGHT + mix * (fitted[name] - REF_WEIGHT)
            diff = np.abs(np.expm1(start + change * gate) - absolute) - base
            errors = np.array([(diff[group] / mean).mean() for group in folds])
            ranking = errors.mean() + .25 * errors.std()
            rules.append({'kind': name, 'mix': mix, 'fold_change': errors.tolist(),
                          'objective': float(ranking), 'qualified': bool(ranking < 0 and (errors < 0).sum() >= 4)})
    selected = min((r for r in rules if r['qualified']), key=lambda row: row['objective'], default=None)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = {'seed': SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
              'source_sha256': sha256(Path(__file__)), 'input_digests': stamps, 'fixed_global_weights': REF_WEIGHT.tolist(),
              'candidate_oof': rules, 'selected': selected, 'epochs': EPOCHS,
              'fold_held_ids': [held.tolist() for _, held in fold_specs], 'anchor_sha256': sha256(ANCHOR)}
    atomic_json(OUTPUT / 'training-lock.json', config)
    reference = read_json(ANCHOR.parent / 'results.json')
    if (config['anchor_sha256'] != reference['ledger_sha256']
            or reference['training_lock_sha256'] != sha256(ANCHOR.parent / 'training-lock.json')):
        raise ValueError('Current reference changed.')
    incumbent = open_ledger(ANCHOR, data)
    prediction = incumbent
    if selected is not None:
        for column, name in enumerate(HEADS):
            path = SOURCE / f'{name}.csv'
            if sha256(path) != prior['candidates'][name]['ledger_sha256']:
                raise ValueError('A matched development feature forecast changed.')
            amounts[data.val, :, column] = np.log1p(open_ledger(path, data))
        dynamic, state = fit_model(data, amounts, inputs, data.train, data.val, selected['kind'])
        atomic_checkpoint(OUTPUT / 'gate.pt', {**state, 'training_lock_sha256': sha256(OUTPUT / 'training-lock.json')})
        shift = (amounts[data.val, :, 1] - amounts[data.val, :, 0]) * selected['mix'] * (dynamic - REF_WEIGHT)
        prediction = np.maximum(np.expm1(np.log1p(incumbent) + shift), 0.)
    ledger = OUTPUT / 'selected.csv'
    save_predictions(ledger, data, prediction, data.val)
    score = metrics(data, prediction, data.val)
    proof = {'metrics': score, 'ledger_sha256': sha256(ledger), 'paired_vs_reference': paired(data, incumbent, prediction)}
    atomic_json(OUTPUT / 'results.json', {**config, 'training_lock_sha256': sha256(OUTPUT / 'training-lock.json'),
                'candidates': {'selected': proof}, 'reference': metrics(data, incumbent, data.val)})
    print(f'Neural geometric gate: {score["selection_score"]:.6%}, selected={selected}', flush=True)


if __name__ == '__main__':
    run()
