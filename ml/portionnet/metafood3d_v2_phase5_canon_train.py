"""Learn an object-mean training embedding from one image without view-averaging predictions."""

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_phase4_distribution as previous
from . import metafood3d_v2_phase5_unidepth_reference as latest
from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


COMMON = previous.common
OUTPUT = COMMON.ROOT / 'metafood3d-v2-phase5-canon-train-v1'
ARMS = {'direct': 0., 'light': .20, 'strong': .60}
STRENGTHS = (0., .125, .25, .50, .75, 1.)
EPOCHS, WIDTH, BATCH = 28, 32, 256


class Estimator(nn.Module):
    def __init__(self, sizes, classes):
        super().__init__()
        self.visual = nn.ModuleList(nn.Sequential(nn.Linear(width, 56), nn.LayerNorm(56), nn.GELU()) for width in sizes[:3])
        self.canon = nn.Sequential(nn.Linear(56 * 3, 160), nn.LayerNorm(160), nn.GELU(),
                                   nn.Dropout(.20), nn.Linear(160, WIDTH * 3))
        self.shape = nn.Sequential(nn.Linear(sizes[3], 64), nn.LayerNorm(64), nn.GELU())
        self.head = nn.Sequential(nn.Linear(WIDTH * 3 + 64, 112), nn.LayerNorm(112), nn.GELU(),
                                  nn.Dropout(.15), nn.Linear(112, 3))
        self.classify = nn.Linear(WIDTH * 3, classes)

    def forward(self, x):
        merged = torch.cat([layer(p) for layer, p in zip(self.visual, x[:3], strict=True)], 1)
        semantic = self.canon(merged)
        return self.head(torch.cat((semantic, self.shape(x[3])), 1)), semantic, self.classify(semantic)


def preprocess(data, bank, fit, query, labels, device):
    inputs, scene_targets, transformations = [], [], []
    n = len(fit) * VIEWS
    for j, features in enumerate(bank):
        x = torch.as_tensor(features[np.r_[fit, query]], device=device, dtype=torch.float32)
        reference = x[:len(fit)]
        row = x.flatten(0, 1)
        loc, scale = row[:n].mean(0), row[:n].std(0).clamp_min(.035)
        inputs.append(((row - loc) / scale).clamp(-7., 7.))
        transformations.append((loc.cpu(), scale.cpu()))
        if j < 3:
            # Object means are supervision only. Evaluate each query independently.
            pooled = reference.mean(1)
            pooled = pooled - pooled.mean(0)
            _, s, axes = torch.linalg.svd(pooled, full_matrices=False)
            proj = (pooled @ axes[:WIDTH].T) / (s[:WIDTH] / np.sqrt(len(fit))).clamp_min(.10)
            scene_targets.append(proj.repeat_interleave(VIEWS, 0).clamp(-5., 5.))
    amount = torch.as_tensor(labels[fit], device=device)
    origin = torch.log1p(amount).mean(0)
    average = amount.mean(0)
    return inputs, torch.cat(scene_targets, 1), amount.repeat_interleave(VIEWS, 0), origin, average, transformations


def train_network(data, inputs, semantic, amounts, visual_class, origin, average, device, aux, artifact, transformations):
    seed_everything(COMMON.SEED)
    model = Estimator([x.shape[-1] for x in inputs], len(data.labels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.00085, weight_decay=.035)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.00008)
    rng = torch.Generator(device=device).manual_seed(COMMON.SEED)
    truth = torch.log1p(amounts)
    history = []
    for _ in range(EPOCHS):
        model.train()
        accumulator = torch.zeros(4, device=device)
        for ids in torch.randperm(len(amounts), device=device, generator=rng).split(BATCH):
            raw, latent, category = model([x[ids] for x in inputs])
            logged = (raw + origin).clamp(0., 9.4)
            logloss = F.smooth_l1_loss(logged, truth[ids], beta=.27)
            physical = F.smooth_l1_loss(torch.expm1(logged) / average, amounts[ids] / average, beta=.10)
            aux_loss = F.smooth_l1_loss(latent, semantic[ids], beta=.30)
            ce = F.cross_entropy(category, visual_class[ids], label_smoothing=.035)
            loss = logloss + .75 * physical + aux * aux_loss + .18 * ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            opt.step()
            accumulator += torch.stack((logloss, physical, aux_loss, ce)).detach() * len(ids)
        sched.step()
        history.append((accumulator / len(amounts)).cpu().tolist())
    model.eval()
    with torch.inference_mode():
        values = []
        for ids in torch.arange(len(amounts), len(inputs[0]), device=device).split(BATCH):
            y, _, _ = model([q[ids] for q in inputs])
            values.append(torch.expm1((y + origin).clamp(0., 9.4)))
        answer = torch.cat(values)
        one, _, _ = model([x[len(amounts):len(amounts) + 1] for x in inputs])
        torch.testing.assert_close(torch.expm1((one[0] + origin).clamp(0., 9.4)), answer[0], atol=.003, rtol=.00002)
    if artifact is not None:
        atomic_checkpoint(artifact, {'state_dict': model.state_dict(), 'normalization': transformations,
                                    'logged_origin': origin.cpu(), 'history': history, 'auxiliary_loss_weight': aux})
    return answer.cpu().numpy()[..., :2].astype(np.float64), history


def train_fit(data, bank, labels, fit, held, device, artifacts=None):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('A held specimen is not permitted to provide an embedding target.')
    arrays, target, mass, origin, mean, norm = preprocess(data, bank, fit, held, labels, device)
    cats = torch.as_tensor(data.classes[fit], device=device).repeat_interleave(VIEWS)
    output, history = {}, {}
    for arm, alpha in ARMS.items():
        path = artifacts / f'{arm}.pt' if artifacts is not None else None
        v, evidence = train_network(data, arrays, target, mass, cats, origin, mean, device, alpha, path, norm)
        output[arm], history[arm] = v.reshape(len(held), VIEWS, 2), evidence
    return output, history


def select(data, panel, strong, slots, exact_energy):
    y = data.targets[data.train, None]
    folds = [np.searchsorted(data.train, h) for _, h in data.folds(COMMON.SEED)]
    exact = np.arange(len(slots))[:, None], slots
    choices, scans = [], []
    for j in (0, 1):
        options = []
        a = panel['direct'][..., j]
        for arm in tuple(ARMS)[1:]:
            b = panel[arm][..., j]
            centers = [(a, a, b), (strong[..., j], a, b)]
            if j == 1:
                centers.append((exact_energy, a[exact], b[exact]))
            for weight in STRENGTHS:
                detail = []
                for base, x, z in centers:
                    pred = COMMON.transfer(base, x, z, weight) if weight else base
                    change = (np.abs(pred - y[..., j]) - np.abs(base - y[..., j])).mean(1)
                    by_fold = [float(change[f].mean()) for f in folds]
                    detail.append({'delta': float(change.mean()), 'fold_delta': by_fold, 'wins': sum(t < 0 for t in by_fold)})
                eligible = not weight or all(v['delta'] < 0 and v['wins'] >= 4 for v in detail)
                options.append({'arm': arm, 'strength': weight, 'eligible': eligible, 'detail': detail,
                                'worst': max(w['delta'] for w in detail)})
        choices.append(min((r for r in options if r['eligible']), key=lambda r: r['worst']))
        scans.append(options)
    return choices, scans


def run(args):
    torch.set_num_threads(4)
    data = Development.load(COMMON.PREPARED)
    bank, provenance = previous.features(data)
    strong, slots, energy = latest.updated_reference(data)
    physical = np.zeros((len(data.objects), 3), np.float32)
    physical[data.train] = np.column_stack((data.targets[data.train], training_mass(data)[data.train]))
    device = torch.device(args.device)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'source_sha256': sha256(__file__), 'dataset': data.fingerprint, 'seed': COMMON.SEED, 'images_per_prediction': 1,
            'test_evaluations': 0, 'epochs': EPOCHS, 'bottleneck_dimension': WIDTH, 'arms': ARMS, 'features': provenance,
            'reference_sha256': sha256(latest.ANCHOR), 'device': str(device), 'batch_size': BATCH}
    spec, lock, pack = (output / k for k in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(spec, plan)
        panel = {k: np.full((len(data.train), VIEWS, 2), np.nan) for k in ARMS}
        details = []
        for fit, held in data.folds(COMMON.SEED):
            pred, history = train_fit(data, bank, physical, fit, held, device)
            for k, v in pred.items():
                panel[k][np.searchsorted(data.train, held)] = v
            details.append({'train': fit.tolist(), 'held': held.tolist(), 'history': history})
            print(f'Canonical neural fold {len(details)}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in panel.values()):
            raise ValueError('Incomplete held original training views.')
        choices, scan = select(data, panel, strong, slots, energy)
        np.savez_compressed(pack, ids=data.train, source_frames=data.view_indices[data.train], **panel)
        mae = {k: np.abs(x - data.targets[data.train, None]).mean((0, 1)).tolist() for k, x in panel.items()}
        atomic_json(lock, {'plan_sha256': sha256(spec), 'archive_sha256': sha256(pack), 'selected': choices,
                          'trials': scan, 'folds': details, 'training_mae_ml_kcal': mae,
                          'development_evaluations': 0, 'test_evaluations': 0})
        print(mae, [(row['arm'], row['strength']) for row in choices], flush=True)
        return

    rules = read_json(lock)
    if read_json(spec) != plan or rules['plan_sha256'] != sha256(spec) or rules['archive_sha256'] != sha256(pack):
        raise ValueError('The canonical model training plan changed.')
    if not any(x['strength'] for x in rules['selected']):
        print('Out-of-fold selection locked zero canonical corrections.', flush=True)
        return
    scores = output / 'results.json'
    if scores.exists():
        raise FileExistsError(scores)
    estimates, _ = train_fit(data, bank, physical, data.train, data.val, device, artifacts=output)
    base = open_ledger(latest.ANCHOR, data)
    result = base.copy()
    for j, item in enumerate(rules['selected']):
        if item['strength']:
            result[..., j] = COMMON.transfer(base[..., j], estimates['direct'][..., j], estimates[item['arm']][..., j], item['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    stats = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, result, data.val),
             'paired': paired(data, base, result), 'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock),
             'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(scores, stats)
    print(f"Locked canonical neural score {stats['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(p.parse_args())
