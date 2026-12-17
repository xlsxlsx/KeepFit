"""Fit physical-quantity distributions and a matched direct estimator to grouped single RGBs."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_phase3_view_kernel as baseline
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-distribution-v1'
EPOCHS = 36
BATCH = 256
BINS = 48
ARMS = ('direct', 'distribution', 'joint')
STRENGTHS = (0., .125, .25, .5, .75, 1.)


class AmountReader(nn.Module):
    def __init__(self, widths, labels):
        super().__init__()
        self.towers = nn.ModuleList(nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.GELU()) for width in widths)
        self.shared = nn.Sequential(nn.Dropout(.15), nn.Linear(48 * len(widths), 128), nn.LayerNorm(128), nn.GELU(),
                                    nn.Dropout(.15), nn.Linear(128, 96), nn.GELU())
        self.direct = nn.Linear(96, 3)
        self.histogram = nn.Linear(96, 3 * BINS)
        self.category = nn.Linear(96, labels)

    def forward(self, parts):
        x = self.shared(torch.cat([layer(value) for layer, value in zip(self.towers, parts, strict=True)], 1))
        return F.softplus(self.direct(x)), self.histogram(x).reshape(len(x), 3, BINS), self.category(x)


def distribution_edges(truth):
    # Denser bins in the observed body, with extra space beyond the fitted labels for tail estimates.
    maximum = truth.amax(0) * 1.65
    t = torch.linspace(0., 1., BINS + 1, device=truth.device)
    return maximum[:, None] * t[None].pow(2.4)


def read_quantile(probability, edges, fraction):
    cdf = probability.cumsum(-1)
    index = (cdf < fraction).sum(-1).clamp_max(BINS - 1)
    expanded = edges.unsqueeze(0).expand(len(cdf), -1, -1)
    lower = expanded.gather(-1, index.unsqueeze(-1)).squeeze(-1)
    upper = expanded.gather(-1, (index + 1).unsqueeze(-1)).squeeze(-1)
    stop = cdf.gather(-1, index.unsqueeze(-1)).squeeze(-1)
    bin_mass = probability.gather(-1, index.unsqueeze(-1)).squeeze(-1)
    portion = (1. - (stop - fraction) / bin_mass.clamp_min(1.e-8)).clamp(0., 1.)
    return lower + portion * (upper - lower)


def features(data):
    visual, outline, rgb_hash = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    return [*visual, np.concatenate((outline, geometry), axis=-1)], {
        'dino_sha256': rgb_hash, 'outline_sha256': sha256(common.FOREGROUND), 'moge_sha256': stamp['features_sha256']}


def fit_predict(data, bank, physical, fit, query, device, save=None):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Disjoint original training objects required.')
    selected = np.r_[fit, query]
    nfit = len(fit) * VIEWS
    arrays = []
    norm = []
    for source in bank:
        values = torch.as_tensor(source[selected], device=device).flatten(0, 1).float()
        center = values[:nfit].mean(0)
        spread = values[:nfit].std(0).clamp_min(.035)
        arrays.append(((values - center) / spread).clamp(-7., 7.))
        norm.append((center.cpu(), spread.cpu()))
    y = torch.as_tensor(physical[fit], device=device, dtype=torch.float32)
    target_scale = y.mean(0)
    normalized = y / target_scale
    label = normalized.repeat_interleave(VIEWS, 0)
    classes = torch.as_tensor(data.classes[fit], device=device).repeat_interleave(VIEWS)
    edges = distribution_edges(normalized)
    mid = (edges[:, :-1] + edges[:, 1:]) * .5
    width = edges[:, 1:] - edges[:, :-1]
    # Uniform within each bin, approximate the integrated squared CDF error at bin midpoints.
    outcome_cdf = (label[..., None] <= mid).float()
    outcome_bin = (label[..., None] > edges[:, 1:]).sum(-1).clamp_max(BINS - 1)
    device_rng = torch.Generator(device=device).manual_seed(common.SEED)
    seed_everything(common.SEED)
    model = AmountReader([x.shape[-1] for x in arrays], len(data.labels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.00007)
    history = []
    for _ in range(EPOCHS):
        model.train()
        tally = torch.zeros(4, device=device)
        for index in torch.randperm(nfit, generator=device_rng, device=device).split(BATCH):
            direct, logits, category = model([x[index] for x in arrays])
            probability = logits.softmax(-1)
            predicted_cdf = probability.cumsum(-1) - probability * .5
            error = (predicted_cdf - outcome_cdf[index]).square()
            ranked_score = (error * width).sum(-1).mean()
            support = F.cross_entropy(logits.flatten(0, 1), outcome_bin[index].flatten())
            point = F.smooth_l1_loss(direct, label[index], beta=.12)
            classify = F.cross_entropy(category, classes[index], label_smoothing=.04)
            loss = point + ranked_score + .18 * support + .20 * classify
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            opt.step()
            tally += len(index) * torch.stack((point, ranked_score, support, classify)).detach()
        schedule.step()
        history.append((tally / nfit).cpu().tolist())

    model.eval()
    with torch.inference_mode():
        direct, median = [], []
        for index in torch.arange(nfit, len(arrays[0]), device=device).split(BATCH):
            prediction, logits, _ = model([x[index] for x in arrays])
            direct.append(prediction * target_scale)
            median.append(read_quantile(logits.softmax(-1), edges, .5) * target_scale)
        outputs = [torch.cat(x).reshape(len(query), VIEWS, 3)[..., :2].cpu().numpy().astype(np.float64)
                   for x in (direct, median)]
        first = [x[nfit:nfit + 1] for x in arrays]
        single, logits, _ = model(first)
        for value, checked in zip(outputs, (single, read_quantile(logits.softmax(-1), edges, .5)), strict=True):
            np.testing.assert_allclose(value[0, 0], (checked * target_scale)[0, :2].cpu().numpy(), atol=.002, rtol=1.e-5)
    if save is not None:
        atomic_checkpoint(save, {'state_dict': model.state_dict(), 'fitting_objects': fit.tolist(), 'standardization': norm,
                                 'physical_target_scale': target_scale.cpu(), 'bin_edges': edges.cpu(), 'history': history})
    return {'direct': outputs[0], 'distribution': outputs[1], 'joint': .5 * (outputs[0] + outputs[1])}, history


def select(data, panels, strong, slots, energy):
    truth = data.targets[data.train, None]
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    rows = np.arange(len(data.train))[:, None], slots
    chosen, trials = [], []
    # Direct model blending and same-model distribution corrections are two distinct comparisons.
    modes = [('direct', True), ('distribution', True), ('joint', True), ('distribution', False), ('joint', False)]
    for endpoint in (0, 1):
        records = []
        for name, blend in modes:
            prediction = panels[name][..., endpoint]
            reference = panels['direct'][..., endpoint]
            for weight in STRENGTHS:
                evidence = {}
                comparisons = {'strong': (strong[..., endpoint], reference, prediction)}
                if endpoint == 1:
                    comparisons['strong_exact_views'] = (energy, reference[rows], prediction[rows])
                if not blend:
                    comparisons['matched_direct'] = (reference, reference, prediction)
                for key, (anchor, a, b) in comparisons.items():
                    proposal = (1. - weight) * anchor + weight * b if blend else common.transfer(anchor, a, b, weight)
                    if not weight:
                        proposal = anchor
                    delta = (np.abs(proposal - truth[..., endpoint]) - np.abs(anchor - truth[..., endpoint])).mean(1)
                    fold = [float(delta[group].mean()) for group in groups]
                    evidence[key] = {'mae_change': float(delta.mean()), 'folds': fold, 'wins': sum(value < 0 for value in fold)}
                eligible = weight == 0. or all(row['wins'] >= 4 and row['mae_change'] < 0 for row in evidence.values())
                records.append({'arm': name, 'strength': weight, 'blend': blend, 'eligible': eligible, 'evidence': evidence,
                                'worst_mae_change': max(row['mae_change'] for row in evidence.values())})
        chosen.append(min((r for r in records if r['eligible']), key=lambda r: r['worst_mae_change']))
        trials.append(records)
    return chosen, trials


def run(args):
    torch.set_num_threads(4)
    data = Development.load(common.PREPARED)
    bank, provenance = features(data)
    physical = np.zeros((len(data.objects), 3), np.float32)
    physical[data.train] = np.column_stack((data.targets[data.train], training_mass(data)[data.train]))
    strong, slots, energy, sources = baseline.strong_reference(data)
    device = torch.device('cuda')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    protocol = {'dataset': data.fingerprint, 'seed': common.SEED, 'epochs': EPOCHS, 'batch': BATCH,
                'images_per_prediction': 1, 'test_evaluations': 0, 'source_sha256': sha256(__file__),
                'bin_count': BINS, 'features': provenance, 'strong_oof': sources, 'anchor_sha256': sha256(baseline.ANCHOR)}
    plan, lock, package = output / 'plan.json', output / 'training-lock.json', output / 'training-oof.npz'
    if args.stage == 'train':
        if lock.exists() or package.exists():
            raise FileExistsError('Training result already exists.')
        atomic_json(plan, protocol)
        panel = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ARMS}
        evidence = []
        for fit, held in data.folds(common.SEED):
            start = time.perf_counter()
            predictions, history = fit_predict(data, bank, physical, fit, held, device)
            rows = np.searchsorted(data.train, held)
            for name in ARMS:
                panel[name][rows] = predictions[name]
            evidence.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist(), 'history': history})
            print(f'Distribution fold {len(evidence)}/5 complete ({time.perf_counter() - start:.1f}s).', flush=True)
        if not all(np.isfinite(x).all() for x in panel.values()):
            raise ValueError('Missing grouped training outcomes.')
        chosen, trials = select(data, panel, strong, slots, energy)
        np.savez_compressed(package, ids=data.train, frames=data.view_indices[data.train], **panel)
        locked = {'plan_sha256': sha256(plan), 'oof_sha256': sha256(package), 'chosen': chosen, 'trials': trials,
                  'folds': evidence, 'test_evaluations': 0, 'development_evaluations': 0,
                  'mae_ml_kcal': {key: np.abs(value - data.targets[data.train, None]).mean((0, 1)).tolist() for key, value in panel.items()}}
        atomic_json(lock, locked)
        print(locked['mae_ml_kcal'], [(r['arm'], r['strength']) for r in chosen], flush=True)
        return

    signed = read_json(lock)
    if read_json(plan) != protocol or signed['plan_sha256'] != sha256(plan) or signed['oof_sha256'] != sha256(package):
        raise ValueError('Training plan or fold results changed.')
    if not any(r['strength'] for r in signed['chosen']):
        print('No nonzero strength passed the grouped training gate.', flush=True)
        return
    result = output / 'results.json'
    if result.exists():
        raise FileExistsError(result)
    model = output / 'locked-model.pt'
    panels, _ = fit_predict(data, bank, physical, data.train, data.val, device, model)
    anchor = open_ledger(baseline.ANCHOR, data)
    proposal = anchor.copy()
    for i, item in enumerate(signed['chosen']):
        weight = item['strength']
        if weight:
            predicted = panels[item['arm']][..., i]
            proposal[..., i] = ((1. - weight) * anchor[..., i] + weight * predicted if item['blend'] else
                                common.transfer(anchor[..., i], panels['direct'][..., i], predicted, weight))
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, proposal, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), proposal)
    summary = {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, proposal, data.val),
               'paired': paired(data, anchor, proposal), 'lock_sha256': sha256(lock), 'checkpoint_sha256': sha256(model),
               'ledger_sha256': sha256(ledger), 'test_evaluations': 0}
    atomic_json(result, summary)
    print(f"Locked development score: {summary['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
