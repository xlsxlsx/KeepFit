"""Fine-tune the established crop encoder against single-view physical errors."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json
from .common import restore_random_state, seed_everything, sha256
from .metafood3d_v2_break25 import GATE, PROFILES, benchmark, training_batches, view_ids
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_crop_tune import CropWithSpatialContext
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_refine import feature_inputs
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-finetune-v1')
PARENT = OLD / 'runs/spatial_crop_full_tune/best.pt'
REFERENCE = Path('research/portionnet/metafood3d-v2-mesh-scale-v1/single-rgb-predictions.csv')


def reference_predictions(data, arm):
    with REFERENCE.open(encoding='utf-8', newline='') as stream:
        lookup = {(r['object_id'], r['rgb_member']): (float(r['volume_ml']), float(r['energy_kcal']))
                  for r in csv.DictReader(stream) if r['split'] == 'development' and r['arm'] == arm}
    prediction = np.asarray([[lookup[data.objects[i]['object_id'], view] for view in data.objects[i]['views']]
                             for i in data.val])
    if len(lookup) != len(data.val) * VIEWS:
        raise ValueError('Reference ledger covers a different image set.')
    return prediction


class PhysicalCropModel(nn.Module):
    def __init__(self, encoder, head, profiles, profile_mean, profile_std, full, shape):
        super().__init__()
        self.encoder, self.head = encoder, head
        self.register_buffer('profiles', ((profiles - profile_mean) / profile_std).clamp(-8, 8), persistent=False)
        self.register_buffer('full', full, persistent=False)
        self.register_buffer('shape', shape, persistent=False)
        self.adapter = nn.Sequential(nn.Linear(1280, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(.20))
        self.profile = nn.Sequential(nn.Linear(profiles.shape[1], 32), nn.LayerNorm(32), nn.GELU())
        self.update = nn.Sequential(nn.Linear(224, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.20), nn.Linear(96, 3))
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, ids):
        appearance = self.encoder(ids)
        logits, parent = self.head(unit_chunks(torch.cat((appearance, self.full[ids]), 1)), self.shape[ids])
        semantics = self.adapter(appearance)
        update = .8 * self.update(torch.cat((semantics, self.profile(self.profiles[ids])), 1)).tanh()
        volume = parent[:, 0] + update[:, 0]
        energy = parent[:, 1] + update[:, 1]
        density = parent[:, 3] + update[:, 2]
        return logits, torch.stack((volume, energy, parent[:, 2], density, parent[:, 2] + density), 1).clamp(-7, 9.5)


def create_model(data, device, blocks, train_frames):
    if sha256(PARENT) != read_json(PARENT.with_name('summary.json'))['best_checkpoint_sha256']:
        raise ValueError('Crop encoder checkpoint differs from the original run.')
    state = torch.load(PARENT, weights_only=True, map_location='cpu', mmap=True)
    weights = {name: WEIGHTS / Path(weight.url).name for name, weight in BACKBONES.items()}
    spatial, full = feature_inputs(data, ASSETS, device, OLD / 'spatial-projection.pt')
    reference = torch.as_tensor(np.load(ASSETS / 'imagenet-crop.npy', allow_pickle=False), device=device)
    crops = torch.as_tensor(np.load(ASSETS / 'native-crops.npy', mmap_mode='c', allow_pickle=False), device=device)
    encoder = CropWithSpatialContext(weights, crops, spatial[:, 768:], reference.flatten(0, 1)[:, 768:])
    encoder.load_state_dict(state['encoder'])
    encoder.requires_grad_(False)
    encoder.vit.encoder.layers[-blocks:].requires_grad_(True)
    encoder.vit.encoder.ln.requires_grad_(True)
    encoder.resnet.layer4.requires_grad_(True)
    head_state = state['head']
    head = PortionExperts(head_state['shape_mean'], head_state['shape_std'], head_state['prior'], 0.)
    head.load_state_dict(head_state)
    shape = torch.as_tensor(foreground_cache(data, OLD), device=device).flatten(0, 1)
    profiles = torch.as_tensor(np.load(PROFILES, allow_pickle=False), device=device).flatten(0, 1)
    return PhysicalCropModel(encoder, head, profiles, profiles[train_frames].mean(0),
                             profiles[train_frames].std(0).clamp_min(.001), full, shape).to(device)


def loss(logits, log, expected, classes, means, sample_views, physical):
    targets = expected.clamp_min(1e-5).log()
    vd = (log[:, 0].exp() - expected[:, 0]) / means[0]
    ed = (log[:, 1].exp() - expected[:, 1]) / means[1]
    ef = (log[:, 4].exp() - expected[:, 1]) / means[1]
    error = torch.stack((vd, ed, ef), 1)
    raw = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.075)
    weights = log.new_tensor([1.0, 1.0, .75, .85, .8])
    log_truth = torch.cat((targets, targets[:, 1:2] - targets[:, 2:3], targets[:, 1:2]), 1)
    relative = (F.smooth_l1_loss(log, log_truth, beta=.30, reduction='none') * weights).mean()
    grouped = log[:, :3].reshape(-1, sample_views, 3)
    consistency = (grouped - grouped.mean(1, keepdim=True)).square().mean()
    return physical * raw + relative + .25 * F.cross_entropy(logits, classes, label_smoothing=.05) + .12 * consistency


@torch.inference_mode()
def predict(model, ids, length):
    model.eval()
    quantity = torch.cat([model(batch)[1].exp().cpu() for batch in ids.split(48)]).numpy().reshape(length, VIEWS, 5)
    return {'direct': quantity[..., :2], 'factor': quantity[..., (0, 4)],
            'energy_mean': np.stack((quantity[..., 0], .5 * (quantity[..., 1] + quantity[..., 4])), -1)}


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('This encoder fine-tune needs CUDA.')
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    out = args.output / f'{args.arm}-seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    train = torch.as_tensor(data.train, device=device)
    frames = view_ids(torch.as_tensor(data.val, device=device))
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    means = targets[train].mean(0)
    classes = torch.as_tensor(data.classes, device=device)
    previous = reference_predictions(data, 'previous_reference')
    best_history = reference_predictions(data, 'previous_plus_mesh_delta')
    model = create_model(data, device, args.blocks, view_ids(train))
    starting = predict(model, frames, len(data.val))['direct']
    initial = metrics(data, starting, data.val)
    if abs(initial['selection_score'] - read_json(PARENT.with_name('summary.json'))['validation']['selection_score']) > .00009:
        raise ValueError(f'Parent candidate replay differs: {initial}')
    config = {'source_sha256': sha256(Path(__file__)), 'dataset': data.fingerprint, 'seed': args.seed,
              'physical': args.physical, 'epochs': args.epochs, 'blocks': args.blocks, 'sample_views': args.sample_views,
              'parent_sha256': sha256(PARENT), 'profiles_sha256': sha256(PROFILES), 'reference_sha256': sha256(REFERENCE),
              'fit_objects': len(data.train), 'dev_objects': len(data.val), 'images_per_prediction': 1,
              'test_evaluations': 0, 'goal': GATE, 'parent_dev': initial, 'reference_dev': metrics(data, previous, data.val),
              'historical_best_dev': metrics(data, best_history, data.val)}
    trainable = [{'params': [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith('encoder.')],
                  'lr': .00055}, {'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': .000022}]
    opt = torch.optim.AdamW(trainable, weight_decay=.035)
    updates = (len(data.train) + 11) // 12
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, [.00055, .000022], args.epochs * updates, pct_start=.2)
    signature = fingerprint(config)
    last = out / 'last.pt'
    best_path = out / 'best.pt'
    start, best, history = 1, float('inf'), []
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            raise ValueError('Resume requires the same configuration and source.')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        restore_random_state(state['rng'])
        start, best, history = state['epoch'] + 1, state['best'], state['history']
        del state
    atomic_json(out / 'protocol.json', config)
    print(f'Parent replay {initial["selection_score"]:.3%}; training on {len(train)} objects.', flush=True)
    for epoch in range(start, args.epochs + 1):
        begin = time.perf_counter()
        model.train()
        total = 0.
        for ids in training_batches(train, args.sample_views, 12):
            obj = ids // VIEWS
            logits, output = model(ids)
            value = loss(logits, output, targets[obj], classes[obj], means, args.sample_views, args.physical)
            opt.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 3., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            total += value.item() * len(ids)
        prediction = predict(model, frames, len(data.val))
        scores, scored = benchmark(data, prediction, previous)
        for name, value in prediction.items():
            averaged = .5 * (value + best_history)
            scored[f'{name}_mean_with_historical'] = averaged
            scores[f'{name}_mean_with_historical'] = metrics(data, averaged, data.val)
        name = min(scores, key=lambda key: scores[key]['selection_score'])
        score = scores[name]['selection_score']
        history.append({'epoch': epoch, 'loss': total / (len(train) * args.sample_views), 'scores': scores,
                        'winner': name, 'seconds': time.perf_counter() - begin})
        if score < best:
            best = score
            atomic_checkpoint(best_path, {'model': model.state_dict(), 'epoch': epoch, 'config': config, 'scores': scores})
            for key in ('direct', 'factor', 'energy_mean', name):
                save_predictions(out / f'predictions-{key}.csv', data, scored[key], data.val)
            atomic_json(out / 'best.json', {**history[-1], 'gate_passed': score <= GATE, 'sha256': sha256(best_path)})
        atomic_checkpoint(last, {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'schedule': schedule.state_dict(),
                                 'epoch': epoch, 'best': best, 'history': history, 'rng': random_state(), 'signature': signature})
        atomic_json(out / 'history.json', history)
        print(f'{args.arm} e{epoch}/{args.epochs} best={best:.3%} current={score:.3%} '
              f'{name} V={scores[name]["volume_mae_ml"]:.2f} E={scores[name]["energy_mae_kcal"]:.2f} '
              f'elapsed={history[-1]["seconds"]:.1f}s', flush=True)
        if best <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', default='physical-crop')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--epochs', type=int, default=28)
    parser.add_argument('--blocks', type=int, choices=range(1, 13), default=4)
    parser.add_argument('--sample-views', type=int, choices=range(2, 5), default=4)
    parser.add_argument('--physical', type=float, default=1.1)
    run(parser.parse_args())
