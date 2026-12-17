"""Continue seed-7 RGB portion training with matched same-food pairs."""

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, read_json, restore_random_state, random_state
from .common import seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_portion_difference import PARENT, PROJECTION, pair_sampling, training_pairs, validation_summary
from .metafood3d_v2_portion_difference import weight_ledger
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under25 import ASSETS, GATE, OUTPUT as PREVIOUS, PREPARED, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under25_joint import replay_probabilities, verified_amounts
from .metafood3d_v2_under25_priors import median
from .metafood3d_v2_under30 import save_predictions
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import CropEncoder, training_mass
from .metafood3d_v2_under30_refine import feature_inputs
from .metafood3d_v2_validation import bootstrap, independent_metrics, read_ledger
from .metafood3d_v2_under30_rgb import WEIGHTS


OUTPUT = Path('research/portionnet/metafood3d-v2-deep-portion-pairs-v1')
ARMS = {'absolute': (0., 0.), 'weight_log_difference': (.45, 0.), 'joint_portion_difference': (.225, .225)}
EPOCHS = 18
ABSOLUTE_BATCH = 64
PAIR_BATCH = 8
ADAPTER_RANK = 32


def make_plan(objects, pairs, epochs, seed):
    rng = np.random.default_rng(seed)
    frames = (objects[:, None] * VIEWS + np.arange(VIEWS)).ravel()
    steps = (len(frames) + ABSOLUTE_BATCH - 1) // ABSOLUTE_BATCH
    endpoints = np.asarray([(row['low_index'], row['high_index']) for row in pairs], dtype=np.int64)
    probability = pair_sampling(pairs)
    digest = hashlib.sha256()
    plan = []
    for _ in range(epochs):
        absolute = rng.permutation(frames)
        draw = rng.choice(len(pairs), size=(steps, PAIR_BATCH), p=probability)
        # Use matching render indices and independently sampled objects.
        relative = endpoints[draw] * VIEWS + rng.integers(VIEWS, size=(steps, PAIR_BATCH, 1))
        digest.update(absolute.tobytes())
        digest.update(relative.tobytes())
        plan.append((absolute, relative))
    return plan, steps, digest.hexdigest()


def losses(amounts, target, normalizer, portion_cutoff, paired_count, arm):
    log_coefficient, unit_coefficient = ARMS[arm]
    estimated = amounts.log()
    expected = target.log()
    tail_weight = 1 + .35 * ((target[:, 1:2] / portion_cutoff) - 1).clamp(0., 2.)
    physical = F.smooth_l1_loss(amounts / normalizer, target / normalizer, beta=.18, reduction='none')
    log_error = F.smooth_l1_loss(estimated, expected, beta=.25, reduction='none')
    absolute = ((physical + .30 * log_error) * tail_weight).mean()
    first, second = slice(-2 * paired_count, None, 2), slice(-2 * paired_count + 1, None, 2)
    ratio = F.smooth_l1_loss(estimated[second] - estimated[first], expected[second] - expected[first],
                            beta=.25, reduction='none')
    physical_gap = (amounts[second] - amounts[first]) / normalizer
    actual_gap = (target[second] - target[first]) / normalizer
    gap = F.smooth_l1_loss(physical_gap, actual_gap, beta=.22)
    log_delta = ratio[:, 1].mean() if arm == 'weight_log_difference' else ratio.mean()
    return absolute + log_coefficient * log_delta + unit_coefficient * gap, absolute, ratio.mean(0), gap


class LowRankLinear(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.reference = reference
        self.down = nn.Linear(reference.in_features, ADAPTER_RANK, bias=False)
        self.up = nn.Linear(ADAPTER_RANK, reference.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.reference(x) + .5 * self.up(self.down(x))


class PortionContinuation(nn.Module):
    def __init__(self, blocks, norm, head_state):
        super().__init__()
        self.tail = deepcopy(blocks).requires_grad_(False)
        self.norm = deepcopy(norm).requires_grad_(False)
        for block in self.tail:
            for index, layer in enumerate(block.mlp):
                if isinstance(layer, nn.Linear):
                    block.mlp[index] = LowRankLinear(layer)
        self.expert = PortionExperts(head_state['shape_mean'], head_state['shape_std'], head_state['prior'], 0.)
        self.expert.load_state_dict(head_state)
        self.expert.requires_grad_(False)
        self.quantity = nn.Sequential(nn.Linear(290, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(.24),
                                      nn.Linear(160, 80), nn.LayerNorm(80), nn.GELU(), nn.Dropout(.16),
                                      nn.Linear(80, 2))
        nn.init.zeros_(self.quantity[-1].weight)
        nn.init.zeros_(self.quantity[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.expert.eval()
        return self

    def forward(self, tokens, spatial, full, outline, baseline, center, spread):
        with torch.autocast(device_type=tokens.device.type, dtype=torch.bfloat16, enabled=tokens.is_cuda):
            appearance = self.norm(self.tail(tokens))[:, 0]
        visual = unit_chunks(torch.cat((appearance.float(), spatial, full), dim=1))
        features = self.expert
        sem = features.semantic(visual[:, :1280])
        frame = features.full_frame(visual[:, 1280:])
        shape = features.outline((outline - features.shape_mean) / features.shape_std)
        context = ((baseline.log() - center) / spread).clamp(-5., 5.)
        correction = .65 * self.quantity(torch.cat((sem, frame, shape, context), dim=-1)).tanh()
        return correction


@torch.no_grad()
def prepare_backbone(study, assets, checkpoint):
    device = study.device
    data = study.data
    weights = {name: WEIGHTS / Path(backbone.url).name for name, backbone in BACKBONES.items()}
    encoder = CropEncoder(weights).to(device).eval()
    encoder.load_state_dict(checkpoint['encoder'])
    prefix = encoder.vit.encoder.layers[:-2]
    tail = encoder.vit.encoder.layers[-2:]
    norm = encoder.vit.encoder.ln
    images_path = assets / 'native-crops.npy'
    pixels = np.load(images_path, mmap_mode='r', allow_pickle=False)
    if pixels.shape != (len(data.objects) * VIEWS, 224, 224, 3):
        raise ValueError('The RGB crop layout differs from the original checkpoint.')
    rgb, full = feature_inputs(data, assets, device, PROJECTION)
    # Store the frozen prefix once for all three arms. Each row still represents one original image.
    tokens = torch.empty((len(pixels), 197, 768), device=device)
    spatial = torch.empty((len(pixels), 512), device=device)
    saved_rgb = np.load(assets / 'imagenet-crop.npy', allow_pickle=False).reshape(len(pixels), -1)
    for first in range(0, len(pixels), 64):
        frame = torch.from_numpy(pixels[first:first + 64].copy()).to(device)
        batch = (frame.permute(0, 3, 1, 2).float() / 255. - encoder.mean) / encoder.spread
        destination = slice(first, first + len(batch))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            v = encoder.vit
            x = torch.cat((v.class_token.expand(len(batch), -1, -1), v._process_input(batch)), 1)
            frozen = prefix(v.encoder.dropout(x + v.encoder.pos_embedding))
            tokens[destination].copy_(frozen)
            if first == 0:
                direct = v(batch)
                reconstructed = norm(tail(tokens[destination]))[:, 0]
                error = (direct - reconstructed).float().abs().max().item()
                if not torch.allclose(direct, reconstructed, rtol=2e-5, atol=2e-5):
                    raise ValueError(f'Cached ViT split failed checkpoint replay, max difference {error:.6f}.')
                print(f'Frozen-prefix reconstruction max error {error:.6f}.', flush=True)
            convolved = encoder.resnet(batch).float()
        original = study.tensor(saved_rgb[destination, 768:])
        spatial[destination] = rgb[destination, 768:] + .25 * (convolved - original)
        if (first % 2048 == 0) or (first + len(batch) == len(pixels)):
            print(f'Checkpoint prefix cached for {first + len(batch)}/{len(pixels)} RGB frames.', flush=True)
    outlines = study.tensor(study.outline).flatten(0, 1)
    baseline = study.tensor(np.stack((study.anchors[..., 0], study.mass), axis=-1))
    data_shape = baseline[data.train].log().flatten(0, 1)
    center = data_shape.mean(0)
    spread = data_shape.std(0, unbiased=False).clamp_min(.05)
    return (tokens, spatial, full, outlines, baseline.flatten(0, 1)), (center, spread), tail.cpu(), norm.cpu()


def trainable_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.named_parameters() if value.requires_grad}


def restore_trainable(model, values):
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if parameters.keys() != values.keys():
        raise ValueError('Checkpoint adapter layout differs.')
    with torch.no_grad():
        for name, param in parameters.items():
            param.copy_(values[name])


def train_one(study, folder, tensors, normalization, network, plan, steps, config, mass, cutoff):
    device = study.device
    data = study.data
    arm = config['arm']
    folder.mkdir(parents=True, exist_ok=True)
    seed_everything(config['seed'])
    model = PortionContinuation(*network).to(device)
    anchor = tensors[-1]
    target = study.tensor(np.column_stack((data.targets[:, 0], mass)))
    normalizer = target[data.train].mean(0)
    adaptations = [p for p in model.tail.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{'params': adaptations, 'lr': .00022},
                                   {'params': model.quantity.parameters(), 'lr': .00048}], weight_decay=.035)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [.00022, .00048], epochs=len(plan),
                                                   steps_per_epoch=steps, pct_start=.16)
    path = folder / 'last.pt'
    history, completed = [], 0
    stamp = fingerprint(config)
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location='cpu')
        if saved['fingerprint'] != stamp:
            raise ValueError(f'Cannot resume with a changed training recipe at {folder}.')
        restore_trainable(model, saved['weights'])
        optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        restore_random_state(saved['random'])
        history, completed = saved['history'], saved['epoch']
        print(f'{arm}: resuming from epoch {completed}.', flush=True)
    atomic_json(folder / 'config.json', {**config, 'trainable_parameter_count': sum(
        p.numel() for p in model.parameters() if p.requires_grad)})
    for epoch, (absolute, pairs) in enumerate(plan, 1):
        if epoch <= completed:
            continue
        started = time.perf_counter()
        model.train()
        totals = torch.zeros(5, device=device)
        for step, start in enumerate(range(0, len(absolute), ABSOLUTE_BATCH)):
            frame = np.concatenate((absolute[start:start + ABSOLUTE_BATCH], pairs[step].ravel()))
            ids = torch.from_numpy(frame).to(device)
            delta = model(*(t[ids] for t in tensors), *normalization)
            prediction = anchor[ids] * delta.exp()
            joint, physical, ratios, gap = losses(prediction, target[ids // VIEWS], normalizer,
                                                   cutoff, PAIR_BATCH, arm)
            loss = joint + .065 * delta.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                     3., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            totals += torch.stack((loss.detach(), physical.detach(), *ratios.detach(), gap.detach()))
        metrics = (totals / steps).tolist()
        seconds = time.perf_counter() - started
        history.append(dict(zip(('total', 'absolute', 'volume_log_gap', 'weight_log_gap', 'physical_gap'),
                                metrics, strict=True)) | {'epoch': epoch, 'seconds': seconds})
        atomic_checkpoint(path, {'fingerprint': stamp, 'epoch': epoch, 'weights': trainable_state(model),
                                 'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
                                 'random': random_state(), 'history': history})
        print(f'{arm} {epoch}/{len(plan)}: absolute {metrics[1]:.5f}, volume gap {metrics[2]:.5f}, '
              f'weight gap {metrics[3]:.5f}, {seconds:.1f}s.', flush=True)
    final = folder / 'final.pt'
    atomic_checkpoint(final, {'weights': trainable_state(model), 'normalization': [s.cpu() for s in normalization],
                              'config': config, 'history': history})
    atomic_json(folder / 'history.json', history)
    return final


@torch.no_grad()
def replay_checkpoint(study, checkpoint, tensors, network):
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    model = PortionContinuation(*network).to(study.device).eval()
    restore_trainable(model, saved['weights'])
    normalization = [s.to(study.device) for s in saved['normalization']]
    frames = (study.data.val[:, None] * VIEWS + np.arange(VIEWS)).ravel()
    result = []
    for start in range(0, len(frames), 64):
        ids = torch.from_numpy(frames[start:start + 64]).to(study.device)
        result.append(model(*(feature[ids] for feature in tensors), *normalization).cpu().numpy())
    return np.concatenate(result).reshape(len(study.data.val), VIEWS, 2)


def references(study, assets, preceding):
    data = study.data
    train_class = torch.as_tensor(data.classes[data.train], device=study.device)
    count = torch.bincount(train_class, minlength=len(data.labels))
    parent = preceding / 'transfer/with_cafsd.pt'
    probabilities = replay_probabilities(study, assets, parent, count)
    groups = probabilities[..., train_class] / count[train_class]
    volume, density_goal = study.tensor(data.targets[data.train]).unbind(-1)
    grams = study.tensor(study.labels_g[data.train])
    rho = median(groups, grams / volume)
    d = median(groups, density_goal / grams)
    v, e = study.tensor(study.baseline).unbind(-1)
    w = study.tensor(study.mass[data.val])
    transferred_mass = (v * rho * w).sqrt()
    transferred_energy, recorded = verified_amounts(replace(study, root=preceding), 'transfer', 'with_cafsd')
    if not torch.allclose(.5 * (e + transferred_mass * d), transferred_energy[..., 1], atol=.001, rtol=3e-6):
        raise ValueError('CAFSD energy prediction does not replay on the original single image.')
    raw_energy = study.baseline[..., 1] * .5
    added_energy = transferred_energy[..., 1].cpu().numpy().astype(np.float64) - raw_energy
    signature = {'cafsd_checkpoint_sha256': sha256(parent), 'cafsd_prediction_sha256': recorded}
    return (study.baseline[..., 0], study.mass[data.val], raw_energy, added_energy,
            transferred_mass.cpu().numpy().astype(np.float64)), signature


def write_evaluation(study, out, correction, recorded, mass, cutoff):
    data = study.data
    v0, w0, e0, e1, mix_w = recorded
    v_scale, mass_scale = np.moveaxis(np.exp(correction.astype(np.float64)), -1, 0)
    mix_scale = np.sqrt(v_scale * mass_scale)
    grams = w0 * mass_scale
    prediction = np.stack((v0 * v_scale, e0 * mass_scale + e1 * mix_scale), -1)
    result = validation_summary(data, prediction, grams, mass, cutoff)
    big = mass[data.val] >= cutoff
    out_of_range = np.asarray([data.targets[i, 0] > data.targets[data.train[data.classes[data.train] == data.classes[i]], 0].max()
                               for i in data.val])
    err = np.abs(prediction - data.targets[data.val, None, :]).mean(1)
    result.update({'large_portion_volume_mae_ml': float(err[big, 0].mean()),
                   'large_portion_mean_volume_bias_ml': float((prediction[big, :, 0] - data.targets[data.val[big], None, 0]).mean()),
                   'large_portion_mean_weight_bias_g': float((grams[big] - mass[data.val[big], None]).mean()),
                   'larger_than_training_class_objects': int(out_of_range.sum()),
                   'larger_than_training_class_volume_mae_ml': float(err[out_of_range, 0].mean()),
                   'cafsd_blended_mass_mae_g': float(np.abs(mix_scale * mix_w - mass[data.val, None]).mean())})
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / 'validation-rgb-predictions.csv'
    save_predictions(ledger, data, prediction, data.val)
    weight_ledger(out / 'validation-weight-predictions.csv', data, grams, mass)
    with ledger.open(encoding='utf-8', newline='') as stream:
        replayed = read_ledger(stream, data)
    replay, replay_error = independent_metrics(data, replayed)
    if any(abs(replay[k] - result[k]) > 1e-8 for k in replay):
        raise ValueError(f'Independent prediction replay differs in {out}.')
    result['prediction_sha256'] = sha256(ledger)
    result['weight_predictions_sha256'] = sha256(out / 'validation-weight-predictions.csv')
    print(f"{out.name}: score {result['selection_score']:.6f}, "
          f"V {result['volume_mae_ml']:.2f}, W {result['weight_mae_g']:.2f}, E {result['energy_mae_kcal']:.2f}.", flush=True)
    return result, replay_error


def run(args):
    study = Study.load(args.prepared, args.output)
    seed_everything(SCREEN_SEED)
    if study.device.type != 'cuda':
        raise RuntimeError('CUDA is required for this full cached-token training run.')
    data = study.data
    pairs, groups, cutoff = training_pairs(data, study.labels_g)
    plan, steps, plan_hash = make_plan(data.train, pairs, args.epochs, SCREEN_SEED)
    previous = read_json(args.preceding / 'verified-gate.json')
    anchor_hash = sha256(PARENT)
    source = read_json(PARENT.with_name('summary.json'))
    if anchor_hash != source['best_checkpoint_sha256']:
        raise ValueError('The seed-7 full crop tuning checkpoint changed.')
    original, reference_sha = references(study, args.assets, args.preceding)
    pair_rows = [{**r, 'low_volume_ml': float(data.targets[r['low_index'], 0]),
                  'high_volume_ml': float(data.targets[r['high_index'], 0])} for r in pairs]
    save_csv(args.output / 'training-pairs.csv', pair_rows)
    config = {'seed': SCREEN_SEED, 'threshold': GATE, 'dataset_fingerprint': data.fingerprint, 'epochs': args.epochs,
              'training_objects': len(data.train), 'development_objects': len(data.val), 'views_per_object': VIEWS,
              'target_heads': ['volume_ml', 'weight_g'], 'absolute_batch': ABSOLUTE_BATCH, 'pair_batch': PAIR_BATCH,
              'adapter_rank': ADAPTER_RANK, 'pair_table_sha256': sha256(args.output / 'training-pairs.csv'),
              'matched_pair_count': len(pairs), 'matched_category_count': len({r['class_name'] for r in pairs}),
              'crossing_pair_count': sum(r['crosses_large_portion_cutoff'] for r in pairs),
              'different_volume_weight_order': sum(r['high_volume_ml'] <= r['low_volume_ml'] for r in pair_rows),
              'fndds_food_group_count': len(groups), 'large_portion_cutoff_g': cutoff,
              'paired_view_policy': 'Same render index within pair; every image individually encoded',
              'plan_sha256': plan_hash, 'steps_per_epoch': steps, 'losses': ARMS,
              'previous_best_score': previous['best']['selection_score'], 'parent_sha256': anchor_hash,
              'native_crops_sha256': sha256(args.assets / 'native-crops.npy'), 'projection_sha256': sha256(PROJECTION),
              'source_sha256': sha256(Path(__file__)), 'references': reference_sha,
              'selection_epoch': 'Predefined final epoch for each arm', 'test_inputs': 'One original RGB image'}
    atomic_json(args.output / 'protocol.json', config)
    print(f"Seed {SCREEN_SEED}, {len(pairs)} same-food pairs, {steps} matched updates per epoch, {args.epochs} epochs.",
          flush=True)
    state = torch.load(PARENT, weights_only=True, map_location='cpu')
    tensors, normalizer, blocks, norm = prepare_backbone(study, args.assets, state)
    network = blocks, norm, state['head']
    del state
    checkpoints = {}
    for arm in args.arms:
        checkpoints[arm] = train_one(study, args.output / arm, tensors, normalizer, network, plan, steps,
                                      {**config, 'arm': arm}, study.labels_g, cutoff)
    # Development labels are read only for the fixed-epoch comparison.
    mass = study.labels_g.copy()
    mass[data.val] = training_mass(replace(data, train=data.val))[data.val]
    results, errors = {}, {}
    for arm in ('same_image_reference', *args.arms):
        delta = np.zeros((len(data.val), VIEWS, 2)) if arm == 'same_image_reference' else replay_checkpoint(
            study, checkpoints[arm], tensors, network)
        results[arm], errors[arm] = write_evaluation(study, args.output / arm, delta, original, mass, cutoff)
        if arm in checkpoints:
            results[arm]['checkpoint_sha256'] = sha256(checkpoints[arm])
    contrasts = {arm: {ref: bootstrap(data, errors[ref], errors[arm]) for ref in ('same_image_reference', 'absolute')}
                 for arm in args.arms if arm != 'absolute' and 'absolute' in args.arms}
    best = min(results, key=lambda arm: results[arm]['selection_score'])
    score = results[best]['selection_score']
    atomic_json(args.output / 'results.json',
                {'seed': SCREEN_SEED, 'validation': results, 'paired_contrasts': contrasts,
                 'best_observed_arm': best, 'best_observed_score': score,
                 'historical_test_inference_runs': 0, 'other_seeds_started': [],
                 'threshold': GATE, 'gate_passed': score <= GATE})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--preceding', type=Path, default=PREVIOUS)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=list(ARMS))
    parsed = parser.parse_args()
    if parsed.epochs < 1 or len(set(parsed.arms)) != len(parsed.arms):
        parser.error('Use a positive epoch count and distinct training arms.')
    run(parsed)
