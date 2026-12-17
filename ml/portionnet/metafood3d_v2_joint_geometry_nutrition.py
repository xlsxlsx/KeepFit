"""Train matched end-to-end geometry and nutrition arms from the same seed-7 RGB encoder."""

import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, restore_random_state
from .common import read_json, seed_everything, sha256
from .metafood3d_v2_joint_geometry_nutrition_data import ASSETS, OUTPUT, PARENT, PREPARED, SCALE_STUDY, SCRATCH
from .metafood3d_v2_joint_geometry_nutrition_data import Inputs, checkpoint_backbone, training_tensors
from .metafood3d_v2_joint_geometry_nutrition_model import JointFoodModel, SIZE
from .metafood3d_v2_under25 import GATE, SCREEN_SEED, VIEWS


ARMS = {'stop_gradient': (False, True), 'joint': (True, True), 'joint_no_geometry_loss': (True, False)}
BATCH = 64
EPOCHS = 12
ENCODER_LR, HEAD_LR = .00013, .00070
LOSS_WEIGHTS = {'size': 1., 'energy': .73, 'macro': .24, 'concentration': .17,
                'class': .30, 'box': .35, 'depth': .22, 'kcal_adjustment': .024}
CHECK_FIELDS = ('log_sides', 'depth', 'encoder_stem')


def quantity_loss(predicted, truth, typical, emphasis):
    physical = F.smooth_l1_loss(predicted / typical, truth / typical, beta=.12, reduction='none')
    relative = F.smooth_l1_loss(predicted.log1p(), truth.log1p(), beta=.24, reduction='none')
    return ((.60 * physical + .40 * relative) * emphasis).mean()


def parts(out, truth, labels, dims, depth, support, typical):
    pred = out['totals']
    emphasis = 1. + .22 * (truth[:, 1:2] / 187. - 1.).clamp(0., 2.)
    size = quantity_loss(pred[:, :2], truth[:, :2], typical[:2], emphasis)
    energy = quantity_loss(pred[:, 2:3], truth[:, 2:3], typical[2:3], emphasis)
    macro = quantity_loss(pred[:, 3:], truth[:, 3:], typical[3:], emphasis)
    concentration = F.smooth_l1_loss(out['kcal_per_gram'].log1p(),
                                     (truth[:, 2] / truth[:, 1]).log1p(), beta=.17)
    category = F.cross_entropy(out['logits'], labels, label_smoothing=.05)
    box = F.smooth_l1_loss(out['log_sides'], dims, beta=.22)
    surface = F.smooth_l1_loss(out['depth'], depth, beta=.26, reduction='none')
    dense = (surface * support).sum() / support.sum().clamp_min(1.)
    regularize = out['margins'].square().mean()
    return torch.stack((size, energy, macro, concentration, category, box, dense, regularize))


def gradient_audit(model, out, pieces, coupled):
    target = LOSS_WEIGHTS['energy'] * pieces[1] + LOSS_WEIGHTS['macro'] * pieces[2]
    tensors = (out['log_sides'], out['depth'], model.encoder.conv1.weight)
    derivatives = torch.autograd.grad(target, tensors, allow_unused=True, retain_graph=True)
    norms = dict(zip(CHECK_FIELDS, (0. if d is None else float(d.norm()) for d in derivatives), strict=True))
    if not np.isfinite(list(norms.values())).all() or norms['encoder_stem'] <= 1e-9:
        raise ValueError('Nutrition must update the shared RGB stem')
    if coupled and min(norms['log_sides'], norms['depth']) <= 1e-9:
        raise ValueError('Joint nutrition amount gradients failed to reach size and surface predictions')
    if not coupled and max(norms['log_sides'], norms['depth']) != 0.:
        raise ValueError('The stop-gradient control leaked nutrient amount gradients into geometry')
    return norms


def train_arm(folder, arm, settings, backbone, setup, frames, targets, sequences, device):
    coupled, supervised = ARMS[arm]
    seed_everything(SCREEN_SEED)
    model = JointFoodModel(setup)
    model.encoder.load_state_dict(backbone, strict=True)
    model.to(device=device, memory_format=torch.channels_last)
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    head = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimize = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': ENCODER_LR},
                                  {'params': head, 'lr': HEAD_LR}], weight_decay=.025, fused=device.type == 'cuda')
    steps = math.ceil(len(sequences[0]) / BATCH)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimize, [ENCODER_LR, HEAD_LR], epochs=len(sequences),
                                                    steps_per_epoch=steps, pct_start=.19)
    recipe = {**settings, 'arm': arm, 'nutrient_gradients_into_amount': coupled,
              'supervised_geometric_loss': supervised}
    recipe_hash = fingerprint(recipe)
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / 'final.pt'
    if final.exists():
        existing = torch.load(final, weights_only=True, map_location='cpu', mmap=True)
        if len(existing['history']) != len(sequences) or existing['protocol_sha256'] != recipe_hash:
            raise ValueError('Existing completed fit has a different protocol')
        print(f'{arm}: using the already verified completed checkpoint.', flush=True)
        return {'checkpoint_sha256': sha256(final), 'recipe_sha256': recipe_hash}
    recovery = folder / 'last.pt'
    history = []
    if recovery.exists():
        saved = torch.load(recovery, weights_only=True, map_location='cpu')
        if saved['protocol_sha256'] != recipe_hash:
            raise ValueError(f'Resume protocol changed at {recovery}')
        model.load_state_dict(saved['model'])
        optimize.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['schedule'])
        history = saved['history']
        restore_random_state(saved['random'])
        del saved
        print(f'{arm}: resuming from epoch {len(history)}.', flush=True)
    portions, category, sides, depth, support = targets
    typical = portions.mean(0).clamp_min(.01)
    weights = torch.tensor([LOSS_WEIGHTS[key] if supervised or key not in ('box', 'depth') else 0.
                            for key in LOSS_WEIGHTS], device=device)
    rgb_start = {name: backbone[name] for name, _ in model.encoder.named_parameters()}
    for epoch, order in enumerate(sequences, 1):
        if epoch <= len(history):
            continue
        model.train()
        began = time.perf_counter()
        running = torch.zeros(len(LOSS_WEIGHTS) + 1, device=device)
        audit = None
        for step, ids in enumerate(torch.as_tensor(order, device=device).split(BATCH)):
            obj = ids // VIEWS
            out = model(*(value[ids] for value in frames), couple=coupled)
            losses = parts(out, portions[obj], category[obj], sides[obj], depth[ids], support[ids], typical)
            total = (losses * weights).sum()
            if step == 4 and epoch in (1, len(sequences)):
                audit = gradient_audit(model, out, losses, coupled)
                print(f'{arm} epoch {epoch} nutrient-gradient norms {audit}', flush=True)
            optimize.zero_grad(set_to_none=True)
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimize.step()
            scheduler.step()
            running += torch.cat((total.detach().view(1), losses.detach())) * len(ids)
        averages = (running / len(order)).tolist()
        row = {'epoch': epoch, 'updates': steps, 'elapsed_s': time.perf_counter() - began,
               **dict(zip(('total', *LOSS_WEIGHTS.keys()), averages, strict=True))}
        if audit:
            row['nutrition_gradient_norms'] = audit
        history.append(row)
        atomic_checkpoint(recovery, {'model': model.state_dict(), 'optimizer': optimize.state_dict(),
                                     'schedule': scheduler.state_dict(), 'random': random_state(), 'history': history,
                                     'protocol_sha256': recipe_hash})
        atomic_json(folder / 'history.json', history)
        print(f"{arm} {epoch:02}/{len(sequences)} total={row['total']:.5f}, "
              f"energy={row['energy']:.5f}, macro={row['macro']:.5f}, "
              f"box={row['box']:.5f}, depth={row['depth']:.5f} ({row['elapsed_s']:.1f}s).", flush=True)
    updates = {name: float((parameter.detach().cpu() - rgb_start[name]).norm())
               for name, parameter in model.encoder.named_parameters()}
    if min(updates.values()) <= 0:
        raise ValueError('Expected all RGB encoder parameter tensors to update')
    atomic_checkpoint(final, {'model': model.state_dict(), 'setup': setup, 'history': history, 'encoder_delta_norms': updates,
                              'protocol': recipe, 'protocol_sha256': recipe_hash})
    return {'checkpoint_sha256': sha256(final), 'recipe_sha256': recipe_hash,
            'encoder_parameters': sum(p.numel() for p in model.encoder.parameters()), 'stem_weight_delta_l2': updates['conv1.weight']}


def run(args):
    torch.set_num_threads(5)
    seed_everything(SCREEN_SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.output.mkdir(parents=True, exist_ok=True)
    split_source = args.split_source
    inputs = Inputs(args.prepared, args.assets, split_source)
    backbone, parent = checkpoint_backbone(args.parent)
    frames, targets, setup, evidence = training_tensors(inputs, device, args.depth_root)
    rng = np.random.default_rng(SCREEN_SEED)
    sequences = [rng.permutation(len(frames[0])) for _ in range(args.epochs)]
    protocol = {'seed': SCREEN_SEED, 'candidate_seeds': [SCREEN_SEED], 'dataset_fingerprint': inputs.data.fingerprint,
                'split_source_sha256': sha256(split_source), 'pretrained_parent_sha256': parent,
                'original_rgb_per_prediction': 1, 'resize': SIZE, 'train_objects': len(inputs.data.train),
                'development_objects': len(inputs.data.val), 'locked_large_objects': len(inputs.split['large_holdout']),
                'geometry_used_in_validation_inference': 0, 'epochs': args.epochs, 'batch': BATCH,
                'optimizer': 'AdamW OneCycle', 'lr_encoder': ENCODER_LR, 'lr_heads': HEAD_LR,
                'loss_weights': LOSS_WEIGHTS, 'arms': {arm: list(flags) for arm, flags in ARMS.items()},
                'train_order_sha256': hashlib.sha256(np.stack(sequences).astype('<i8').tobytes()).hexdigest(),
                'gate': GATE, 'training_source_hashes': {path.name: sha256(path)
                          for path in sorted(Path(__file__).parent.glob('metafood3d_v2_joint_geometry_nutrition*.py'))
                          if path.name in ('metafood3d_v2_joint_geometry_nutrition.py',
                                           'metafood3d_v2_joint_geometry_nutrition_data.py',
                                           'metafood3d_v2_joint_geometry_nutrition_model.py')},
                'training_geometry_and_nutrition': evidence}
    protocol_path = args.output / 'protocol.json'
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError('Current setup differs from the existing joint training protocol')
    atomic_json(protocol_path, protocol)
    atomic_json(args.output / 'locked-split.json', inputs.split)
    print(f"Prepared {len(inputs.data.train)} training specimens, {len(frames[0])} RGB views and "
          f"{evidence['labeled_depth_frames']} visible depth maps on {device}.", flush=True)
    records = {}
    for name in ARMS:
        records[name] = train_arm(args.output / name, name, protocol, backbone, setup, frames, targets, sequences, device)
    atomic_json(args.output / 'locked-models.json',
                {'seed': SCREEN_SEED, 'protocol_sha256': sha256(protocol_path), 'arms': records,
                 'large_holdout_inference_during_training': False, 'checkpoint_policy': 'Fixed final epoch in every arm'})
    print('Finished and locked all quantity and nutrition models.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--depth-root', type=Path, default=SCRATCH)
    parser.add_argument('--split-source', type=Path, default=SCALE_STUDY / 'locked-split.json')
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error('Train at least two complete matched epochs.')
    run(args)
