"""Teach the existing neural readout the verified geometry response to scale."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25 import training_batches, view_ids
from .metafood3d_v2_break25_dino_tune import evaluate, geometry, objective
from .metafood3d_v2_break25_moge_tail import load_initial
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_moge3_mesh_pairs import OUTPUT as PAIRS
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


ROOT = Path('research/portionnet')
REFERENCE = ROOT / 'metafood3d-v2-seed7-mesh-virtual-v1/locked-virtual-transfer.csv'
OUTPUT = ROOT / 'metafood3d-v2-break25-neural-scale-pairs-v1'
SEED, EPOCHS, AVERAGE_COUNT = 7, 13, 4


def mesh_adjustment(data, device):
    path = PAIRS / 'features.npz'
    stamp = read_json(PAIRS / 'summary.json')
    if (stamp['dataset'] != data.fingerprint or stamp['seed'] != SEED or not stamp['training_only']
            or stamp['archive_sha256'] != sha256(path) or stamp['protocol_sha256'] != sha256(PAIRS / 'protocol.json')):
        raise ValueError('Verified mesh pair feature source changed.')
    with np.load(path, allow_pickle=False) as archive:
        ids, scales, feats = (archive[key] for key in ('object_ids', 'scales', 'features'))
    if not np.isin(ids, data.train).all() or len(ids) != len(np.unique(ids)) or not np.array_equal(ids, stamp['source_identities']):
        raise ValueError('Every shape intervention requires a unique original training parent.')
    middle = np.flatnonzero(scales == 1.)
    variants = np.flatnonzero(scales != 1.)
    if len(middle) != 1 or len(variants) != 2 or not np.isfinite(feats).all():
        raise ValueError('Expected two scale perturbations and the same-angle original.')
    difference = np.median(feats[:, variants] - feats[:, middle], axis=2)
    delta = np.zeros((len(data.objects), len(variants), feats.shape[-1]), np.float32)
    delta[ids] = difference
    available = np.zeros(len(data.objects), dtype=bool)
    available[ids] = True
    return (torch.as_tensor(delta, device=device), torch.as_tensor(available, device=device),
            torch.as_tensor(scales[variants], device=device), stamp['archive_sha256'])


def train(arm, data, fit, dev, truth, labels, extents, delta, available, scales, config):
    seed_everything(SEED)
    model, sources = load_initial(data, fit, fit.device)
    model.network.requires_grad_(False)
    model.network.blocks[-2:].requires_grad_(True)
    model.network.norm.requires_grad_(True)
    heads = [p for name, p in model.named_parameters() if not name.startswith('network.')]
    encoder = [p for p in model.network.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{'params': heads, 'lr': 1.e-4}, {'params': encoder, 'lr': 5.e-6}], weight_decay=.045)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=2.e-6)
    means = truth[fit].mean(0)
    rng = torch.Generator(device=fit.device).manual_seed(SEED)
    components = [p for p in model.parameters() if p.requires_grad]
    averaged = [torch.zeros_like(p) for p in components]
    folder = OUTPUT / arm
    folder.mkdir(parents=True, exist_ok=True)
    contract = {**config, 'arm': arm, 'initial_inputs_sha256': list(sources)}
    atomic_json(folder / 'protocol.json', contract)
    baseline = evaluate(model, view_ids(dev), len(dev))['factor']
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        sums, steps = np.zeros(2), 0
        for ids in training_batches(fit, 3, 16):
            obj = ids // VIEWS
            primary = objective(*model(ids), truth[obj], labels[obj], extents[obj], means, .35, 3)
            # Regular batches contain three views per object; keep this grouping in the paired pass.
            eligible = available[obj[::3]].nonzero().flatten()
            auxiliary = primary.new_zeros(())
            if eligible.numel():
                choose = eligible[:min(6, len(eligible))]
                idx = ids.reshape(-1, 3)[choose].flatten()
                who = idx // VIEWS
                which = torch.randint(len(scales), (len(choose),), device=fit.device, generator=rng).repeat_interleave(3)
                shift = delta[who, which]
                factor = scales[which]
                if arm == 'sham':
                    shift = torch.zeros_like(shift)
                    factor = torch.ones_like(factor)
                saved = model.shape[idx, -shift.shape[1]:].clone()
                model.shape[idx, -shift.shape[1]:] = saved + shift
                response = model(idx)
                model.shape[idx, -shift.shape[1]:] = saved
                label_y = truth[who] * factor[:, None].pow(3)
                label_shape = extents[who] + factor[:, None].log()
                auxiliary = objective(*response, label_y, labels[who], label_shape, means, .35, 3)
            loss = primary + .25 * auxiliary
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(components, 3., error_if_nonfinite=True)
            opt.step()
            sums += np.array([primary.item(), auxiliary.item()])
            steps += 1
        scheduler.step()
        history.append({'epoch': epoch, 'training_losses': (sums / steps).tolist()})
        if epoch > EPOCHS - AVERAGE_COUNT:
            for mean, parameter in zip(averaged, components, strict=True):
                mean.add_(parameter.detach() / AVERAGE_COUNT)
        print(f'Neural scale pairs {arm} {epoch}/{EPOCHS}.', flush=True)
    with torch.no_grad():
        for parameter, mean in zip(components, averaged, strict=True):
            parameter.copy_(mean)
    checkpoint = folder / 'averaged.pt'
    atomic_checkpoint(checkpoint, {'protocol': contract, 'model': model.state_dict()})
    atomic_json(folder / 'history.json', history)
    return evaluate(model, view_ids(dev), len(dev))['factor'], baseline, sha256(checkpoint)


def run():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    data = Development.load(PREPARED)
    device = torch.device('cuda')
    fit, dev = (torch.as_tensor(ids, device=device) for ids in (data.train, data.val))
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    extents, point_hash = geometry(data, device)
    adjustments, has_pair, scales, mesh_pair = mesh_adjustment(data, device)
    marker = read_json(REFERENCE.parent / 'results.json')['candidates']['locked-virtual-transfer']
    anchor_sha = sha256(REFERENCE)
    if marker['ledger_sha256'] != anchor_sha:
        raise ValueError('Grid-scale reference ledger changed.')
    config = {'dataset': data.fingerprint, 'seed': SEED, 'epochs': EPOCHS, 'averaged_epochs': AVERAGE_COUNT,
              'source_sha256': sha256(Path(__file__)), 'pair_feature_sha256': mesh_pair, 'training_geometry_sha256': point_hash,
              'reference_sha256': anchor_sha, 'images_per_prediction': 1, 'test_evaluations': 0,
              'fit_original_objects': len(fit), 'fit_source_pair_objects': int(has_pair.sum()),
              'declared_transfer_weight': .25, 'network_input_changes_only_geometry_during_training': True}
    outcomes, references, certificates = {}, {}, {}
    for arm in ('sham', 'scaled-pairs'):
        outcomes[arm], references[arm], certificates[arm] = train(arm, data, fit, dev, targets, labels, extents, adjustments,
                                                                 has_pair, scales, config)
    if not np.array_equal(references['sham'], references['scaled-pairs']):
        raise ValueError('The two training arms did not start from identical predictions.')
    baseline = open_ledger(REFERENCE, data)
    choices = {'sham-delta': outcomes['sham'] - references['sham'],
               'scaled-delta': outcomes['scaled-pairs'] - references['scaled-pairs'],
               'scaled-over-sham': outcomes['scaled-pairs'] - outcomes['sham']}
    result = {}
    for arm, correction in choices.items():
        forecast = np.maximum(0., baseline + .25 * correction)
        path = OUTPUT / f'{arm}.csv'
        save_predictions(path, data, forecast, data.val)
        score = metrics(data, forecast, data.val)
        result[arm] = {'metrics': score, 'ledger_sha256': sha256(path), 'paired_vs_reference': paired(data, baseline, forecast)}
        print(f'{arm}: {score["selection_score"]:.6%}', flush=True)
    atomic_json(OUTPUT / 'results.json', {**config, 'checkpoints_sha256': certificates, 'candidates': result})


if __name__ == '__main__':
    run()
