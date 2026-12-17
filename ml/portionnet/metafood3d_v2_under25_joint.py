"""Couple kcal/g and g/mL at the individual training-object level."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import read_json, seed_everything, sha256
from .metafood3d_v2_under25 import ASSETS, OUTPUT, PREPARED, SCREEN_SEED, Study, read_ledger
from .metafood3d_v2_under25_priors import median, peer_similarity
from .metafood3d_v2_under25_scale import sample_median


def verified_amounts(study, stage, name):
    folder = study.root / stage
    record = read_json(folder / 'results.json')
    ledger = folder / f'{name}-validation.csv'
    if record['seed'] != SCREEN_SEED or sha256(ledger) != record['validation'][name]['prediction_sha256']:
        raise ValueError(f'{stage}/{name} does not match the seed-7 study.')
    with ledger.open(encoding='utf-8', newline='') as stream:
        return study.tensor(read_ledger(stream, study.data)), sha256(ledger)


@torch.inference_mode()
def replay_probabilities(study, assets, checkpoint, counts):
    saved = torch.load(checkpoint, weights_only=True, map_location=study.device)
    if saved['seed'] != SCREEN_SEED or saved['mode'] != 'with_cafsd':
        raise ValueError('The transfer checkpoint has changed.')
    values = study.tensor(np.load(assets / 'imagenet-crop.npy', allow_pickle=False)[study.data.val])
    values = ((values - saved['in_domain_center']) / saved['in_domain_scale']).clamp(-6., 6.)
    model = nn.Sequential(nn.Linear(values.shape[-1], 192), nn.LayerNorm(192), nn.GELU(),
                          nn.Dropout(.22), nn.Linear(192, len(study.data.labels))).to(study.device).eval()
    model.load_state_dict(saved['head'])
    supplement = (model(values).masked_fill(counts == 0, float('-inf')) / 1.2).softmax(-1)
    logits = study.tensor(study.logits[study.data.val]).masked_fill(counts == 0, float('-inf'))
    return .65 * (logits / .75).softmax(-1) + .35 * supplement


def posterior_interval(weights, training_log_density):
    ordered = torch.argsort(training_log_density)
    cumulative = weights[..., ordered].cumsum(-1)
    total = cumulative[..., -1:]
    limits = []
    for quantile in (.25, .75):
        index = (cumulative < quantile * total).sum(-1).clamp_max(len(ordered) - 1)
        limits.append(training_log_density[ordered[index]])
    return limits[1] - limits[0]


def run(args):
    study = Study.load(args.prepared, args.output)
    seed_everything(SCREEN_SEED)
    data = study.data
    v_true, e_true = study.tensor(data.targets[data.train]).unbind(-1)
    w_true = study.tensor(study.labels_g[data.train])
    categories = torch.as_tensor(data.classes[data.train], device=study.device)
    counts = torch.bincount(categories, minlength=len(data.labels))
    checkpoint = args.output / 'transfer/with_cafsd.pt'
    p = replay_probabilities(study, args.assets, checkpoint, counts)
    weights = p[..., categories] / counts[categories]
    texture = peer_similarity(study, args.assets)
    regional_weights = (weights.clamp_min(1e-12).log() + 3 * texture).softmax(-1)

    base_v, base_e = study.tensor(study.baseline).unbind(-1)
    base_w = study.tensor(study.mass[data.val])
    density, bulk = e_true / w_true, w_true / v_true
    transfer, transferred_sha = verified_amounts(study, 'transfer', 'with_cafsd')
    tta, same_image_sha = verified_amounts(study, 'transforms', 'all_same_image')
    candidates = {}

    def save(key, vol, kcal, weight):
        candidates[key] = torch.stack((vol, kcal), -1).cpu().numpy(), weight.cpu().numpy()

    from_volume = (base_v[..., None] * bulk * base_w[..., None]).sqrt()
    peer_kcal = from_volume * density
    median_bulk = median(weights, bulk)
    transferred_mass = (base_v * median_bulk * base_w).sqrt()
    roundtrip = .5 * base_e + .5 * transferred_mass * median(weights, density)
    if not torch.allclose(roundtrip, transfer[..., 1], rtol=2e-6, atol=.001):
        raise ValueError('The transfer posterior does not replay its reported kcal predictions.')
    save('transfer_energy_with_tta_volume', tta[..., 0], transfer[..., 1], transferred_mass)
    stats = {}
    for name, weight in (('joint_class', weights), ('joint_visual_class', regional_weights)):
        mass_after = sample_median(weight, from_volume)
        volume_after = .75 * base_v + .25 * sample_median(weight, base_w[..., None] / bulk)
        caloric = sample_median(weight, peer_kcal)
        narrow = posterior_interval(weight, density.clamp_min(.003).log())
        factor = .25 + .50 / (1 + narrow)
        blended = .5 * (base_e + caloric)
        save(name + '_fixed', volume_after, blended, mass_after)
        save(name + '_adaptive', volume_after, (1 - factor) * base_e + factor * caloric, mass_after)
        save(name + '_tta_volume', tta[..., 0], blended, mass_after)
        stats[name] = {'mean_log_density_interquartile_range': float(narrow.mean()),
                       'mean_adaptive_blend': float(factor.mean())}
    study.write_stage('joint', candidates, {'source_sha256': sha256(Path(__file__)),
                      'category_transfer_checkpoint_sha256': sha256(checkpoint),
                      'ttavolume_ledger_sha256': same_image_sha, 'transfer_ledger_sha256': transferred_sha,
                      'controlled_transfer_replay_max_kcal_error': float((roundtrip - transfer[..., 1]).abs().max()),
                      'construction': 'Each peer supplies matched kcal/g and g/mL. Aggregate candidate energies afterward.',
                      'adaptive_weight': '0.25 + 0.50/(1+posterior IQR in log kcal/g)',
                      'appearance_weight': 3., 'statistics': stats, 'inference': 'Single RGB'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    run(parser.parse_args())
