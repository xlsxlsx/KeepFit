"""Continue the MoGe-3 crop head using an explicit large-portion sampling contrast."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .dinov2_rgb import load_encoder
from .metafood3d_v2_break25 import GATE, PROFILES, SingleViewRegressor, model_inputs, view_ids
from .metafood3d_v2_break25_dino_tune import GeometryDino, evaluate, geometry, objective
from .metafood3d_v2_break25_moge_deep_review import SOURCES
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_break25_seeds import ASSETS, DINO_CACHE, WEIGHTS
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'metafood3d-v2-break25-moge-tail-v1'
REF = ROOT / 'metafood3d-v2-seed7-area-shape-slopes-v1/shape-conditioned.csv'
EPOCHS = 11
SEED = 7
ARMS = ('uniform', 'within-class-tail')


def batch_schedule(fit, probability, generator):
    chosen = fit[torch.multinomial(probability, len(fit), replacement=True, generator=generator)]
    for objects in chosen.split(16):
        order = torch.rand((len(objects), VIEWS), generator=generator, device=fit.device).argsort(1)[:, :3]
        yield (objects[:, None] * VIEWS + order).flatten()


def load_initial(data, fit, device):
    run, geo_dir = SOURCES['v3']
    checkpoint = run / 'best.pt'
    selected = read_json(run / 'best.json')
    config = read_json(run / 'protocol.json')
    feature_path = geo_dir / 'moge-features.npy'
    joint_hashes = (sha256(checkpoint), sha256(feature_path), sha256(DINO_CACHE), sha256(WEIGHTS))
    if (config['dataset'] != data.fingerprint or config['seed'] != SEED or config['inference_images'] != 1
            or joint_hashes != (selected['sha256'], config['moge_features_sha256'], config['features_sha256'], config['encoder_weights_sha256'])):
        raise ValueError('Original MoGe-3 crop model changed.')
    geo = np.load(feature_path, allow_pickle=False).reshape(len(data.objects), VIEWS, -1)
    outline = np.concatenate((foreground_cache(data, OLD), np.load(PROFILES, allow_pickle=False), geo), 2)
    shape = torch.as_tensor(outline, device=device).flatten(0, 1)
    with np.load(DINO_CACHE, allow_pickle=False) as f:
        full = torch.as_tensor(f['full'], device=device)
    texture = torch.as_tensor(np.load(ASSETS / 'spatial-texture.npy', allow_pickle=False), device=device).flatten(0, 1)
    fixed = model_inputs({'full': full, 'texture': texture}, view_ids(fit))
    crops = torch.as_tensor(np.load(ASSETS / 'native-crops.npy', mmap_mode='c', allow_pickle=False), device=device)
    state = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)['model']
    head = SingleViewRegressor({'crop': 768, 'parts': 768, 'full': 768, 'texture': texture.shape[1]},
                               state['regressor.shape_mean'], state['regressor.shape_std'], state['regressor.priors'])
    encoder, _ = load_encoder(WEIGHTS, SEED)
    model = GeometryDino(encoder, head, crops, fixed['full'], fixed['texture'], shape,
                         config['trainable_dino_blocks'], state['mean_extent']).to(device)
    model.load_state_dict(state)
    return model, joint_hashes


def train(data, fit, dev, target, labels, extents, arm, probability, reference):
    seed_everything(SEED)
    model, sources = load_initial(data, fit, fit.device)
    model.network.requires_grad_(False)
    model.network.blocks[-2:].requires_grad_(True)
    model.network.norm.requires_grad_(True)
    auxiliary = [p for name, p in model.named_parameters() if not name.startswith('network.')]
    encoder = [p for p in model.network.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{'params': auxiliary, 'lr': 1.e-4}, {'params': encoder, 'lr': 5.e-6}], weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=1.e-6)
    baseline = evaluate(model, view_ids(dev), len(dev))['factor']
    means = target[fit].mean(0)
    generator = torch.Generator(device=fit.device).manual_seed(SEED)
    folder = OUTPUT / arm
    folder.mkdir(parents=True, exist_ok=True)
    config = {'seed': SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
              'source_sha256': sha256(Path(__file__)), 'epochs': EPOCHS, 'arm': arm, 'reference_sha256': sha256(REF),
              'input_sha256': list(sources), 'training_sampling_weights': probability.cpu().tolist(),
              'reported_weight': .25, 'train_objects': len(fit), 'dev_objects': len(dev)}
    atomic_json(folder / 'protocol.json', config)
    history = []
    champion = float('inf')
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.
        for views in batch_schedule(fit, probability, generator):
            which = views // VIEWS
            loss = objective(*model(views), target[which], labels[which], extents[which], means, .35, 3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_((*auxiliary, *encoder), 3., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(views)
        schedule.step()
        raw = evaluate(model, view_ids(dev), len(dev))['factor']
        forecast = np.maximum(reference + .25 * (raw - baseline), 0.)
        measured = metrics(data, forecast, data.val)
        score = measured['selection_score']
        record = {'epoch': epoch, 'metrics': measured, 'train_loss': total / (len(fit) * 3)}
        history.append(record)
        if score < champion:
            champion = score
            checkpoint, ledger = folder / 'best.pt', folder / 'best-predictions.csv'
            atomic_checkpoint(checkpoint, {'model': model.state_dict(), 'record': record, 'protocol': config})
            save_predictions(ledger, data, forecast, data.val)
            atomic_json(folder / 'best.json', {**record, 'checkpoint_sha256': sha256(checkpoint), 'ledger_sha256': sha256(ledger),
                        'paired_vs_reference': paired(data, reference, forecast)})
        atomic_json(folder / 'history.json', history)
        print(f'{arm} e{epoch}/{EPOCHS} {score:.6%} best={champion:.6%}', flush=True)
        if champion <= GATE:
            break
    return champion


def run():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    data = Development.load(PREPARED)
    device = torch.device('cuda')
    fit, dev = (torch.as_tensor(split, device=device) for split in (data.train, data.val))
    target = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    classes = torch.as_tensor(data.classes, device=device)
    extents, _ = geometry(data, device)
    anchor = read_json(REF.parent / 'results.json')
    if anchor['ledger_sha256'] != sha256(REF):
        raise ValueError('Current shape-conditioned geometry reference changed.')
    reference = open_ledger(REF, data)
    ratios = torch.ones((len(data.objects), 2), device=device)
    for label in classes[fit].unique():
        ids = fit[classes[fit] == label]
        ratios[ids] = target[ids, :2] / target[ids, :2].median(0).values.clamp_min(1.)
    balanced = 1. + .55 * (ratios[fit].amax(1) - 1.).clamp(0., 2.5).sqrt()
    for name, probability in zip(ARMS, (torch.ones_like(balanced), balanced), strict=True):
        if train(data, fit, dev, target, classes, extents, name, probability, reference) <= GATE:
            break


if __name__ == '__main__':
    run()
