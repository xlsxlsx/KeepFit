"""Replay the original texture, scale, and full-fine-tune predictions from one RGB."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_mesh_scale_data import OUTPUT as HOLDOUT_SOURCE, archive_weights, partition, verify_archive
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under25_transforms import spatial
from .metafood3d_v2_under30 import Development, OUTPUT as ORIGINAL, VIEWS, foreground_cache, foreground_features
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import CropEncoder
from .metafood3d_v2_under30_rebalance import crop_embeddings
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS, native_crop
from .metafood3d_v2_under30_spatial import SAM_ASSETS, dependencies
from .metafood3d_v2_under30_tasks import open_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-volume-fusion-v1')
CACHE = Path('.cache/metafood3d-v2-volume-fusion-v1')
INCUMBENT = Path('research/portionnet/metafood3d-v2-calibration-v1')
EXPERTS = ('texture_pooling', 'deeper_scale_head', 'spatial_crop_full_tune')
MEAN_RECIPE = 'average_volume_full_energy'


def sources():
    root = ORIGINAL / 'runs'
    names = (*EXPERTS, 'spatial_crop_deeper')
    heads = {name: root / name / 'best.pt' for name in names}
    weights = {name: WEIGHTS / Path(recipe.url).name for name, recipe in BACKBONES.items()}
    projects = {name: ORIGINAL / f'{name}-projection.pt' for name in ('spatial', 'texture_pooling')}
    sums = {name: sha256(p) for name, p in heads.items()}
    published = read_json(ORIGINAL / 'components-results.json')['source_weights']
    if any(sums[k] != v for k, v in published.items()):
        raise ValueError('An original expert checkpoint changed')
    if sums['spatial_crop_deeper'] != read_json(heads['deeper_scale_head'].with_name('config.json'))['parent_sha256']:
        raise ValueError('The tuned scale RGB encoder changed')
    provenance = {'heads': sums, 'projections': {name: sha256(p) for name, p in projects.items()},
                  'initial_backbones': {name: sha256(p) for name, p in weights.items()},
                  'sam2': sha256(SAM_ASSETS / 'sam2.1_hiera_tiny.pt')}
    if provenance['sam2'] != read_json(SAM_ASSETS / 'sources.json')['checkpoint_sha256']:
        raise ValueError('Expected the original SAM2.1 encoder')
    return heads, projects, weights, provenance


def head_from_state(state, device):
    model = PortionExperts(state['shape_mean'], state['shape_std'], state['prior'], 0.).to(device).eval()
    model.load_state_dict(state)
    return model


def head_state(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)['head']


def project(pooled, state):
    return ((pooled - state['mean']) / state['std']) @ state['basis']


@torch.no_grad()
def inference_pair(embeddings, outline, state, device):
    model = head_from_state(state, device)
    outputs, entropy = [], []
    for rgb, geometry in zip(embeddings.split(96), outline.split(96), strict=True):
        logits, values = model(rgb, geometry)
        log_p = logits.log_softmax(-1)
        entropy.append(-(log_p.exp() * log_p).sum(-1))
        outputs.append(values[:, 0].exp())
    return torch.cat(outputs), torch.cat(entropy)


def read_split(data):
    index = read_json(data.root / 'dataset.json')
    archive_path = verify_archive(index)
    with ZipFile(archive_path) as archive:
        weight = archive_weights(archive, index)
    split = partition(index, weight)
    if split != read_json(HOLDOUT_SOURCE / 'locked-split.json'):
        raise ValueError('The previous large-specimen benchmark identities changed')
    for field, local in (('train', data.train), ('development', data.val)):
        if [index['objects'][i]['object_id'] for i in split[field]] != [data.objects[i]['object_id'] for i in local]:
            raise ValueError('Local RGB object order changed')
    return index, archive_path, split, weight


def development_data(data, assets, cache, device):
    heads, projects, _, pins = sources()
    assets_names = ('native-crops.npy', 'imagenet-crop.npy', 'imagenet-full.npy', 'sam-crop.npy', 'spatial-texture.npy')
    evidence = {'dataset_sha': data.fingerprint, 'checkpoints': pins,
                'input_assets': {name: sha256(assets / name) for name in assets_names},
                'frozen_amounts_sha256': sha256(INCUMBENT / 'incumbent.npz'),
                'source_sha256': sha256(Path(__file__))}
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / 'original-experts.npz'
    tag = path.with_suffix('.json')
    if path.exists() and tag.exists():
        stamp = read_json(tag)
        if stamp['evidence'] == evidence and stamp['cache_sha256'] == sha256(path):
            return path, stamp
    shape = torch.as_tensor(foreground_cache(data, ORIGINAL), device=device).flatten(0, 1)
    projected = torch.load(projects['texture_pooling'], map_location=device, weights_only=True)
    fat = torch.as_tensor(np.load(assets / 'spatial-texture.npy', allow_pickle=False), device=device).flatten(0, 1)
    cut = torch.as_tensor(np.load(assets / 'imagenet-crop.npy', allow_pickle=False), device=device).flatten(0, 1)
    full = torch.as_tensor(np.load(assets / 'imagenet-full.npy', allow_pickle=False), device=device).flatten(0, 1)
    texture = unit_chunks(torch.cat((cut[:, :768], project(fat, projected), full), dim=-1))
    del fat, cut
    scale_state = torch.load(heads['spatial_crop_deeper'], map_location='cpu', weights_only=True, mmap=True)['encoder']
    crop, raw = crop_embeddings(SimpleNamespace(assets=assets), data, device, projects['spatial'], scale_state)
    scale = unit_chunks(torch.cat((crop, raw), dim=-1))
    del crop, raw, scale_state
    v, h = zip(*(inference_pair(u, shape, head_state(heads[name]), device)
                 for u, name in zip((texture, scale), EXPERTS[:2], strict=True)), strict=True)
    original = torch.stack(v, dim=-1).cpu().numpy().reshape(-1, VIEWS, 2)
    entropy = torch.stack(h, dim=-1).cpu().numpy().reshape(-1, VIEWS, 2)
    stamp = read_json(INCUMBENT / 'incumbent.json')
    if stamp['dataset_fingerprint'] != data.fingerprint or stamp['energy_checkpoint_sha256'] != pins['heads'][EXPERTS[2]]:
        raise ValueError('The cached raw energy used a different model')
    with np.load(INCUMBENT / 'incumbent.npz', allow_pickle=False) as old:
        energy = old['amounts'][..., 1].copy()
    finalist = read_json(ORIGINAL / 'finalist-replay.json')
    expected = {}
    for name in (*EXPERTS, MEAN_RECIPE):
        ledger = ORIGINAL / 'runs' / name / 'validation-rgb-predictions.csv'
        if sha256(ledger) != finalist['prediction_files_sha256'][name]:
            raise ValueError(f'Original predictions changed for {name}')
        expected[name] = open_predictions(ledger, data)
    reference = np.stack((expected[EXPERTS[0]][..., 0], expected[EXPERTS[1]][..., 0]), -1)
    differences = np.max(abs(reference - original[data.val]), axis=(0, 1))
    if not np.allclose(reference, original[data.val], atol=.004, rtol=1e-5):
        raise ValueError(f'Checkpoint inference did not reproduce the original volume heads: {differences}')
    if not np.allclose(energy[data.val], expected[EXPERTS[2]][..., 1], atol=.003, rtol=1e-5):
        raise ValueError('Cached full-fine-tune energy did not reproduce the original ledger')
    old_mean = expected[MEAN_RECIPE][..., 0]
    if not np.allclose(reference.mean(-1), old_mean, atol=.004, rtol=1e-5):
        raise ValueError('Historical ensemble does not match the two source heads')
    # Use the original full-precision saved ledger for the fixed evaluation reference.
    original = original.astype(np.float64)
    original[data.val] = reference
    energy = energy.astype(np.float64)
    energy[data.val] = expected[EXPERTS[2]][..., 1]
    temp = path.with_suffix('.temp.npz')
    np.savez(temp, texture=texture.cpu().numpy(), scale=scale.cpu().numpy(), outline=shape.cpu().numpy(),
             volume=original, entropy=entropy, energy=energy)
    temp.replace(path)
    result = {'evidence': evidence, 'cache_sha256': sha256(path), 'reference_ledgers': finalist['prediction_files_sha256'],
              'original_volume_drift_ml': differences.tolist(), 'frames': len(shape)}
    atomic_json(tag, result)
    print(f'Replayed both volume checkpoints over {len(shape)} original RGB frames. Dev max deltas {differences}.', flush=True)
    return path, result


@torch.inference_mode()
def holdout_data(data, index, archive_path, indices, device):
    heads, projects, initial, _ = sources()
    projection = {name: torch.load(path, map_location=device, weights_only=True) for name, path in projects.items()}
    models = {}
    for name, origin in (('scale', 'spatial_crop_deeper'), ('energy', EXPERTS[2])):
        encoder = CropEncoder(initial).to(device).eval()
        encoder.load_state_dict(torch.load(heads[origin], map_location='cpu', weights_only=True, mmap=True)['encoder'])
        models[name] = encoder
    frozen = CropEncoder(initial).to(device).eval()
    energy_head = head_from_state(head_state(heads[EXPERTS[2]]), device)
    _, handle = dependencies()
    sam = handle.model.image_encoder.eval()
    rgb_rows = [index['objects'][i] for i in indices]
    pixels = data.rgb_cache()
    frame_ids = (np.array([row['first_view'] for row in rgb_rows])[:, None] + np.arange(VIEWS)).ravel()
    members = [(m, c) for row in rgb_rows for m, c in zip(row['views'], row['view_crc32'], strict=True)]
    history = {'texture': [], 'scale': [], 'outline': [], 'energy': []}
    with ZipFile(archive_path) as archive, ThreadPoolExecutor(max_workers=6) as pool:
        def decode(item):
            member, crc = item
            if f'{archive.getinfo(member).CRC:08x}' != crc:
                raise ValueError('A held-out RGB render changed')
            with Image.open(BytesIO(archive.read(member))) as img:
                return native_crop(img)
        for start in range(0, len(frame_ids), 48):
            subset = slice(start, start + 48)
            crop = np.stack(list(pool.map(decode, members[subset])))
            raw = pixels[frame_ids[subset]]
            full = frozen(torch.from_numpy(raw).to(device))
            cut = torch.from_numpy(crop).to(device)
            base_crop = frozen(cut)
            sam_global, sam_texture = spatial(sam, crop, device)
            p_global = project(sam_global, projection['spatial'])
            p_texture = project(sam_texture, projection['texture_pooling'])
            appearance = {}
            for name, encoder in models.items():
                refined = encoder(cut)
                residual = .25 * (refined[:, 768:] - base_crop[:, 768:])
                appearance[name] = unit_chunks(torch.cat((refined[:, :768], p_global + residual, full), dim=-1))
            texture = unit_chunks(torch.cat((base_crop[:, :768], p_texture, full), dim=-1))
            outline = torch.as_tensor(np.stack([foreground_features(image) for image in raw]), device=device)
            _, logs = energy_head(appearance['energy'], outline)
            for name, value in (('texture', texture), ('scale', appearance['scale']), ('outline', outline),
                                ('energy', logs[:, 1].exp())):
                history[name].append(value)
    result = {key: torch.cat(values) for key, values in history.items()}
    v, h = zip(*(inference_pair(result[key], result['outline'], head_state(heads[origin]), device)
                 for key, origin in zip(('texture', 'scale'), EXPERTS[:2], strict=True)), strict=True)
    for name, parts in (('volume', v), ('entropy', h)):
        result[name] = torch.stack(parts, -1).reshape(len(indices), VIEWS, 2)
    result['energy'] = result['energy'].reshape(len(indices), VIEWS)
    print(f'Ran the original texture, scale and energy encoders on {len(frame_ids)} held-out single RGB views.', flush=True)
    return {key: value.cpu().numpy() for key, value in result.items()}
