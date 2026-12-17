"""Extract matched DINOv2-L embeddings from reviewed fixed-angle training renders."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from . import metafood3d_v2_dino_large as original
from . import metafood3d_v2_moge3_mesh_pairs as source
from . import metafood3d_v2_seed7_mesh_virtual as previous
from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS
from .metafood3d_v2_under30_rgb import ASSETS, native_crop


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-paired-rgb-features-v1')
WEIGHTS = Path('models/portionnet/pretrained/dinov2-large-pytorch_model.bin')
SEED = 7
FEATURES = ('crop', 'full', 'parts')


def features(model, images, group, device, center, spread, precision):
    raw = torch.from_numpy(np.array(images, copy=True)).to(device).permute(0, 3, 1, 2)
    x = ((raw.float() / 255 - center) / spread).to(precision)
    state = model.forward_features(x)
    output = {group: state['x_norm_clstoken'].float().cpu().numpy()}
    if group == 'crop':
        valid = (raw.amax(1, keepdim=True) > 2).float()
        area = F.avg_pool2d(valid, original.PATCH, original.PATCH).flatten(1)
        tokens = state['x_norm_patchtokens'].float()
        output['parts'] = ((tokens * area.unsqueeze(-1)).sum(1) / area.sum(1, keepdim=True).clamp_min(.01)).cpu().numpy()
    return output


def encoder_protocol(data, weights, encoder_source, precision):
    cache = original.OUTPUT / 'dinov2-large-features.npz'
    signed = read_json(cache.with_suffix('.json'))
    spec = signed['inputs']
    source_path = encoder_source / 'moge/model/dinov2/models/vision_transformer.py'
    source_digest = sha256(source_path)
    if (signed['sha256'] != sha256(cache) or spec['dataset'] != data.fingerprint
            or spec['views'] != len(data.objects) * VIEWS or spec['test_views'] != 0
            or spec['inference_images_per_row'] != 1 or spec['official_checkpoint_sha256'] != original.HF_SHA
            or sha256(weights) != original.HF_SHA or spec['precision'] != str(precision)
            or spec['dino_source_sha256'] != source_digest or spec['source'] != sha256(Path(original.__file__))):
        raise ValueError('The synthetic feature encoder must replay the exact official original RGB protocol.')
    return cache, {'original_embeddings_sha256': signed['sha256'], 'original_embeddings_protocol': spec,
                   'checkpoint_sha256': original.HF_SHA, 'dino_source_sha256': source_digest}


def replay_train(data, cache, model, device, center, spread, precision):
    subset = data.train[:2]
    local = (subset[:, None] * VIEWS + np.arange(VIEWS)).ravel()[:32]
    source_rows = data.view_indices[subset].ravel()[:32]
    crops = np.load(ASSETS / 'native-crops.npy', mmap_mode='r', allow_pickle=False)
    full = data.rgb_cache()
    cover = {}
    with np.load(cache, allow_pickle=False) as ref:
        for group, images in (('crop', crops[local]), ('full', full[source_rows])):
            out = features(model, images, group, device, center, spread, precision)
            for key, value in out.items():
                expected = ref[key][local]
                cover[key] = float(np.max(np.abs(value - expected)))
                if cover[key] > 1.e-5:
                    raise ValueError(f'The original training RGB embedding replay differs for {key}: {cover[key]}.')
    return cover


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    seed_everything(SEED)
    device = torch.device('cuda')
    precision = torch.bfloat16
    data = Development.load(PREPARED)
    mesh_ids, _, _, mesh_stamp = previous.load(data, source.OUTPUT)
    items, manifest, origins = source.checked_items(data)
    ids = np.asarray([row[0] for row in items], dtype=np.int64)
    scales = np.asarray(manifest['linear_scales'], dtype=np.float32)
    angles = np.asarray(manifest['angles'], dtype=np.int16)
    if not np.array_equal(ids, mesh_ids) or len(items) != 138 or scales.size != 3 or len(angles) != 8:
        raise ValueError('DINO renders and original MoGe geometry must share the same objects, scales and angles.')
    cache, visual_stamp = encoder_protocol(data, args.weights, args.encoder_source, precision)
    dims = (len(items), len(scales), len(angles), original.DIMENSION)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    spec = {'seed': SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'original_development_images_consumed': 0,
            'test_evaluations': 0, 'training_objects': len(items), 'object_ids': ids.tolist(), 'scales': scales.tolist(),
            'angles_deg': angles.tolist(), 'dtype': str(precision), 'source_sha256': sha256(Path(__file__)),
            'native_crop_source_sha256': sha256(Path(__file__).with_name('metafood3d_v2_under30_rgb.py')),
            'mesh_geometry_sha256': mesh_stamp['archive_sha256'], 'render_sha256': [x[2] for x in items], **origins, **visual_stamp,
            'preprocessing': 'full uses stored 224 RGB; crop applies original bbox, bilinear 224 padding, and DINO patch pooling to those pixels'}
    protocol = output / 'protocol.json'
    if protocol.exists() and read_json(protocol) != spec:
        raise ValueError('Existing render features were created with different provenance.')
    atomic_json(protocol, spec)
    archive = output / 'paired-rgb.npz'
    summary = output / 'summary.json'
    if summary.exists() and archive.exists() and read_json(summary)['sha256'] == sha256(archive):
        return
    model = original.load_model(args.weights, args.encoder_source, device, precision)
    center = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    spread = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    drift = replay_train(data, cache, model, device, center, spread, precision)
    print(f'Original real training image embedding replay {drift}', flush=True)
    state_path = output / 'progress.json'
    done = read_json(state_path)['complete_objects'] if state_path.exists() else 0
    representation = {}
    for key in FEATURES:
        location = output / f'{key}-partial.npy'
        if done and not location.exists():
            raise ValueError('A resume array is missing for already encoded objects.')
        representation[key] = np.lib.format.open_memmap(location, mode='r+' if location.exists() else 'w+',
                                                        dtype=np.float32, shape=dims)
        if representation[key].shape != dims or representation[key].dtype != np.float32:
            raise ValueError('Staged render embeddings have a different shape or dtype.')
    for start in range(done, len(items), 4):
        stop = min(start + 4, len(items))
        rows = []
        for _, path, _ in items[start:stop]:
            with np.load(path, allow_pickle=False) as store:
                images = store['rgb']
            if images.shape != (*dims[1:3], original.SIZE, original.SIZE, 3) or images.dtype != np.uint8:
                raise ValueError('Expected all three same-angle scale RGB groups.')
            rows.append(images.reshape(-1, original.SIZE, original.SIZE, 3))
        full = np.concatenate(rows)
        crop = np.stack([native_crop(Image.fromarray(image)) for image in full])
        collected = {key: [] for key in FEATURES}
        for group, stream in (('crop', crop), ('full', full)):
            for i in range(0, len(stream), args.batch):
                small = features(model, stream[i:i + args.batch], group, device, center, spread, precision)
                for key, value in small.items():
                    collected[key].append(value)
        for key in FEATURES:
            view = np.concatenate(collected[key]).reshape(stop - start, *dims[1:])
            if not np.isfinite(view).all():
                raise ValueError('Nonfinite values in one of the reviewed scale render embeddings.')
            representation[key][start:stop] = view
            representation[key].flush()
        atomic_json(state_path, {'complete_objects': stop})
        if stop % 16 == 0 or stop == len(items):
            print(f'Matched paired-render DINOv2-L {stop}/{len(items)} training objects.', flush=True)
    stage = archive.with_suffix('.tmp.npz')
    np.savez(stage, ids=ids, scales=scales, angles=angles, **representation)
    stage.replace(archive)
    atomic_json(summary, {'protocol_sha256': sha256(protocol), 'sha256': sha256(archive), 'dimensions': list(dims),
                          'real_training_image_replay_max_abs': drift, 'render_input_rows': len(items) * len(scales) * len(angles)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--encoder-source', type=Path, default=original.DEPENDENCIES / 'src' / f'MoGe-{original.MOGE_REVISION}')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
