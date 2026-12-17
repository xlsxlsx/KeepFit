"""Verify native RGB identity and extract matched 448px frozen full-frame features."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch

from . import metafood3d_v2_dino_large as original
from . import metafood3d_v2_seed7_depthpro_compare as depthpro
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_moge_features import DEPENDENCIES, MOGE_REVISION
from .metafood3d_v2_smoke import read_render
from .metafood3d_v2_under30 import Development, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-native-dino-features-v1')
PIXELS = Path('.cache/metafood3d-v2-seed7-native-dino-v1')
CHECKPOINT = Path('models/portionnet/pretrained/dinov2-large-pytorch_model.bin')
SOURCE = DEPENDENCIES / 'src' / f'MoGe-{MOGE_REVISION}'
LEGACY = original.OUTPUT / 'dinov2-large-features.npz'
LOCK = Path('research/portionnet/metafood3d-v2-seed7-native-dino-v1/training-lock.json')
GROUPS = ('upsampled-448', 'native-448')
BASE_SIZE, TARGET_SIZE = 224, 448


def subset(data, split):
    if split == 'train':
        return data.train, depthpro.train_view_slots(data)
    lock = read_json(LOCK)
    if (lock['dataset'] != data.fingerprint or lock['seed'] != 7 or lock['test_evaluations'] != 0
            or not lock['eligible_for_development'] or lock['train_feature_sha256'] != sha256(OUTPUT / 'train-features.npz')):
        raise ValueError('A training-only resolution lock is required before reading development RGBs.')
    return data.val, np.tile(np.arange(VIEWS), (len(data.val), 1))


def pixels_record(data, split, ids, slots):
    cached = data.rgb_cache()
    meta = read_json(PREPARED / 'dataset.json')
    source = Path(meta['archive'])
    identity = source.stat()
    if (identity.st_size, identity.st_mtime_ns) != (meta['archive_size'], meta['archive_mtime_ns']):
        raise ValueError('The original ZIP differs from the prepared dataset snapshot.')
    frame = data.view_indices[ids[:, None], slots]
    selected = [(data.objects[i]['views'][j], data.objects[i]['view_crc32'][j], int(frame[n, k]))
                for n, i in enumerate(ids) for k, j in enumerate(slots[n])]
    if len({row[0] for row in selected}) != frame.size:
        raise ValueError('Original RGB sources must be individually identified and unique.')
    protocol = {'seed': 7, 'dataset': data.fingerprint, 'split': split, 'test_evaluations': 0,
                'source_sha256': sha256(Path(__file__)), 'prepared_index_sha256': sha256(PREPARED / 'dataset.json'),
                'prepared_rgb_sha256': meta['cache_sha256']['rgb.npy'], 'image_count': frame.size,
                'archive_bytes_and_mtime_ns': [identity.st_size, identity.st_mtime_ns], 'normalized_input_size': TARGET_SIZE,
                'image_mapping': {'local_object_ids': ids.tolist(), 'view_slots': slots.tolist(),
                                  'original_frame_ids': frame.tolist()},
                'archive_member_chain': [{'name': name, 'crc32': h, 'original_frame_id': row} for name, h, row in selected]}
    return protocol, selected, source, cached


def prepare(data, split, workers):
    ids, slots = subset(data, split)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PIXELS.mkdir(parents=True, exist_ok=True)
    metadata = OUTPUT / f'{split}-pixels.json'
    files = {key: PIXELS / f'{split}-{key}.npy' for key in GROUPS}
    protocol, pairs, archive_path, prepared = pixels_record(data, split, ids, slots)
    if metadata.exists():
        saved = read_json(metadata)
        if saved['protocol'] == protocol and all(path.exists() and sha256(path) == saved['rgb_sha256'][name] for name, path in files.items()):
            print(f'Already verified {len(pairs)} original RGB members for {split}.', flush=True)
            return
        raise ValueError('Saved RGB preparation targets or protocol changed.')
    stage = {key: path.with_suffix('.partial.npy') for key, path in files.items()}
    arrays = {key: np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(len(pairs), TARGET_SIZE, TARGET_SIZE, 3))
              for key, path in stage.items()}
    dimensions = Counter()
    with ZipFile(archive_path) as archive, ThreadPoolExecutor(max_workers=workers) as pool:
        def fetch(pair):
            member, crc, row = pair
            if f'{archive.getinfo(member).CRC:08x}' != crc:
                raise ValueError(f'Original RGB ZIP CRC changed for {member}.')
            # The import and resize match the historical preparation, including transparent PNG RGB semantics.
            image = ImageOps.exif_transpose(read_render(archive, member)).convert('RGB')
            image_size = image.size
            if min(image_size) < TARGET_SIZE:
                raise ValueError(f'Insufficient original native resolution for {member}.')
            baseline = np.asarray(ImageOps.pad(image, (BASE_SIZE, BASE_SIZE), Image.Resampling.BILINEAR, color=(0, 0, 0)))
            if not np.array_equal(baseline, prepared[row]):
                raise ValueError(f'Original RGB no longer exactly reconstructs the 224 cache for {member}.')
            upsampled = np.asarray(Image.fromarray(baseline).resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.BILINEAR))
            native = np.asarray(ImageOps.pad(image, (TARGET_SIZE, TARGET_SIZE), Image.Resampling.BILINEAR, color=(0, 0, 0)))
            return upsampled, native, image_size

        for n, (upsampled, native, (w, h)) in enumerate(pool.map(fetch, pairs, buffersize=workers * 3), 1):
            arrays[GROUPS[0]][n - 1] = upsampled
            arrays[GROUPS[1]][n - 1] = native
            dimensions[f'{w}x{h}'] += 1
            if n % 256 == 0 or n == len(pairs):
                print(f'Prepared {split} exact original RGB {n}/{len(pairs)}.', flush=True)
    for memory in arrays.values():
        memory.flush()
    del memory, arrays
    for key, path in stage.items():
        path.replace(files[key])
    atomic_json(metadata, {'protocol': protocol, 'native_image_wh': dimensions,
                           '224_pixel_exact_replay_count': len(pairs), 'rgb_sha256': {key: sha256(path) for key, path in files.items()}})


def legacy_embeddings(data):
    certificate = read_json(LEGACY.with_suffix('.json'))
    protocol = certificate['inputs']
    if (certificate['sha256'] != sha256(LEGACY) or protocol['dataset'] != data.fingerprint
            or protocol['official_checkpoint_sha256'] != original.HF_SHA or protocol['test_views'] != 0
            or protocol['inference_images_per_row'] != 1 or protocol['precision'] != 'torch.bfloat16'):
        raise ValueError('The exact historic 224px embed branch or released ViT-L/14 checkpoint changed.')
    with np.load(LEGACY, allow_pickle=False) as package:
        vectors = package['full'].reshape(len(data.objects), VIEWS, original.DIMENSION)
    return vectors, certificate


@torch.inference_mode()
def extract(data, split, batch):
    ids, slots = subset(data, split)
    metadata = OUTPUT / f'{split}-pixels.json'
    proof = read_json(metadata)
    files = {key: PIXELS / f'{split}-{key}.npy' for key in GROUPS}
    plan = proof['protocol']
    if (plan['dataset'] != data.fingerprint or plan['test_evaluations'] != 0 or plan['split'] != split
            or proof['224_pixel_exact_replay_count'] != slots.size
            or not np.array_equal(plan['image_mapping']['local_object_ids'], ids)
            or not np.array_equal(plan['image_mapping']['view_slots'], slots)
            or any(proof['rgb_sha256'][key] != sha256(path) for key, path in files.items())):
        raise ValueError('The same-RGB protocol or prepared 448px inputs changed.')
    baseline, legacy = legacy_embeddings(data)
    if sha256(CHECKPOINT) != original.HF_SHA:
        raise ValueError('The bundled DINOv2-L checkpoint differs from the official release.')
    device = torch.device('cuda')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('The matched replay requires the historical bfloat16 CUDA path.')
    torch.set_num_threads(3)
    model = original.load_model(CHECKPOINT, SOURCE, device, torch.bfloat16)
    average = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    spread = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)

    def encode(pixels):
        image = torch.from_numpy(np.array(pixels, copy=True)).to(device).permute(0, 3, 1, 2)
        normalized = ((image.float() / 255 - average) / spread).to(torch.bfloat16)
        return model.forward_features(normalized)['x_norm_clstoken'].float().cpu().numpy()

    old = baseline[ids[:, None], slots]
    global_ids = data.view_indices[ids[:, None], slots]
    sample = np.linspace(0, global_ids.size - 1, 32, dtype=np.int64)
    replay = encode(data.rgb_cache()[global_ids.ravel()[sample]])
    before = old.reshape(-1, original.DIMENSION)[sample]
    error = np.abs(replay - before)
    similarity = (replay * before).sum(1) / (np.linalg.norm(replay, axis=1) * np.linalg.norm(before, axis=1))
    if not np.allclose(replay, before, rtol=.02, atol=.05) or similarity.min() < .9995:
        raise ValueError(f'The sampled historical ViT-L/14 branch did not replay, max drift {error.max()}.')
    replay_info = {'sample_count': len(sample), 'sample_positions': sample.tolist(), 'max_abs_drift': float(error.max()),
                   'minimum_cosine_similarity': float(similarity.min()), 'exact_replay': bool(np.array_equal(replay, before))}
    fields = {'historical-224': old}
    progress_path = OUTPUT / f'{split}-progress.json'
    progress = read_json(progress_path) if progress_path.exists() else {name: 0 for name in GROUPS}
    torch.cuda.reset_peak_memory_stats(device)
    for name in GROUPS:
        rgb = np.load(files[name], mmap_mode='r', allow_pickle=False)
        staging = PIXELS / f'{split}-{name}-cls.npy'
        if not staging.exists() and progress[name]:
            raise ValueError('Extracted resume count has no matching feature array.')
        features = np.lib.format.open_memmap(staging, mode='r+' if staging.exists() else 'w+', dtype=np.float32,
                                              shape=(len(rgb), original.DIMENSION))
        for first in range(progress[name], len(rgb), batch):
            end = min(first + batch, len(rgb))
            features[first:end] = encode(rgb[first:end])
            if end == len(rgb) or end - progress[name] >= 128:
                features.flush()
                progress[name] = end
                atomic_json(progress_path, progress)
                print(f'DINOv2-L {split} {name}: {end}/{len(rgb)}.', flush=True)
        fields[name] = np.asarray(features).reshape(*slots.shape, original.DIMENSION)
    if not all(np.isfinite(values).all() for values in fields.values()):
        raise ValueError('A high-resolution feature vector is nonfinite.')
    output = OUTPUT / f'{split}-features.npz'
    temporary = output.with_suffix('.tmp.npz')
    np.savez(temporary, ids=ids, slots=slots, original_frame_ids=global_ids, **fields)
    temporary.replace(output)
    atomic_json(output.with_suffix('.json'), {'archive_sha256': sha256(output), 'source_pixels_sha256': sha256(metadata),
                'legacy_embeddings_sha256': legacy['sha256'], 'dataset': data.fingerprint, 'split': split,
                'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0, 'input_count': slots.size,
                'checkpoint_sha256': original.HF_SHA, 'dtype': 'torch.bfloat16', 'encoder_224_replay': replay_info,
                'cuda_peak_mib': torch.cuda.max_memory_allocated(device) / 2**20})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'extract'))
    parser.add_argument('split', choices=('train', 'dev'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    data = Development.load(PREPARED)
    if args.stage == 'prepare':
        prepare(data, args.split, args.workers)
    else:
        extract(data, args.split, args.batch)
