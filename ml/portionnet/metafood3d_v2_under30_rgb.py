"""Prepare native-resolution RGB crops and frozen ImageNet features for development."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageChops, ImageOps
import torch

from .common import atomic_json, read_json, seed_everything, sha256
from .compare_frozen_students import load_backbones
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_train import BACKBONES, ReproductionNet
from .metafood3d_v2_under30 import Development, SCREEN_SEED, VIEWS

ASSETS = Path('.cache/metafood3d-v2-under30-assets')
WEIGHTS = Path('.cache/portionnet-weights/hub/checkpoints')
SIZE = 224


def native_crop(image):
    image = ImageOps.exif_transpose(image)
    if 'A' in image.getbands():
        rgba = image.convert('RGBA')
        # Skip the fully transparent margin before compositing onto black.
        rgba = rgba.crop(rgba.getchannel('A').getbbox())
        image = Image.alpha_composite(Image.new('RGBA', rgba.size, (0, 0, 0, 255)), rgba)
    rgb = image.convert('RGB')
    red, green, blue = rgb.split()
    bbox = ImageChops.lighter(ImageChops.lighter(red, green), blue).point([0] * 3 + [255] * 253).getbbox()
    if bbox is None:
        raise ValueError('No foreground found in the native RGB render.')
    return np.asarray(ImageOps.pad(rgb.crop(bbox), (SIZE, SIZE), method=Image.Resampling.BILINEAR,
                                   color=(0, 0, 0)))


def prepare_crops(data, assets, workers):
    path = assets / 'native-crops.npy'
    stamp_path = assets / 'native-crops.json'
    source = sha256(Path(__file__))
    if path.exists() and stamp_path.exists():
        stamp = read_json(stamp_path)
        if stamp['dataset_fingerprint'] == data.fingerprint and stamp['source_sha256'] == source:
            if sha256(path) == stamp['sha256']:
                return path, stamp
    index = read_json(data.root / 'dataset.json')
    archive_path = Path(index['archive'])
    stat = archive_path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (index['archive_size'], index['archive_mtime_ns']):
        raise ValueError('The RGB archive no longer matches the prepared index.')
    views = [(view, crc) for row in data.objects for view, crc in zip(row['views'], row['view_crc32'], strict=True)]
    temporary = path.with_suffix('.tmp.npy')
    pixels = np.lib.format.open_memmap(temporary, 'w+', dtype=np.uint8, shape=(len(views), SIZE, SIZE, 3))
    try:
        with ZipFile(archive_path) as archive, ThreadPoolExecutor(max_workers=workers) as pool:
            def decode(item):
                member, crc = item
                if f'{archive.getinfo(member).CRC:08x}' != crc:
                    raise ValueError(f'Raw RGB revision differs for {member}.')
                with Image.open(BytesIO(archive.read(member))) as image:
                    return native_crop(image)

            for i, decoded in enumerate(pool.map(decode, views, buffersize=workers * 8)):
                pixels[i] = decoded
                if (i + 1) % 1000 == 0:
                    print(f'Native RGB crops {i + 1}/{len(views)}.', flush=True)
        pixels.flush()
    finally:
        del pixels
    temporary.replace(path)
    stamp = {'dataset_fingerprint': data.fingerprint, 'source_sha256': source, 'sha256': sha256(path),
             'shape': [len(views), SIZE, SIZE, 3]}
    atomic_json(stamp_path, stamp)
    return path, stamp


@torch.inference_mode()
def embed(data, pixels, assets, view, provenance):
    path = assets / f'imagenet-{view}.npy'
    stamp_path = path.with_suffix('.json')
    checkpoints = {key: WEIGHTS / Path(weight.url).name for key, weight in BACKBONES.items()}
    config = {'dataset_fingerprint': data.fingerprint, 'checkpoints': {k: sha256(p) for k, p in checkpoints.items()},
              'source_sha256': sha256(Path(__file__)), 'input': provenance}
    if path.exists() and stamp_path.exists() and read_json(stamp_path) == config:
        return path
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ReproductionNet(len(data.labels))
    load_backbones(model, {key: torch.load(weight, map_location='cpu', weights_only=True)
                           for key, weight in checkpoints.items()})
    model.to(device).eval()
    features = np.empty((len(data.objects) * VIEWS, 1280), dtype=np.float32)
    ids = data.view_indices.flatten() if view == 'full' else np.arange(len(pixels))
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    for start in range(0, len(ids), 64):
        images = torch.from_numpy(pixels[ids[start:start + 64]]).to(device).permute(0, 3, 1, 2)
        images = images.float().div_(255).sub_(mean).div_(std)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            features[start:start + len(images)] = model.encode(images).float().cpu().numpy()
        if start % 2048 == 0:
            print(f'ImageNet {view} {start + len(images)}/{len(ids)} views.', flush=True)
    temporary = path.with_suffix('.tmp.npy')
    np.save(temporary, features.reshape(len(data.objects), VIEWS, -1), allow_pickle=False)
    temporary.replace(path)
    atomic_json(stamp_path, config)
    return path


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    args.assets.mkdir(parents=True, exist_ok=True)
    data = Development.load(args.prepared)
    crop_path, provenance = prepare_crops(data, args.assets, args.workers)
    crops = np.load(crop_path, mmap_mode='r', allow_pickle=False)
    paths = [embed(data, crops, args.assets, 'crop', provenance['sha256']),
             embed(data, data.rgb_cache(), args.assets, 'full', read_json(data.root / 'dataset.json')['cache_sha256']['rgb.npy'])]
    print('Cached features:', *(str(path) for path in paths), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--workers', default=8, type=int)
    run(parser.parse_args())
