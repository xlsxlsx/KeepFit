"""Reconstruct normalized occupancy with TripoSR from each aligned MetaFood3D RGB."""

import argparse
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch
from scipy.ndimage import binary_fill_holes, label
from torch import nn
from torch.nn import functional as F

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


CACHE = Path('.cache/portionnet-triposr')
OUTPUT = Path('research/portionnet/portionnet-triposr-shape-v1')
ALIGNED = OUTPUT.parent / 'portionnet-single-virtual-rotation-v1'
REVISION = '107cefdc244c39106fa830359024f6a2f1c78871'
RELEASE = '5b521936b01fbe1890f6f9baed0254ab6351c04a'
WEIGHTS_SHA = '429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee'
CONFIG_SHA = '74ca708ce086bf68e97709ea6b3d91f14717921c04691e84043f0eb8fcc68e62'
SOURCE_SHA = 'a7b3871a1b4377bef96cbfb99bdc952bdd4f5df9f65fea4208d978a343fd1162'
DINO_CONFIG_SHA = 'b87c0270b97db085fd82cf114a761fd0f62ae7914fbd407c752a2260646b689c'
THRESHOLDS = (25., 15., 40.)
SIDE = 36
NAMES = ('normalized_occupancy', 'raw_occupancy', 'low_density_volume', 'high_density_volume',
         'bbox_x', 'bbox_y', 'bbox_z', 'pca_long', 'pca_medium', 'pca_short', 'bbox_fill',
         'fraction_largest_connected', 'projected_yz', 'projected_xz', 'projected_xy',
         'median_yz_thickness', 'median_xz_thickness', 'median_xy_thickness',
         'foreground_image_area_fraction', 'foreground_image_longer_edge_fraction', 'empty_occupancy')


def load_upstream():
    source, config = CACHE / 'source.zip', CACHE / 'config.yaml'
    if (sha256(source) != SOURCE_SHA or sha256(config) != CONFIG_SHA or
            sha256(CACHE / 'dino-config.json') != DINO_CONFIG_SHA):
        raise ValueError('Expected the pinned TripoSR official source and configuration.')
    with ZipFile(source) as release:
        prefix = f'TripoSR-{REVISION}/'
        allowed = ('tsr/utils.py', 'tsr/models/nerf_renderer.py', 'tsr/models/network_utils.py',
                   'tsr/models/tokenizers/triplane.py', 'tsr/models/transformer/attention.py',
                   'tsr/models/transformer/basic_transformer_block.py', 'tsr/models/transformer/transformer_1d.py')
        for member in allowed:
            incoming = release.read(prefix + member).decode('utf-8')
            if member == 'tsr/utils.py':
                # Only the official geometry/torch helpers are used. These libraries power unused utilities.
                incoming = '\n'.join(line for line in incoming.split('\n')
                                     if line.strip() not in ('import imageio', 'import rembg', 'import trimesh'))
            target = CACHE / 'reviewed' / member
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.read_text(encoding='utf-8') != incoming:
                target.write_text(incoming, encoding='utf-8')
    for root in (CACHE / 'reviewed', CACHE / 'deps', Path('.cache/smolvlm-portion-deps'),
                 Path('.cache/nutrition5k-sam2-deps')):
        sys.path.append(str(root.resolve()))


class GeometryCore(nn.Module):
    def __init__(self):
        super().__init__()
        from omegaconf import OmegaConf
        from transformers import ViTConfig, ViTModel
        from tsr.utils import find_class

        settings = OmegaConf.load(CACHE / 'config.yaml')
        OmegaConf.resolve(settings)
        dino = ViTConfig.from_json_file(str(CACHE / 'dino-config.json'))
        dino._attn_implementation = 'sdpa'
        self.image_tokenizer = nn.Module()
        self.image_tokenizer.model = ViTModel(dino)
        for name in ('tokenizer', 'backbone', 'post_processor', 'decoder', 'renderer'):
            setattr(self, name, find_class(settings[name + '_cls'])(settings[name]))
        self.register_buffer('image_mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('image_std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)
        self.condition_size = int(settings.cond_image_size)

    def forward(self, images):
        images = F.interpolate(images, size=(self.condition_size,) * 2, mode='bilinear',
                               antialias=True, align_corners=False)
        images = (images-self.image_mean) / self.image_std
        conditioning = self.image_tokenizer.model(images, interpolate_pos_encoding=True).last_hidden_state
        latent = self.backbone(self.tokenizer(len(images)), encoder_hidden_states=conditioning)
        return self.post_processor(self.tokenizer.detokenize(latent))


def make_input(photos):
    chips, layout = [], []
    for rgb in photos:
        foreground = rgb.max(2) > 2
        y, x = np.nonzero(foreground)
        if len(y) == 0:
            raise ValueError('An aligned food photo has no visible foreground.')
        rgb = np.where(foreground[..., None], rgb, 127)
        frame = rgb[y.min(): y.max()+1, x.min():x.max()+1]
        height, width = frame.shape[:2]
        side = max(height, width)
        size = int(np.ceil(side / .85))
        y0, x0 = (size-height)//2, (size-width)//2
        pad = np.full((size, size, 3), 127, dtype=np.uint8)
        pad[y0:y0+height, x0:x0+width] = frame
        chips.append(np.asarray(Image.fromarray(pad).resize((256, 256), Image.Resampling.BILINEAR)))
        layout.append((foreground.mean(), side / max(rgb.shape[:2])))
    chips = torch.from_numpy(np.stack(chips)).cuda().float().permute(0, 3, 1, 2) / 255.
    return chips, layout


def solid_region(geometry):
    occupied = geometry >= THRESHOLDS[0]
    solid = binary_fill_holes(occupied)
    count = solid.sum()
    if count:
        xx = np.argwhere(solid).astype(np.float64)
        bbox = (np.ptp(xx, axis=0) + 1.) / SIDE
        centered = xx - xx.mean(0)
        rotated = centered @ np.linalg.eigh(centered.T @ centered)[1]
        axes = np.sort(np.ptp(rotated, axis=0) + 1.)[::-1] / SIDE
        components, _ = label(solid)
        part = np.bincount(components.ravel())[1:].max() / count
    else:
        bbox = axes = np.full(3, 1. / SIDE)
        part = 0.
    projections = [solid.sum(axis) for axis in range(3)]
    areas = [(x > 0).mean() for x in projections]
    thickness = [(np.median(x[x > 0]) / SIDE if x.any() else 0.) for x in projections]
    volume = max(float(solid.mean()), 1. / SIDE**3)
    fill = min(volume / np.prod(bbox), 1.)
    return np.r_[volume, occupied.mean(), binary_fill_holes(geometry >= THRESHOLDS[1]).mean(),
                 binary_fill_holes(geometry >= THRESHOLDS[2]).mean(), bbox, axes, fill, part, areas, thickness]


@torch.inference_mode()
def reconstruct(model, model_grid, photos):
    images, layout = make_input(photos)
    with torch.autocast('cuda', dtype=torch.float16):
        scene = model(images)
    # Run the density queries in float32 to keep the threshold stable.
    densities = [model.renderer.query_triplane(model.decoder, model_grid, planes.float())['density_act'][..., 0]
                 for planes in scene]
    densities = torch.stack(densities).float().cpu().numpy()
    features = [np.r_[solid_region(values), framing, float((values < THRESHOLDS[0]).all())]
                for values, framing in zip(densities, layout, strict=True)]
    return np.stack(features), densities


def figure(rgb, maps, chosen):
    labels, examples = zip(*chosen, strict=True)
    photos = rgb[np.asarray(examples)]
    panel = Image.new('RGB', (828, 42 + 154 * len(labels)), 'white')
    draw = ImageDraw.Draw(panel)
    for x, word in zip((14, 194, 354, 514, 674),
                       ('Original RGB', 'Projection X', 'Projection Y', 'Projection Z', 'Center slice'), strict=True):
        draw.text((x, 12), word, fill='#162b3e')
    for rank, (name, photo, field) in enumerate(zip(labels, photos, maps, strict=True)):
        y = 40 + 154 * rank
        source = Image.fromarray(photo).resize((130, 130), Image.Resampling.BILINEAR)
        panel.paste(source, (14, y))
        draw.text((14, y+132), name, fill='#162b3e')
        solid = binary_fill_holes(field >= THRESHOLDS[0])
        layers = [solid.sum(axis=axis) / SIDE for axis in range(3)] + [solid[SIDE//2] * .75]
        for x, field in zip((194, 354, 514, 674), layers, strict=True):
            colors = np.stack([35 + 178. * field, 54 + 142. * field, 68 + 60. * field], -1)
            patch = Image.fromarray(colors.astype(np.uint8)).resize((130, 130), Image.Resampling.NEAREST)
            panel.paste(patch, (x, y))
    panel.save(OUTPUT / 'shape-examples.png')


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    load_upstream()
    if args.architecture:
        model = GeometryCore().cuda().eval()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            print('Triplane shape', model(torch.full((1, 3, 256, 256), .5, device='cuda')).shape, flush=True)
        return
    weights = args.weights
    if weights.stat().st_size != 1677246742 or sha256(weights) != WEIGHTS_SHA:
        raise ValueError('The pinned TripoSR weight file is incomplete or has a different checksum.')
    model = GeometryCore()
    checkpoint = torch.load(weights, weights_only=True, map_location='cpu', mmap=True)
    model.load_state_dict(checkpoint)
    del checkpoint
    model.cuda().eval()
    model.renderer.set_chunk_size(16384)
    radius = model.renderer.cfg.radius
    coord = (torch.arange(SIDE, device='cuda', dtype=torch.float32)+.5) * (2.*radius/SIDE)-radius
    grid = torch.stack(torch.meshgrid(coord, coord, coord, indexing='ij'), -1).contiguous()
    data = Development.load(PREPARED)
    aligned_path = ALIGNED / 'virtual-views.npz'
    aligned = read_json(ALIGNED / 'features.json')
    if aligned['dataset'] != data.fingerprint or aligned['feature_sha256'] != sha256(aligned_path):
        raise ValueError('Invalid signature for the aligned original photos.')
    with np.load(aligned_path, allow_pickle=False) as reference:
        rows = reference['rows']
    train_count = len(data.train)*3
    if (len(rows) != train_count+len(data.val)*VIEWS or len(np.unique(rows)) != len(rows) or
            not np.array_equal(rows[:train_count] // VIEWS, np.repeat(data.train, 3)) or
            not np.array_equal(rows[train_count:] // VIEWS, np.repeat(data.val, VIEWS))):
        raise ValueError('Invalid original sample alignment.')
    rows = rows[:args.limit]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rgb = data.rgb_cache()
    image_idx = data.view_indices.ravel()[rows]
    started = perf_counter()
    partial = OUTPUT / 'partial-features.npz'
    all_features = np.full((len(rows), len(NAMES)), np.nan, dtype=np.float32)
    first = 0
    if args.limit is None and partial.exists():
        with np.load(partial, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['rows'], rows)
            if z['source'].item() != sha256(__file__):
                raise ValueError('Cannot resume after an extraction implementation change.')
            all_features = z['features']
            complete = np.isfinite(all_features[:, 0])
            first = int(complete.sum())
            if not np.array_equal(complete, np.arange(len(rows)) < first):
                raise ValueError('Cannot resume a partially written or unaligned feature matrix.')
    single, _ = reconstruct(model, grid, rgb[image_idx[:1]])
    if not np.isfinite(single).all() or single[0, 0] <= 1. / SIDE**3:
        raise ValueError('The first standalone scene did not reconstruct a finite occupied object.')
    print('Standalone reconstruction', np.round(single[0, [0, 4, 5, 6, 11]], 5).tolist(), flush=True)
    for i in range(first, len(rows), args.batch):
        stop = min(len(rows), i + args.batch)
        all_features[i:stop], _ = reconstruct(model, grid, rgb[image_idx[i:stop]])
        if i == first or stop == len(rows) or stop % (args.batch*32) == 0:
            print(f'TripoSR scenes {stop}/{len(rows)} after {perf_counter()-started:.1f} s', flush=True)
            if args.limit is None:
                temporary = partial.with_suffix('.tmp.npz')
                np.savez(temporary, rows=rows, features=all_features, source=sha256(__file__))
                temporary.replace(partial)
    if not np.isfinite(all_features).all() or (all_features[:, 0] <= 0.).any():
        raise ValueError('Some reconstructed occupancy features are missing or invalid.')
    difference = float(np.max(abs(single[0] - all_features[0])))
    if difference > .04:
        raise ValueError(f'Standalone and batch geometry features differ too much ({difference:.5f}).')
    suffix = '' if args.limit is None else f'-pilot-{args.limit}'
    path = OUTPUT / f'shapes{suffix}.npz'
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, rows=rows, features=all_features, names=np.asarray(NAMES))
    temporary.replace(path)
    image_record = {}
    if args.limit is None:
        names = ('Apple', 'Croissant', 'Burrito', 'Yeast_bread')
        examples = [(data.objects[i]['class_name'], int(data.view_indices[i, 0]))
                    for i in data.val if data.objects[i]['class_name'] in names]
        _, density = reconstruct(model, grid, rgb[[row for _, row in examples]])
        figure(rgb, density, examples)
        image_record = {'examples_sha256': sha256(OUTPUT / 'shape-examples.png')}
    atomic_json(OUTPUT / f'features{suffix}.json', {'dataset': data.fingerprint, 'sha256': sha256(path),
                'aligned_views_sha256': aligned['feature_sha256'],
                'extractor_sha256': sha256(__file__), 'weight_sha256': WEIGHTS_SHA, 'release': RELEASE,
                'code_revision': REVISION, 'grid': SIDE, 'thresholds': THRESHOLDS, 'total': len(rows), 'input_photos': 1,
                'standalone_max_abs_diff': difference, 'empty_occupancy_count': int((all_features[:, -1] > 0).sum()),
                'historical_test_views': 0, 'elapsed_seconds': perf_counter()-started, **image_record})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--architecture', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--weights', type=Path, default=CACHE / 'model.ckpt')
    parser.add_argument('--batch', type=int, default=8)
    cli = parser.parse_args()
    if cli.batch < 1 or cli.limit is not None and cli.limit < 1:
        parser.error('Batch size and any limit must be positive.')
    run(cli)
