"""Test whether local CAFSD food crops improve the seed-7 category and energy heads."""

import argparse
import ast
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under25 import ASSETS, OUTPUT, PREPARED, SCRATCH, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under25_priors import median
from .metafood3d_v2_under30 import mean_and_std
from .metafood3d_v2_under30_nutrient import CropEncoder
from .metafood3d_v2_under30_rgb import WEIGHTS


CAFSD = Path('data/raw/cafsd/extracted/CAFSD')
MAX_PER_CLASS = 70
LABEL_MAP = {
    'almond': 'Almonds', 'apple': 'Apple', 'asparagus': 'Asparagus', 'avocado': 'Avocado', 'bacon': 'Bacon',
    'banana': 'Banana', 'beans': 'Beans', 'bell pepper': 'Bell Pepper', 'blueberry': 'Blueberries',
    'boiled eggs': 'Egg', 'bread': 'Yeast_bread', 'broccoli': 'Broccoli', 'cabbage': 'Cabbage',
    'carrot': 'Carrot', 'cauliflower': 'Cauliflower', 'chocolate': 'Chocolate', 'cinnabons': 'Cinnamon_Roll',
    'cookies': 'Cookies', 'croissant': 'Croissant', 'cucumber': 'Cucumber', 'french fries': 'French_Fry',
    'fried eggs': 'Fried_egg', 'grapes': 'Grapes', 'green beans': 'Green_beans', 'hamburger': 'Burger',
    'hot dog': 'Frankfurter_Sandwich', 'ice-cream': 'Ice_cream', 'kiwi': 'Kiwi', 'mango': 'Mango',
    'mashed potato': 'Mashed_Potato', 'melon': 'Melons', 'muffin': 'Muffin', 'nuggets': 'Chicken_Nugget',
    'onion': 'Onion', 'pancakes': 'Pancake', 'peach': 'Peach', 'peanut': 'Peanuts', 'pie': 'Pie',
    'pineapple': 'Pineapple', 'pizza': 'Pizza', 'rice': 'Rice', 'sandwich': 'Sandwich', 'sausages': 'Sausages',
    'strawberry': 'Strawberry', 'sushi': 'Sushi', 'tomato': 'Tomato', 'waffles': 'Waffle', 'wings': 'Chicken_wings',
}


def external_instances(root, data):
    names = ast.literal_eval(next(line.partition(':')[2].strip() for line in (root / 'data.yaml').read_text(
        encoding='utf-8').splitlines() if line.startswith('names:')))
    mapped = {idx: data.labels.index(LABEL_MAP[name]) for idx, name in enumerate(names)
              if name in LABEL_MAP and LABEL_MAP[name] in data.labels}
    paths = root / 'CAFSD/train'
    instances = defaultdict(list)
    for path in sorted((paths / 'labels').glob('*.txt')):
        per_file = {}
        for line in path.read_text(encoding='utf-8').splitlines():
            values = line.split()
            if len(values) < 5 or len(values) % 2 == 0:
                continue
            code = int(values[0])
            if code not in mapped:
                continue
            if len(values) == 5:
                x, y, width, height = map(float, values[1:])
                left, right = x - width / 2, x + width / 2
                top, bottom = y - height / 2, y + height / 2
                coords = np.asarray(((left, top), (right, top), (right, bottom), (left, bottom)), dtype=np.float32)
            else:
                coords = np.asarray(values[1:], dtype=np.float32).reshape(-1, 2)
            area = float(np.ptp(coords, axis=0).prod())
            if area >= .002 and (code not in per_file or area > per_file[code][0]):
                per_file[code] = area, coords
        for code, (_, coords) in per_file.items():
            instances[code].append((path.stem, coords))
    return paths, names, mapped, instances


def cut_instance(source, coords):
    with Image.open(source) as raw:
        image = raw.convert('RGB')
    xy = (coords * np.asarray(image.size)).clip(0, np.asarray(image.size) - 1)
    low = xy.min(0).astype(int)
    high = np.ceil(xy.max(0)).astype(int) + 1
    width, height = high - low
    if min(width, height) < 22:
        return None
    cropped = image.crop((*low, *high))
    support = Image.new('L', cropped.size, 0)
    polygon = [tuple(map(float, point)) for point in xy - low]
    ImageDraw.Draw(support).polygon(polygon, fill=255)
    masked = Image.composite(cropped, Image.new('RGB', cropped.size), support)
    return np.asarray(ImageOps.pad(masked, (224, 224), method=Image.Resampling.BILINEAR, color=(0, 0, 0)))


@torch.inference_mode()
def external_embeddings(study, args):
    args.scratch.mkdir(parents=True, exist_ok=True)
    cache = args.scratch / 'cafsd-train-crops-embeddings.npz'
    ledger = cache.with_suffix('.json')
    weights = {name: WEIGHTS / Path(backbone.url).name for name, backbone in BACKBONES.items()}
    protocol = {'dataset_fingerprint': study.data.fingerprint, 'map': LABEL_MAP,
                'crop_limit_per_label': MAX_PER_CLASS, 'sampling_seed': SCREEN_SEED,
                'annotation_support': 'YOLO rectangles and polygons',
                'source_sha256': sha256(Path(__file__)), 'taxonomy_sha256': sha256(args.external / 'data.yaml'),
                'encoder_sha256': {name: sha256(path) for name, path in weights.items()}}
    if cache.exists() and ledger.exists():
        stored = read_json(ledger)
        if stored['protocol'] == protocol and stored['cache_sha256'] == sha256(cache):
            with np.load(cache, allow_pickle=False) as arrays:
                return arrays['appearance'], arrays['label'], stored
    path, names, mapped, catalog = external_instances(args.external, study.data)
    images = {file.stem: file for file in (path / 'images').iterdir() if file.is_file()}
    rng = np.random.default_rng(SCREEN_SEED)
    model = CropEncoder(weights).to(study.device).eval()
    features, labels, records, batch = [], [], [], []
    for code, members in sorted(catalog.items()):
        count = 0
        for i in rng.permutation(len(members)):
            stem, coords = members[i]
            if stem not in images:
                continue
            appearance = cut_instance(images[stem], coords)
            if appearance is None:
                continue
            labels.append(mapped[code])
            records.append({'image': images[stem].name, 'cafsd_class': names[code],
                            'metafood_class': study.data.labels[mapped[code]], 'source_split': 'train'})
            batch.append(appearance)
            if len(batch) == 64:
                features.append(model(torch.as_tensor(np.stack(batch), device=study.device)).cpu().numpy())
                batch.clear()
            count += 1
            if count == MAX_PER_CLASS:
                break
    if batch:
        features.append(model(torch.as_tensor(np.stack(batch), device=study.device)).cpu().numpy())
    if not features:
        raise ValueError('No matched CAFSD training crops were found.')
    tensors = np.concatenate(features), np.asarray(labels)
    temporary = cache.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, appearance=tensors[0], label=tensors[1])
    temporary.replace(cache)
    stamp = {'protocol': protocol, 'cache_sha256': sha256(cache), 'records': records}
    atomic_json(ledger, stamp)
    return (*tensors, stamp)


def train_classifier(study, args, context, images, labels, external, external_y, transfer):
    seed_everything(args.seed)
    device, data = study.device, study.data
    model = nn.Sequential(nn.Linear(images.shape[-1], 192), nn.LayerNorm(192), nn.GELU(),
                          nn.Dropout(.22), nn.Linear(192, len(data.labels))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.04)
    order = torch.Generator(device=device).manual_seed(args.seed)
    ext_order = torch.Generator(device=device).manual_seed(args.seed)
    history = []
    n = len(images)
    for epoch in range(1, args.epochs + 1):
        model.train()
        fit, other = torch.zeros(2, device=device)
        for batch in torch.randperm(n, device=device, generator=order).split(128):
            vf = images[batch]
            main = F.cross_entropy(model(vf), labels[batch], label_smoothing=.055)
            extra = main.new_zeros(())
            if transfer:
                group = torch.randint(len(external), (64,), device=device, generator=ext_order)
                extra = F.cross_entropy(model(external[group]), external_y[group], label_smoothing=.055)
            loss = main + .28 * extra
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            fit += main.detach() * len(batch)
            other += extra.detach() * len(batch)
        history.append({'epoch': epoch, 'classification': float(fit / n), 'external': float(other / n)})
    model.eval()
    with torch.inference_mode():
        preds = model(context)
    return preds, model.state_dict(), history


def run(args):
    study = Study.load(args.prepared, args.output)
    seed_everything(args.seed)
    data, device = study.data, study.device
    values = study.tensor(np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False))
    mean, spread = mean_and_std(values[data.train])
    spread = spread.clamp_min(.015)
    values = ((values - mean) / spread).clamp(-6., 6.)
    ext, external_y, provenance = external_embeddings(study, args)
    ec = study.tensor(ext)
    external_mean, external_std = ec.mean(0), ec.std(0, unbiased=False).clamp_min(.015)
    ec = ((ec - external_mean) / external_std).clamp(-6., 6.)
    folder = args.output / 'transfer'
    folder.mkdir(parents=True, exist_ok=True)
    save_csv(folder / 'cafsd-training-crops.csv', provenance['records'])
    energy = study.tensor(data.targets[data.train, 1])
    grams = study.tensor(study.labels_g[data.train])
    volume = study.tensor(data.targets[data.train, 0])
    known = torch.as_tensor(data.classes[data.train], device=device)
    truth = torch.as_tensor(data.classes[data.val], device=device)[:, None]
    counts = torch.bincount(known, minlength=len(data.labels))
    baseline_logits = study.tensor(study.logits[data.val]).masked_fill(counts == 0, float('-inf'))
    baseline_class = (baseline_logits / .75).softmax(-1)
    v, kcal = study.tensor(study.baseline).unbind(-1)
    w = study.tensor(study.mass[data.val])
    candidates, checks = {}, {}
    for name, transfer in (('metafood_only', False), ('with_cafsd', True)):
        external_class = torch.as_tensor(external_y, device=device)
        scores, state, history = train_classifier(study, args, values[data.val], values[data.train].flatten(0, 1),
                                                 known.repeat_interleave(VIEWS), ec, external_class, transfer)
        scores = scores.masked_fill(counts == 0, float('-inf'))
        p = .65 * baseline_class + .35 * (scores / 1.2).softmax(-1)
        weights = p[..., known] / counts[known]
        energy_density = median(weights, energy / grams)
        physical_density = median(weights, grams / volume)
        modeled_mass = (v * physical_density * w).sqrt()
        modeled_volume = .75 * v + .25 * w / physical_density
        result = torch.stack((modeled_volume, .50 * kcal + .50 * modeled_mass * energy_density), -1)
        candidates[name] = result.cpu().numpy(), modeled_mass.cpu().numpy()
        checks[name] = {'classifier_top1': float(scores.argmax(-1).eq(truth).float().mean()),
                        'blended_top1': float(p.argmax(-1).eq(truth).float().mean()), 'loss': history}
        atomic_checkpoint(folder / f'{name}.pt', {'head': state, 'seed': args.seed, 'mode': name,
                                                 'in_domain_center': mean.cpu(), 'in_domain_scale': spread.cpu()})
        print(f"{name}: classifier top1 {checks[name]['classifier_top1']:.3%}, "
              f"blended top1 {checks[name]['blended_top1']:.3%}.", flush=True)
    external_numbers = dict(zip(*np.unique(external_y, return_counts=True), strict=True))
    study.write_stage('transfer', candidates, {'source_sha256': sha256(Path(__file__)),
                      'external_data': provenance['protocol'], 'external_cache_sha256': provenance['cache_sha256'],
                      'external_training_crops': len(ext), 'external_class_counts': {
                          data.labels[i]: int(count) for i, count in external_numbers.items()},
                      'epochs': args.epochs, 'external_loss_weight': .28, 'classification': checks,
                      'original_model_top1': float(baseline_class.argmax(-1).eq(truth).float().mean()),
                      'external_metadata_at_inference': False, 'inference': 'one MetaFood3D RGB crop'}, seed=args.seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--scratch', type=Path, default=SCRATCH)
    parser.add_argument('--external', type=Path, default=CAFSD)
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--seed', type=int, default=SCREEN_SEED)
    run(parser.parse_args())
