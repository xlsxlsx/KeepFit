"""Screen real weighed FPB training portions against the locked MetaFood3D benchmark."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from . import metafood3d_v2_phase4_geo_mass_reference as current
from . import metafood3d_v2_phase4_support as support
from . import metafood3d_v2_phase4_support_fpb_acquire as fpb
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .dinov2_rgb import META_NAME, MODEL_DIR, WIDTH, load_encoder
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_seed7_density_gate import DINO
from .metafood3d_v2_seed7_moge3_dense_compare import DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


WEIGHT = MODEL_DIR / META_NAME
ARMS = ('matched-original', 'raw-prior', 'aligned-prior', 'aligned-upper-tail', 'aligned-visual', 'aligned-visual-reversed')
STRENGTHS = (0., .125, .25, .50, .75, 1.)
EXTERNAL_MASS = .30
OUTPUT = fpb.OUTPUT


def group_key(row):
    # Different devices and filenames often show the same measured amount. Treat each exact
    # class and gram value as one unit even if date tags disagree or are missing.
    return row['food'], str(Decimal(str(row['grams'])).normalize())


def verified_rows():
    stem = 'manifest-labels.json'
    labels, images = (read_json(OUTPUT / name) for name in (stem, 'manifest-images.json'))
    for source in (labels, images):
        if (source['revision'] != fpb.COMMIT or source['dataset'] != fpb.REPOSITORY
                or source['selection_scope'] != 'official training split only'):
            raise ValueError('Only the pinned FPB release training split is supported.')
    names = fpb.class_names()
    annotated = {}
    for row in labels['label_rows']:
        meta = row['label_file']
        if not meta['path'].startswith(f'{fpb.PREFIX}/labels/'):
            raise ValueError('FPB non-training label in the external sample.')
        loc = OUTPUT / 'source-labels' / Path(meta['path']).name
        if not loc.is_file() or row['label_sha256'] != sha256(loc):
            raise ValueError('Missing original FPB label or incorrect SHA-256.')
        raw = fpb.get_file(meta, loc)
        boxes = [list(map(float, line.split())) for line in raw.decode('utf-8').splitlines()]
        valid = [b for b in boxes if names[int(b[0])] == row['food'] and b[5] > 0.]
        if len(valid) != 1 or valid[0][1:5] != row['box'] or valid[0][5] != row['grams']:
            raise ValueError('FPB grams or bounding boxes differ from the original labels.')
        annotated[meta['path']] = row
    observed = defaultdict(list)
    for row in images['rows']:
        meta = row['image_file']
        label = row['label_file']['path']
        if (not meta['path'].startswith(f'{fpb.PREFIX}/images/') or label not in annotated
                or annotated[label]['target_class'] != fpb.CLASSES[row['food']]
                or Path(meta['path']).stem != Path(label).stem
                or any(row[k] != annotated[label][k] for k in ('box', 'food', 'grams', 'label_sha256'))):
            raise ValueError('A published FPB training image is paired with the wrong annotation.')
        loc = OUTPUT / 'source-images' / Path(meta['path']).name
        if not loc.is_file() or row['image_sha256'] != sha256(loc):
            raise ValueError('Missing downloaded FPB photo or incorrect SHA-256.')
        fpb.get_file(meta, loc)
        observed[group_key(row)].append(row)
    if set(observed) != {group_key(row) for row in annotated.values()}:
        raise ValueError('Visual pilot does not cover all conservatively unique label keys.')
    chosen = [min(observed[key], key=lambda x: x['image_file']['path']) for key in sorted(observed)]
    return chosen, {'label_rows': len(annotated), 'photo_rows': len(images['rows']), 'group_count': len(chosen),
                   'class_count': len(set(row['target_class'] for row in chosen)),
                   'group_large_187_g': sum(row['grams'] >= 187. for row in chosen),
                   'class_sizes': dict(Counter(row['target_class'] for row in chosen)),
                   'grouping': 'Conservative shared class and author grams across camera and filename/date; one selected view per key.',
                   'labels_sha256': sha256(OUTPUT / stem), 'images_sha256': sha256(OUTPUT / 'manifest-images.json')}


def crop_for_image(row):
    folder = OUTPUT / 'source-images'
    filename = Path(row['image_file']['path']).name
    with Image.open(BytesIO((folder / filename).read_bytes())) as img:
        px, py, bw, bh = row['box']
        w, h = img.size
        box = (max(0, int((px - bw / 2) * w)), max(0, int((py - bh / 2) * h)),
               min(w, int(np.ceil((px + bw / 2) * w))), min(h, int(np.ceil((py + bh / 2) * h))))
        if not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
            raise ValueError('Invalid external item crop.')
        rgb = img.convert('RGB').crop(box)
        return np.asarray(ImageOps.pad(rgb, (224, 224), method=Image.Resampling.BILINEAR, color=(0, 0, 0)))


def image_bank(data, rows, out):
    stamp = read_json(DINO.with_suffix('.json'))
    checkpoint = sha256(WEIGHT)
    if (stamp['sha256'] != sha256(DINO) or stamp['inputs']['dataset'] != data.fingerprint
            or stamp['inputs']['weights'] != checkpoint):
        raise ValueError('FPB crop encoder differs from the original frozen DINOv2-B crops.')
    proof = {'weights_sha256': checkpoint, 'original_bank_sha256': stamp['sha256'], 'source_sha256': sha256(__file__),
             'external_rows': [row['image_sha256'] for row in rows]}
    file, spec = [out / k for k in ('external-crops.npz', 'external-crops.json')]
    if file.exists() and spec.exists():
        if read_json(spec) != {**proof, 'feature_sha256': sha256(file)}:
            raise ValueError('The cached FPB images differ from the pinned source.')
        with np.load(file, allow_pickle=False) as stored:
            external = stored['crop']
    else:
        model, _ = load_encoder(WEIGHT, common.SEED)
        crops = torch.from_numpy(np.stack([crop_for_image(row) for row in rows]))
        with torch.inference_mode():
            external = torch.cat([model(x)[:, :WIDTH] for x in crops.split(8)]).numpy()
        np.savez_compressed(file, crop=external)
        atomic_json(spec, {**proof, 'feature_sha256': sha256(file)})
    if external.shape != (len(rows), WIDTH) or not np.isfinite(external).all():
        raise ValueError('FPB aligned crop cache is incomplete.')
    with np.load(DINO, allow_pickle=False) as stored:
        original = stored['crop'].reshape(len(data.objects), VIEWS, WIDTH)
    return original, common.unit(external), {**proof, 'feature_sha256': sha256(file)}


def weighted_median(values, log_weight):
    scores = np.column_stack(log_weight)
    weights = np.exp(scores - scores.max(1, keepdims=True))
    all_values = np.exp(np.concatenate(values)).clip(.01, 6000.)
    med = []
    for col in (0, 1):
        order = np.argsort(all_values[:, col])
        cdf = weights[:, order].cumsum(1)
        idx = (cdf < .5 * cdf[:, -1, None]).sum(1).clip(0, len(order) - 1)
        med.append(all_values[order[idx], col])
    return np.column_stack(med).reshape(len(scores) // VIEWS, VIEWS, 2)


def likelihood(control, atoms):
    residual = (control[:, None, (0, 2)] - atoms[None, :, (0, 2)]) / np.array([.46, .50])
    return -.5 * np.square(residual).mean(2)


def external_class(data, rows, auxiliary, fit, query, labels, key):
    selected = [i for i, row in enumerate(rows) if row['target_class'] == data.labels[key]]
    if not selected:
        return None
    model_rgb, external_rgb = auxiliary
    original = common.unit(model_rgb[fit[labels == key]].reshape(-1, WIDTH)).mean(0)
    observed = common.unit(model_rgb[query].reshape(-1, WIDTH)) - original
    external = external_rgb[selected]
    same_class = external - external.mean(0)
    similarity = common.unit(observed) @ common.unit(same_class).T
    return np.log([rows[i]['grams'] for i in selected]), similarity


def forecast(data, banks, mass, sample, auxiliary, fit, held):
    control, class_weights, known, labels, classes = support.similarity_inputs(data, banks, mass, fit, held)
    amounts = {arm: [] for arm in ARMS}
    votes = {arm: [] for arm in ARMS}
    for j, key in enumerate(classes):
        in_domain = known[labels == key]
        origin = likelihood(control, in_domain) + np.log(class_weights[:, j:j + 1].clip(1.e-15))
        extra = external_class(data, sample, auxiliary, fit, held, labels, key) if len(in_domain) >= 2 else None
        for arm in ARMS:
            atoms = None
            if arm != 'matched-original' and extra is not None:
                grams, sim = extra
                log_g = grams.copy()
                if arm.startswith('aligned'):
                    match = np.median(in_domain[:, 2]) - np.median(log_g)
                    log_g += np.clip(match, -.75, .75)
                if arm == 'aligned-upper-tail':
                    log_g = log_g[log_g > np.quantile(in_domain[:, 2], .75)]
                if len(log_g):
                    density = np.median(in_domain[:, :2] - in_domain[:, 2, None], axis=0)
                    atoms = np.column_stack((log_g[:, None] + density, log_g))
            share = EXTERNAL_MASS if atoms is not None else 0.
            amounts[arm].append(in_domain[:, :2])
            votes[arm].append(origin + np.log((1. - share) / len(in_domain)))
            if atoms is not None:
                ext = likelihood(control, atoms) + np.log(class_weights[:, j:j + 1].clip(1.e-15)) + np.log(share)
                if 'visual' in arm:
                    if arm.endswith('reversed'):
                        order = np.argsort(grams)
                        sim = sim[:, order[::-1][np.argsort(order)]]
                    normalized = 5. * sim
                    post = np.exp(normalized - normalized.max(1, keepdims=True))
                    ext += np.log((.25 / len(atoms) + .75 * post / post.sum(1, keepdims=True)).clip(1.e-15))
                else:
                    ext -= np.log(len(atoms))
                amounts[arm].append(atoms[:, :2])
                votes[arm].append(ext)
    return {arm: weighted_median(amounts[arm], votes[arm]) for arm in ARMS}


def choose(data, candidates, anchor, slots, energy):
    baseline = candidates['matched-original']
    target = data.targets[data.train, None]
    rows = np.arange(len(slots))[:, None], slots
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    selected, full = [], []
    for endpoint in (0, 1):
        trials = []
        for arm in ARMS[1:-1]:
            source = candidates[arm][..., endpoint]
            same = baseline[..., endpoint]
            for strength in STRENGTHS:
                check = {'matched': (same, same, source), 'strong': (anchor[..., endpoint], same, source)}
                if endpoint == 1:
                    check['exact_energy'] = energy, same[rows], source[rows]
                results = {}
                for key, (old, a, b) in check.items():
                    revised = common.transfer(old, a, b, strength) if strength else old
                    errors = (np.abs(revised - target[..., endpoint]) - np.abs(old - target[..., endpoint])).mean(1)
                    cohort = [float(errors[group].mean()) for group in folds]
                    results[key] = {'change': float(errors.mean()), 'folds': cohort, 'wins': sum(x < 0 for x in cohort)}
                eligible = not strength or all(v['change'] < 0 and v['wins'] >= 4 for v in results.values())
                trials.append({'arm': arm, 'strength': strength, 'checks': results, 'eligible': eligible,
                               'worst_change': max(v['change'] for v in results.values())})
        selected.append(min((r for r in trials if r['eligible']), key=lambda r: r['worst_change']))
        full.append(trials)
    return selected, full


def run(args):
    torch.set_num_threads(4)
    data = Development.load(common.PREPARED)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows, audit = verified_rows()
    original, external, encoded = image_bank(data, rows, out)
    visual, outline, rgb_sha = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(DENSE, data, WEIGHT_SHA256)
    mass = training_mass(data)
    strong, slots, energy = current.updated_reference(data)
    anchor = current.ANCHOR
    plan = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'seed': common.SEED,
            'fpb_audit': audit, 'encoding': encoded, 'anchor_sha256': sha256(anchor),
            'original_dino_sha256': rgb_sha, 'geometry_sha256': stamp['features_sha256'], 'arms': list(ARMS),
            'external_mass': EXTERNAL_MASS, 'images_per_prediction': 1, 'test_evaluations': 0,
            'groups': [{k: row[k] for k in ('food', 'target_class', 'grams', 'image_sha256', 'label_sha256')} for row in rows]}
    spec, lock, archive, results = [out / k for k in ('plan.json', 'training-lock.json', 'training-oof.npz', 'results.json')]
    bank = visual, outline, geometry
    auxiliary = original, external
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(spec, plan)
        predictions = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ARMS}
        partitions = []
        for fit, held in data.folds(common.SEED):
            out_values = forecast(data, bank, mass, rows, auxiliary, fit, held)
            for name, values in out_values.items():
                predictions[name][np.searchsorted(data.train, held)] = values
            partitions.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'FPB measured portions fold {len(partitions)}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in predictions.values()):
            raise ValueError('Expected one OOF estimate per original training RGB.')
        chosen, trials = choose(data, predictions, strong, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **predictions)
        score = {name: metrics(data, values, data.train) for name, values in predictions.items()}
        atomic_json(lock, {'plan_sha256': sha256(spec), 'archive_sha256': sha256(archive), 'metrics': score,
                           'partitions': partitions, 'chosen': chosen, 'trials': trials,
                           'development_evaluations': 0, 'test_evaluations': 0})
        print({name: value['selection_score'] for name, value in score.items()}, chosen, flush=True)
        return

    locked = read_json(lock)
    if read_json(spec) != plan or locked['plan_sha256'] != sha256(spec) or locked['archive_sha256'] != sha256(archive):
        raise ValueError('The train-only FPB lock changed.')
    if not any(r['strength'] for r in locked['chosen']):
        print('No nonzero FPB correction passed the training gate. Development evaluation skipped.', flush=True)
        return
    if results.exists():
        raise FileExistsError(results)
    candidates = forecast(data, bank, mass, rows, auxiliary, data.train, data.val)
    unchanged = open_ledger(anchor, data)
    pred = unchanged.copy()
    for idx, rule in enumerate(locked['chosen']):
        if rule['strength']:
            matched = candidates['matched-original'][..., idx]
            value = candidates[rule['arm']][..., idx]
            pred[..., idx] = common.transfer(unchanged[..., idx], matched, value, rule['strength'])
    path = out / 'locked-predictions.csv'
    save_predictions(path, data, pred, data.val)
    np.testing.assert_array_equal(open_ledger(path, data), pred)
    result = {'baseline': metrics(data, unchanged, data.val), 'candidate': metrics(data, pred, data.val),
              'paired': paired(data, unchanged, pred), 'ledger_sha256': sha256(path),
              'training_lock_sha256': sha256(lock), 'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(results, result)
    print(f"Locked FPB development score {result['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
