"""Compare a frozen single-image residual head with and without a train-only teacher."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25_crossfit import MOGE, OUTPUT as CROSSFIT
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED, load_index
from .metafood3d_v2_dino_large import OUTPUT as DINO_OUTPUT
from .metafood3d_v2_seed7_density_gate import inputs as verified_oof_inputs
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


SEED = 7
RESEARCH = Path('research/portionnet')
OUTPUT = RESEARCH / 'metafood3d-v2-seed7-view-distill-v1'
CACHE = DINO_OUTPUT / 'dinov2-large-features.npz'
ANCHOR = RESEARCH / 'metafood3d-v2-break25-weight-average-v1/four-full-frame--encoder-only--factor_quarter_current.csv'
EPOCHS = 18
BATCH = 128
TEACHER_WEIGHT = .35
STUDENT_WEIGHT = .25
MAX_DELTA = .65
DINO_GROUPS = ('crop', 'full', 'parts')


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1.e-6)


def load_features(data):
    stamp = read_json(CACHE.with_suffix('.json'))
    source = stamp['inputs']
    manifest = load_index(data.root)
    # The frozen cache stores train/dev images consecutively, skipping rows of the full RGB cache.
    development_rows = [row for row in manifest['objects'] if row['split'] in ('train', 'val')]
    indices = np.array([row['first_view'] for row in development_rows])[:, None] + np.arange(VIEWS)
    if (source['dataset'] != data.fingerprint or stamp['sha256'] != sha256(CACHE)
            or source['views'] != indices.size or source['test_views'] != 0
            or source['full_rgb_sha256'] != manifest['cache_sha256']['rgb.npy']
            or source['inference_images_per_row'] != 1 or not np.array_equal(indices, data.view_indices)):
        raise ValueError('The signed DINOv2 cache does not match the original RGB identity order.')
    with np.load(CACHE, allow_pickle=False) as archive:
        features = []
        for key in DINO_GROUPS:
            value = np.asarray(archive[key], np.float32)
            if value.shape != (indices.size, 1024) or not np.isfinite(value).all():
                raise ValueError(f'Invalid signed DINOv2 array {key}.')
            value = value.reshape(len(data.objects), VIEWS, -1)
            average_norm = np.linalg.norm(value[data.train], axis=-1).mean()
            features.append(value / max(float(average_norm), 1.e-6))
    _, shape, base = verified_oof_inputs(data)
    return features, shape, np.asarray(base, np.float32)


def multi_view_teacher(data, train_features, train_shape, base):
    # This function receives only training objects and returns one held-object target per object.
    count = len(data.train)
    if any(x.shape[:2] != (count, VIEWS) for x in (*train_features, train_shape, base)):
        raise ValueError('Teacher inputs must contain all RGB views of training objects only.')
    embeddings = [unit(x.mean(1)) for x in train_features]
    cosine = np.asarray(np.mean([x @ x.T for x in embeddings], axis=0), dtype=np.float64).clip(-1., 1.)
    rgb_kernel = .50 * cosine + .35 * np.exp(-3. * (1. - cosine))
    object_shape = np.median(train_shape, axis=1).astype(np.float64)
    targets = np.log(data.targets[data.train].astype(np.float64).clip(1.e-3))
    teacher = np.empty_like(targets)
    seen = np.zeros(count, dtype=bool)
    proofs = []
    for fit, held in data.folds(SEED):
        fi = np.searchsorted(data.train, fit)
        hi = np.searchsorted(data.train, held)
        if (np.intersect1d(fit, held).size or seen[hi].any() or not np.array_equal(data.train[fi], fit)
                or not np.array_equal(data.train[hi], held) or len(fit) + len(held) != count):
            raise ValueError('Teacher folds must partition training objects and isolate held objects.')
        fit_shape = train_shape[fi].reshape(-1, train_shape.shape[-1])
        outline = ((object_shape - fit_shape.mean(0)) / fit_shape.std(0).clip(.05)).clip(-6., 6.)
        norms = np.square(outline).sum(1)
        distance = (norms[:, None] + norms[None] - 2 * outline @ outline.T).clip(0.) / outline.shape[1]
        kernel = rgb_kernel + .15 * np.exp(-.5 * distance)
        center = targets[fi].mean(0)
        weights = np.linalg.solve(kernel[np.ix_(fi, fi)] + .30 * np.eye(len(fi)), targets[fi] - center)
        teacher[hi] = center + kernel[np.ix_(hi, fi)] @ weights
        seen[hi] = True
        proofs.append({'fit_training_objects': fit.tolist(), 'held_training_objects': held.tolist()})
    if not seen.all():
        raise RuntimeError('Teacher OOF outputs do not cover all training objects.')
    median = np.median(np.log(base.clip(1.e-3)), axis=1)
    return np.exp(.5 * teacher + .5 * median).astype(np.float32), proofs


def image_features(features, shape, objects):
    parts = [x[objects].reshape(len(objects) * VIEWS, -1) * np.sqrt(1024.) for x in features]
    parts.append(shape[objects].reshape(len(objects) * VIEWS, -1))
    return torch.from_numpy(np.concatenate(parts, axis=1).astype(np.float32))


class SingleImageHead(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(dimension + 2, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.10))
        self.delta = nn.Linear(128, 2)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, image, anchor, scale):
        if image.ndim != 2 or anchor.shape != (len(image), 2):
            raise ValueError('Each row requires one RGB feature vector and the same image anchor.')
        normalized_anchor = (anchor / scale).clamp_min(1.e-3).log()
        correction = MAX_DELTA * self.delta(self.hidden(torch.cat((image, normalized_anchor), dim=-1))).tanh()
        return (anchor / scale) * correction.exp()


def weighted_error(predicted, target):
    absolute = F.smooth_l1_loss(predicted, target, beta=.14)
    log = F.smooth_l1_loss(predicted.clamp_min(1.e-3).log(), target.clamp_min(1.e-3).log(), beta=.20)
    return absolute + .25 * log


def train_head(inputs, anchors, targets, teacher, scale, weight):
    seed_everything(SEED)
    shuffle = torch.Generator().manual_seed(SEED)
    model = SingleImageHead(inputs.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=4.e-4, weight_decay=.015)
    history = []
    for epoch in range(EPOCHS):
        model.train()
        monitor = []
        for rows in torch.randperm(len(inputs), generator=shuffle).split(BATCH):
            prediction = model(inputs[rows], anchors[rows], scale)
            truth = weighted_error(prediction, targets[rows])
            distill = weighted_error(prediction, teacher[rows])
            loss = truth + weight * distill
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            monitor.append((truth.item(), distill.item()))
        average = np.mean(monitor, axis=0).tolist()
        history.append({'epoch': epoch + 1, 'supervised_loss': average[0], 'teacher_loss': average[1]})
    return model.eval(), history


@torch.inference_mode()
def infer(model, inputs, anchors, scale):
    return torch.cat([model(x, a, scale) * scale for x, a in zip(inputs.split(256), anchors.split(256), strict=True)])


def run(output):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = Development.load(PREPARED)
    output.mkdir(parents=True, exist_ok=True)
    locked = {'seed': SEED, 'dataset': data.fingerprint, 'seed_applies_to': ['teacher_folds', 'student', 'bootstrap'],
              'epochs': EPOCHS, 'batch': BATCH, 'distillation_weights': [0., TEACHER_WEIGHT],
              'anchor_weight': 1. - STUDENT_WEIGHT, 'student_weight': STUDENT_WEIGHT,
              'teacher': 'equal log blend of fixed aggregate DINOv2-L ridge OOF and median of existing crop MoGe OOF predictions',
              'teacher_training_images_per_object': VIEWS, 'student_inference_images_per_row': 1,
              'train_objects': len(data.train), 'dev_objects': len(data.val), 'reserve_test_evaluations': 0,
              'source_sha256': sha256(Path(__file__)), 'input_sha256': {str(p): sha256(p) for p in
                         (CACHE, MOGE, CROSSFIT / 'training-oof.npz', ANCHOR)}}
    atomic_json(output / 'protocol.json', locked)
    features, shape, base = load_features(data)
    teacher, proofs = multi_view_teacher(data, [x[data.train] for x in features], shape[data.train], base)
    atomic_json(output / 'teacher-folds.json', proofs)
    np.savez(output / 'training-teacher-oof.npz', ids=data.train, prediction=teacher)
    train_shape = shape[data.train].reshape(-1, shape.shape[-1])
    shape = ((shape - train_shape.mean(0)) / train_shape.std(0).clip(.05)).clip(-6., 6.)
    scale = torch.as_tensor(data.targets[data.train].mean(0))
    train_inputs = image_features(features, shape, data.train)
    train_anchor = torch.from_numpy(base.reshape(-1, 2))
    train_target = (torch.from_numpy(data.targets[data.train]).repeat_interleave(VIEWS, 0) / scale)
    train_teacher = (torch.from_numpy(teacher).repeat_interleave(VIEWS, 0) / scale)
    arms = {}
    for name, weight in [('no-distill', 0.), ('view-distill', TEACHER_WEIGHT)]:
        model, history = train_head(train_inputs, train_anchor, train_target, train_teacher, scale, weight)
        atomic_checkpoint(output / f'{name}.pt', {'model': model.state_dict(), 'scale': scale, 'teacher_weight': weight})
        atomic_json(output / f'{name}-training.json', history)
        print(f'{name} frozen after {EPOCHS} training epochs.', flush=True)
        arms[name] = model

    reference = open_ledger(ANCHOR, data)
    dev_inputs = image_features(features, shape, data.val)
    dev_anchor = torch.from_numpy(reference.reshape(-1, 2).astype(np.float32))
    results = {'incumbent': metrics(data, reference, data.val), 'arms': {}, 'protocol': locked,
               'teacher_oof': metrics(data, np.repeat(teacher[:, None], VIEWS, axis=1), data.train),
               'training_oof_anchor': metrics(data, base, data.train)}
    ensembles = {}
    for name, model in arms.items():
        raw = infer(model, dev_inputs, dev_anchor, scale).numpy().reshape(len(data.val), VIEWS, 2)
        # Altering unrelated rows cannot affect the same image's inference result.
        same_image = infer(model, dev_inputs[:1], dev_anchor[:1], scale).numpy()[0]
        np.testing.assert_allclose(raw[0, 0], same_image, rtol=1.e-6, atol=1.e-4)
        prediction = (1. - STUDENT_WEIGHT) * reference + STUDENT_WEIGHT * raw
        ensembles[name] = prediction
        for kind, values in [('raw', raw), ('ensemble', prediction)]:
            save_predictions(output / f'{name}-{kind}.csv', data, values, data.val)
        results['arms'][name] = {'raw': metrics(data, raw, data.val), 'ensemble': metrics(data, prediction, data.val),
                                 'paired_ensemble_vs_incumbent': paired(data, reference, prediction),
                                 'isolated_image_replay': True}
    results['paired_distill_vs_no_distill'] = paired(data, ensembles['no-distill'], ensembles['view-distill'])
    results['outputs_sha256'] = {path.name: sha256(path) for path in output.iterdir() if path.suffix in ('.pt', '.csv', '.npz')}
    atomic_json(output / 'summary.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)


if __name__ == '__main__':
    main()
