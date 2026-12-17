"""Export and use the fitted UniDepth-free calibration with NumPy and single-image features."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np


VISUAL_WEIGHTS = (.50, .25, .25)
NUMERIC_WEIGHTS = (.40, .30, .25)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1.e-6)


class NumericKernel:
    def __init__(self, known, pool):
        width = known.shape[-1]
        values = known.reshape(-1, width)
        if not pool:
            values = values.astype(np.float64)
        low, center, high = np.quantile(values, (.05, .5, .95), axis=0)
        if pool:
            low, center, high = (x.astype(np.float32) for x in (low, center, high))
        self.center = center
        self.spread = ((high - low) / 3.2897).clip(.025)
        self.references = self.normalize(known if pool else values)
        if pool:
            self.references = np.median(self.references, axis=1)

    def normalize(self, data):
        return ((data - self.center) / self.spread).clip(-5., 5.)

    def predict(self, features):
        x, y = self.normalize(features), self.references
        dot = x @ y.T / x.shape[1]
        distance = (np.square(x).mean(1, keepdims=True) + np.square(y).mean(1) - 2. * dot).clip(0.)
        return .25 * dot + np.exp(-.65 * distance)


class VisualKernel:
    def __init__(self, known, pool):
        if pool:
            self.center = known.mean((0, 1))
            self.references = unit(known.mean(1) - self.center)
        else:
            values = known.reshape(-1, known.shape[-1]).astype(np.float64)
            self.center = values.mean(0)
            self.references = unit(values - self.center)

    def predict(self, features):
        cosine = unit(features - self.center) @ self.references.T
        return cosine + np.exp(3. * (cosine - 1.))


class FittedCorrection:
    """The state is learned offline. Each query uses Phase 4 outputs of the same RGB only."""

    def __init__(self, state_path):
        with np.load(state_path, allow_pickle=False) as state:
            rgb = [state[f'rgb_{i}'] for i in range(3)]
            numeric = [state[f'numeric_{i}'] for i in range(3)]
            self.student_rgb = [VisualKernel(x, False) for x in rgb]
            self.student_geometry = [NumericKernel(x, False) for x in numeric]
            self.readout_rgb = [VisualKernel(x, True) for x in rgb]
            self.readout_geometry = [NumericKernel(x, True) for x in numeric]
            self.estimated_geometry = NumericKernel(state['reference_descriptors'], True)
            self.descriptor_low, self.descriptor_high = state['range']
            self.descriptor_center = state['descriptor_center']
            self.coefficients = [state['geometry_coefficients'], state['visual_coefficients']]
            self.volume_coefficients = state['volume_coefficients']
            self.volume_center = state['volume_center']
            self.adjustment = float(state['adjustment'])
            self.threshold = float(state['threshold'])
            self.suppress_small_upward = bool(state['suppress_small_upward'])

    def predict(self, prior, rgb, numeric):
        """Return nonnegative volume in mL for one image or a batch of independent images."""
        prior = np.asarray(prior, dtype=np.float64)
        rgb = [np.atleast_2d(x) for x in rgb]
        numeric = [np.atleast_2d(x) for x in numeric]
        if (prior.ndim > 1 or len(rgb) != 3 or len(numeric) != 3 or np.any(prior < 0.)
                or not all(len(x) == prior.size and np.isfinite(x).all() for x in [prior.reshape(-1), *rgb, *numeric])):
            raise ValueError('Each finite feature row needs one nonnegative Phase 4 volume.')
        student = sum(model.predict(x) / len(numeric) for model, x in zip(self.student_geometry, numeric, strict=True))
        visual = sum(weight * model.predict(x) for weight, model, x in zip(VISUAL_WEIGHTS, self.student_rgb, rgb, strict=True))
        readout = sum(weight * model.predict(x) for weight, model, x in zip(VISUAL_WEIGHTS, self.readout_rgb, rgb, strict=True))
        for weight, model, x in zip(NUMERIC_WEIGHTS, self.readout_geometry, numeric, strict=True):
            readout = readout + weight * model.predict(x)
        no_correction = (readout @ self.volume_coefficients[0] + self.volume_center).clip(0., 9.3)
        shifts = []
        for kernel, coefficients in zip((student, student + visual), self.coefficients, strict=True):
            descriptor = (kernel @ coefficients + self.descriptor_center).clip(self.descriptor_low, self.descriptor_high)
            enhanced = readout + .3 * self.estimated_geometry.predict(descriptor)
            delta = (enhanced @ self.volume_coefficients[1] + self.volume_center).clip(0., 9.3) - no_correction
            shifts.append(np.where(descriptor[..., -1] > 0., delta.clip(-.5, .5), 0.))
        first, second = shifts
        agreed = (first * second) > 0.
        step = np.sign(first) * np.minimum(np.abs(first), np.abs(second))
        if self.suppress_small_upward:
            agreed &= (step < 0.) | (prior > self.threshold)
        refined = np.maximum(0., np.expm1(np.log1p(prior) + self.adjustment * step))
        result = np.where(agreed, refined, prior)
        return float(result[0]) if prior.ndim == 0 else result


def coefficients(gram, values, penalty):
    gram = gram.astype(np.float64, copy=True)
    gram.flat[::len(gram) + 1] += penalty
    return np.linalg.solve(gram, values - values.mean(0))


def export_and_verify(output):
    from . import metafood3d_v2_phase6_simplify as original
    from . import metafood3d_v2_phase6_simplify_agreement as experiment
    from .common import atomic_json, read_json, sha256

    data = original.Development.load(original.teacher.common.PREPARED)
    slots, bank, depth, measured, _, _, _ = original.read_sources(data)
    rule = read_json(experiment.OUTPUT / 'training-lock.json')
    if rule['plan']['source_sha256'] != sha256(experiment.__file__):
        raise ValueError('The agreement rule changed.')
    known = original.first_four(bank, data.train, slots, depth)
    rgb, *numeric = known
    gram = original.volume_kernels(known, known)[0]
    geo = original.teacher.kernels.numeric_kernel(measured, measured)[0]
    target = np.log1p(data.targets[data.train, 0].astype(np.float64))
    descriptors = measured.reshape(-1, measured.shape[-1])
    models = {}
    for name, (_, visual, penalty) in zip(('geometry', 'visual'), experiment.STUDENTS, strict=True):
        student = original.image_kernel(known, known, visual)[0]
        models[f'{name}_coefficients'] = coefficients(student, descriptors, penalty)
    arrays = {**models, 'reference_descriptors': measured, 'descriptor_center': descriptors.mean(0),
              'range': np.quantile(descriptors, (.01, .99), axis=0), 'volume_center': target.mean(),
              'volume_coefficients': np.stack([coefficients(g, target, original.teacher.common.PENALTY) for g in (gram, gram + .3 * geo)]),
              'adjustment': original.TEACHER_STRENGTH * rule['choice']['strength'], 'threshold': rule['volume_mean_ml'],
              'suppress_small_upward': rule['choice']['rule'] == 'agreement-no-small-upward'}
    for i, (visual, geometry) in enumerate(zip(rgb, numeric, strict=True)):
        arrays.update({f'rgb_{i}': visual, f'numeric_{i}': geometry})
    output.mkdir(parents=True, exist_ok=True)
    state = output / 'fitted-correction.npz'
    np.savez_compressed(state, **arrays)
    model = FittedCorrection(state)

    dev_slots = np.tile(np.arange(original.VIEWS), (len(data.val), 1))
    depth, _ = original.teacher.depthpro.read_features(data, 'dev', data.val, dev_slots)
    visual, *numeric = original.first_four(bank, data.val, dev_slots, depth)
    rows = [x.reshape(-1, x.shape[-1]) for x in [*visual, *numeric]]
    baseline = original.open_ledger(original.teacher.current.ANCHOR, data)[..., 0].ravel()
    expected = original.open_ledger(experiment.OUTPUT / 'locked-predictions.csv', data)[..., 0].ravel()
    estimate = model.predict(baseline, rows[:3], rows[3:])
    np.testing.assert_allclose(estimate, expected, rtol=0., atol=.001)
    individual = []
    start = perf_counter()
    for i, base in enumerate(baseline):
        individual.append(model.predict(base, [x[i] for x in rows[:3]], [x[i] for x in rows[3:]]))
    seconds = perf_counter() - start
    individual = np.asarray(individual)
    np.testing.assert_allclose(individual, expected, rtol=0., atol=.001)
    report = {'state_size_bytes': state.stat().st_size, 'state_sha256': sha256(state),
              'runtime_source_sha256': sha256(__file__), 'input_images': len(expected), 'test_images': 0,
              'unidepth_checkpoint_required': False, 'calibration_numpy_only': True,
              'max_abs_diff_batch_ml': float(np.abs(estimate - expected).max()),
              'max_abs_diff_single_image_ml': float(np.abs(individual - expected).max()),
              'min_single_image_ml': float(individual.min()), 'max_single_image_ml': float(individual.max()),
              'cpu_correction_only_ms_per_image': seconds / len(expected) * 1000.}
    atomic_json(output / 'runtime-verification.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    export_and_verify(parser.parse_args().output)
