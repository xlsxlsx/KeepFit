"""Cross-fit signal from RGB encoder amplitude lost by cosine normalization."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase3_view_kernel as ref
from . import metafood3d_v2_seed7_depthpro_compare as bank_io
from . import metafood3d_v2_seed7_irclip_compare as irclip
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-member-v1/activation-amplitude'
CONTRASTS = (('baseline', 'amplitude'), ('amplitude', 'joint-physical'),
             ('baseline', 'joint-physical'), ('baseline', 'scale-extrapolation'))
STRENGTHS = (0., .125, .25, .5, .75, 1.)


def features_for(bank):
    norm = []
    spectral = []
    for crop, full, parts in bank:
        stack = np.stack((crop, full, parts), axis=-2)
        sq = np.square(stack)
        l2 = np.log(sq.mean(-1).clip(1.e-10)) / 2.
        l1 = np.log(np.abs(stack).mean(-1).clip(1.e-10))
        concentration = np.log(np.square(sq).mean(-1).clip(1.e-10)) - 4. * l2
        norm.append(np.concatenate((l2, l2[..., [1, 2]] - l2[..., :1]), axis=-1))
        spectral.append(np.concatenate((l2 - l1, concentration), axis=-1))
    return np.concatenate(norm, axis=-1), np.concatenate(spectral, axis=-1)


def within_fit(array, fit):
    x = array[fit]
    midpoint = np.median(x, axis=(0, 1))
    interval = np.quantile(x.reshape(-1, x.shape[-1]), [.15, .85], axis=0)
    spread = (interval[1] - interval[0]).clip(.01)
    return ((array - midpoint) / spread).astype(np.float32)


def predict(data, features, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('A held RGB image cannot train its own amplitude calibration.')
    rgb, outline, geometry, absolute, spectral = features
    visual = common.visual_kernel(rgb, fit, held)
    shape = common.physical_kernel(outline, fit, held)
    geo = common.physical_kernel(geometry, fit, held)
    normalized = within_fit(absolute, fit)
    amp = common.physical_kernel(normalized, fit, held)
    spec = common.physical_kernel(spectral, fit, held)
    # In the extrapolation control, preserve a separate linear amplitude
    # slope. RBF-like similarity alone tends to shrink beyond fit support.
    fit_x, held_x = np.median(normalized[fit], axis=1), normalized[held].reshape(len(held) * VIEWS, -1)
    scale = fit_x.shape[-1]
    linear = fit_x @ fit_x.T / scale, held_x @ fit_x.T / scale
    kernels = {name: [] for name in ('baseline', 'amplitude', 'joint-physical', 'scale-extrapolation')}
    for i in (0, 1):
        base = visual[i] + .4 * shape[i] + common.GEO_WEIGHT * geo[i]
        proxies = .22 * amp[i] + .12 * spec[i]
        kernels['baseline'].append(base)
        kernels['amplitude'].append(base + proxies)
        kernels['joint-physical'].append(base + proxies + .25 * amp[i] * (.5 * geo[i] + .5 * shape[i]))
        kernels['scale-extrapolation'].append(base + .35 * linear[i])

    forecast = {}
    truth = np.log1p(data.targets[fit].astype(np.float64))
    for key, (a, b) in kernels.items():
        value, _ = common.readout(a, b, truth)
        forecast[key] = np.expm1(value.clip(0., 9.3)).reshape(len(held), VIEWS, 2)
    return forecast


def select(data, grouped, strong, slots, strongest_energy):
    truth = data.targets[data.train, None]
    subsets = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    three = np.arange(len(data.train))[:, None], slots
    rows = [[], []]
    for j in (0, 1):
        for control, arm in CONTRASTS:
            base, candidate = grouped[control][..., j], grouped[arm][..., j]
            for strength in STRENGTHS:
                settings = [(base, base, candidate), (strong[..., j], base, candidate)]
                if j == 1:
                    settings.append((strongest_energy, base[three], candidate[three]))
                evidence = []
                for before, from_pred, to_pred in settings:
                    after = common.transfer(before, from_pred, to_pred, strength) if strength else before
                    delta = (np.abs(after - truth[..., j]) - np.abs(before - truth[..., j])).mean(1)
                    fold = [float(delta[positions].mean()) for positions in subsets]
                    evidence.append({'delta': float(delta.mean()), 'folds': fold, 'wins': sum(x < 0. for x in fold)})
                worst = max(x['delta'] for x in evidence)
                rows[j].append({'arm': arm, 'control': control, 'strength': strength, 'evidence': evidence,
                                'eligible': strength == 0. or (worst < 0. and min(x['wins'] for x in evidence) >= 4),
                                'worst_delta': worst})
    return [min((r for r in values if r['eligible']), key=lambda r: r['worst_delta']) for values in rows], rows


def run(stage):
    data = Development.load(common.PREPARED)
    (rgb, outline, geo), feature_meta = bank_io.inputs(data)
    underlying, ir_meta = irclip.verify_features(data, irclip.IR_FEATURES, 1024)
    amplitude, spectral = features_for((rgb, underlying))
    features = rgb, outline, geo, amplitude, spectral
    strong, slots, energy, references = ref.strong_reference(data)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'source_sha256': sha256(__file__), 'input': feature_meta,
            'ir_clip_sha256': ir_meta['sha256'], 'references': references, 'anchor': sha256(ref.ANCHOR),
            'amplitude_dim': amplitude.shape[-1], 'spectral_dim': spectral.shape[-1],
            'test_evaluations': 0, 'images_per_inference': 1}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan_path, lock_path, source = (OUTPUT / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        atomic_json(plan_path, plan)
        names = {name for pair in CONTRASTS for name in pair}
        training = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in sorted(names)}
        for fold, (fit, held) in enumerate(data.folds(common.SEED), 1):
            predictions = predict(data, features, fit, held)
            for name, value in predictions.items():
                training[name][np.searchsorted(data.train, held)] = value
            print(f'Activation-amplitude fold {fold}/5.', flush=True)
        if not all(np.isfinite(r).all() for r in training.values()):
            raise ValueError('Training calibration has missing RGB rows.')
        selected, sweep = select(data, training, strong, slots, energy)
        np.savez_compressed(source, ids=data.train, images=data.view_indices[data.train], **training)
        summary = {k: metrics(data, value, data.train) for k, value in training.items()}
        atomic_json(lock_path, {'plan': sha256(plan_path), 'oof': sha256(source), 'selected': selected,
                               'trials': sweep, 'training_metrics': summary, 'development_evaluations': 0})
        print([(x['arm'], x['strength']) for x in selected], flush=True)
        return

    lock = read_json(lock_path)
    if read_json(plan_path) != plan or sha256(plan_path) != lock['plan'] or sha256(source) != lock['oof']:
        raise ValueError('Prior calibration could not be authenticated.')
    baseline = open_ledger(ref.ANCHOR, data)
    result = {'baseline': metrics(data, baseline, data.val), 'training_lock_sha256': sha256(lock_path),
              'test_evaluations': 0, 'development_evaluations': int(any(x['strength'] for x in lock['selected']))}
    if result['development_evaluations']:
        new = baseline.copy()
        candidates = predict(data, features, data.train, data.val)
        for j, row in enumerate(lock['selected']):
            if row['strength']:
                new[..., j] = common.transfer(new[..., j], candidates[row['control']][..., j],
                                              candidates[row['arm']][..., j], row['strength'])
        ledger = OUTPUT / 'locked-amplitude.csv'
        save_predictions(ledger, data, new, data.val)
        replay = open_ledger(ledger, data)
        np.testing.assert_array_equal(replay, new)
        result.update(candidate=metrics(data, replay, data.val), paired=paired(data, baseline, replay), ledger_sha256=sha256(ledger))
    atomic_json(OUTPUT / 'results.json', result)
    print(f"Amplitude composite {result.get('candidate', result['baseline'])['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    torch.set_num_threads(3)
    run(parser.parse_args().stage)
