"""Test training-only weighting by agreement between independent physical label channels."""

import argparse
from types import SimpleNamespace

import numpy as np

from . import metafood3d_v2_phase4_shape as shape
from . import metafood3d_v2_phase5_unidepth_reference as latest
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under25_macros import workbook_macros
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-phase5-label-consistency-v1'
ARMS = ('uniform', 'physical', 'class-consistency', 'both')
STRENGTHS = (0., .125, .25, .5, .75, 1.)


def label_channels(data):
    macros, source = workbook_macros(SimpleNamespace(data=data))
    mass = training_mass(data)[data.train].astype(np.float64)
    volume, energy = data.targets[data.train].astype(np.float64).T
    xyz, geom_sha = shape.point_targets(data)
    conventional_kcal = macros @ np.array([4., 9., 4.])
    signed = np.column_stack((np.log(mass / volume), np.log(energy / mass),
                              np.log((conventional_kcal + 1.) / (energy + 1.)), np.log(volume) - xyz[data.train, 1]))
    if not np.isfinite(signed).all():
        raise ValueError('Independent training channels must be finite.')
    audit = {'workbook_sha256': source, 'training_only_point_cloud_sha256': geom_sha,
             'source_different_endpoints': ['weighed g', 'reported mL', 'reported kcal', 'macronutrient grams', 'native point-cloud volume']}
    return signed, audit


def centered(values, labels):
    residue = np.zeros_like(values)
    for label in np.unique(labels):
        here = labels == label
        if here.sum() >= 3:
            local = values[here]
            residue[here] = local - np.median(local, axis=0)
    return residue


def training_weights(values, classes):
    dm, kg, macros, _ = values.T
    # Broad physical limits precede inspection of any evaluation split.
    bad_volume = np.maximum(dm - np.log(2.2), np.log(.08) - dm).clip(0.)
    bad_kcal = np.maximum(kg - np.log(9.5), np.abs(macros) - .30).clip(0.)
    mismatch = np.abs(centered(values, classes))
    local_volume = np.maximum(mismatch[:, 0] - .45, mismatch[:, 3] - .75).clip(0.)
    local_kcal = np.maximum(mismatch[:, 1] - .55, 3. * mismatch[:, 2] - .18).clip(0.)
    physical = np.column_stack((bad_volume, bad_kcal))
    local = np.column_stack((local_volume, local_kcal))
    return {'uniform': np.ones_like(physical), 'physical': np.exp(-1.5 * physical).clip(.10, 1.),
            'class-consistency': np.exp(-local).clip(.10, 1.), 'both': np.exp(-1.5 * physical - local).clip(.10, 1.)}


def forecast(data, bank, channels, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Fold fitting and label-weighting require disjoint original specimens.')
    rgb, outline, geometry = bank
    g, q = common.visual_kernel(rgb, fit, query)
    for descriptor, factor in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        a, b = common.physical_kernel(descriptor, fit, query)
        g, q = g + factor * a, q + factor * b
    y = np.log1p(data.targets[fit].astype(np.float64))
    result, detail = {}, {}
    local = np.searchsorted(data.train, fit)
    for key, weights in training_weights(channels[local], data.classes[fit]).items():
        estimates = []
        for j, w in enumerate(weights.T):
            gram = g.astype(np.float64)
            gram.flat[::len(gram) + 1] += common.PENALTY / w
            center = np.average(y[:, j], weights=w)
            estimate = center + q @ np.linalg.solve(gram, y[:, j] - center)
            estimates.append(np.expm1(estimate.clip(0., 9.3)))
        result[key] = np.column_stack(estimates).reshape(len(query), VIEWS, 2)
        detail[key] = (weights < .999).sum(0).tolist()
    return result, detail


def screen(data, panel, strong, slots, energy):
    truth = data.targets[data.train, None]
    foldset = [np.searchsorted(data.train, q) for _, q in data.folds(common.SEED)]
    exact = np.arange(len(slots))[:, None], slots
    picked, evidence = [], []
    for j in (0, 1):
        trial = []
        before = panel['uniform'][..., j]
        for name in ARMS[1:]:
            after = panel[name][..., j]
            for strength in STRENGTHS:
                refs = {'matched': (before, before, after), 'strong': (strong[..., j], before, after)}
                if j == 1:
                    refs['exact'] = energy, before[exact], after[exact]
                proof = {}
                for key, (old, a, b) in refs.items():
                    new = common.transfer(old, a, b, strength) if strength else old
                    delta = (np.abs(new - truth[..., j]) - np.abs(old - truth[..., j])).mean(1)
                    folds = [float(delta[f].mean()) for f in foldset]
                    proof[key] = {'change': float(delta.mean()), 'fold_delta': folds, 'wins': sum(x < 0 for x in folds)}
                eligible = not strength or all(r['change'] < 0 and r['wins'] >= 4 for r in proof.values())
                trial.append({'arm': name, 'strength': strength, 'eligible': eligible,
                              'worst': max(r['change'] for r in proof.values()), 'evidence': proof})
        picked.append(min((r for r in trial if r['eligible']), key=lambda r: r['worst']))
        evidence.append(trial)
    return picked, evidence


def run(args):
    data = Development.load(common.PREPARED)
    bank_rgb, outline, signature = common.rgb_inputs(data)
    geometry, stamped = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = bank_rgb, outline, geometry
    labels, provenance = label_channels(data)
    strong, slots, energy = latest.updated_reference(data)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'seed': common.SEED, 'images_per_prediction': 1,
            'test_evaluations': 0, 'anchor_sha256': sha256(latest.ANCHOR), 'training_labels': provenance,
            'rgb_sha256': signature, 'geometry_sha256': stamped['features_sha256'], 'outline_sha256': sha256(common.FOREGROUND),
            'variants': list(ARMS), 'strengths': list(STRENGTHS)}
    protocol, lock, archive = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(protocol, plan)
        evidence = []
        oof = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ARMS}
        for fit, held in data.folds(common.SEED):
            scored, downweighted = forecast(data, bank, labels, fit, held)
            for name, value in scored.items():
                oof[name][np.searchsorted(data.train, held)] = value
            evidence.append({'fit': fit.tolist(), 'held': held.tolist(), 'downweighted_training_count': downweighted})
            print(f'Label consistency fold {len(evidence)}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in oof.values()):
            raise ValueError('Missing original RGB predictions in training folds.')
        picks, candidates = screen(data, oof, strong, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **oof)
        mae = {arm: np.abs(out - data.targets[data.train, None]).mean((0, 1)).tolist() for arm, out in oof.items()}
        atomic_json(lock, {'plan_sha256': sha256(protocol), 'oof_sha256': sha256(archive), 'selected': picks,
                          'candidates': candidates, 'folds': evidence, 'mae_ml_kcal': mae, 'development_evaluations': 0,
                          'test_evaluations': 0})
        print(mae, [(r['arm'], r['strength']) for r in picks], flush=True)
        return

    signed = read_json(lock)
    if read_json(protocol) != plan or signed['plan_sha256'] != sha256(protocol) or signed['oof_sha256'] != sha256(archive):
        raise ValueError('Original label weighting plan or training archive changed.')
    if not any(x['strength'] for x in signed['selected']):
        print('Training selected zero weight.', flush=True)
        return
    final = output / 'results.json'
    if final.exists():
        raise FileExistsError(final)
    estimates, metrics_fit = forecast(data, bank, labels, data.train, data.val)
    base = open_ledger(latest.ANCHOR, data)
    proposal = base.copy()
    for j, item in enumerate(signed['selected']):
        if item['strength']:
            proposal[..., j] = common.transfer(base[..., j], estimates['uniform'][..., j],
                                                estimates[item['arm']][..., j], item['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, proposal, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), proposal)
    stats = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, proposal, data.val),
             'paired': paired(data, base, proposal), 'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock),
             'downweighted_full_fit': metrics_fit, 'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(final, stats)
    print(f"Locked consistency composite {stats['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(parser.parse_args())
