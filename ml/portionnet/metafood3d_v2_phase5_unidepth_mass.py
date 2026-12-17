"""Transfer UniDepth mass information through matched food-state reconciliation."""

import argparse

import numpy as np

from . import metafood3d_v2_phase4_geo_mass_hypotheses as physical
from . import metafood3d_v2_phase5_continuous_mass as ingredients
from . import metafood3d_v2_phase5_unidepth as uni
from . import metafood3d_v2_phase5_unidepth_reference as latest
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = uni.common.ROOT / 'metafood3d-v2-phase5-unidepth-mass-v1'
MODE = 'recipe-usda-joint'
ARMS = {'matched': (), 'relative': (3, 9, 10, 13), 'metric': tuple(range(11)) + (13,), 'confidence': tuple(range(14))}


def mass_readouts(fit, held, mass):
    visual, outline, moge, depthpro, unidepth = fit
    rgb, sil, geo, dp, u = held
    a, b = uni.surface.visual_kernel(visual, rgb)
    for x, q, strength in ((outline, sil, .4), (moge, geo, .3), (depthpro, dp, .25)):
        k, z = uni.kernels.numeric_kernel(x, q)
        a, b = a + strength * k, b + strength * z
    result = {}
    for key, columns in ARMS.items():
        f, q = a, b
        if columns:
            k, z = uni.kernels.numeric_kernel(unidepth[..., columns], u[..., columns])
            f, q = a + .3 * k, b + .3 * z
        scores = uni.common.readout(f, q, np.log(mass.astype(np.float64).clip(.01)))[0]
        mass_estimate = scores.reshape(u.shape[:2]).clip(-5., 9.3)
        if columns:
            mass_estimate[u[..., -1] <= 0.] = result['matched'][u[..., -1] <= 0.]
        result[key] = mass_estimate
    return result


def reconcile(data, inputs, labels, fit, held, slots, fitted, query, references):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Held objects cannot contribute mass or ingredient labels.')
    _, priors, materials = physical.fitted(data, inputs, labels, fit, held)
    index = np.arange(len(held))[:, None], slots
    sections = {k: t.reshape(len(held), VIEWS, len(fit))[index].reshape(slots.size, -1) for k, t in priors.items()}
    mass_estimate = mass_readouts(fitted, query, labels[0][fit])
    output = {}
    for kind, before in references.items():
        shifts = {c: physical.proposal(before, estimate, sections, materials)[MODE] for c, estimate in mass_estimate.items()}
        output[kind] = {k: (value - shifts['matched']).clip(-.45, .45) for k, value in shifts.items() if k != 'matched'}
    return output, mass_estimate


def select(data, references, shifts):
    truth = data.targets[data.train, None]
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(uni.common.SEED)]
    chosen, trials = [], []
    for j in (0, 1):
        options = []
        for k in tuple(ARMS)[1:]:
            for w in uni.STRENGTHS:
                evidence = {}
                for name, estimates in references.items():
                    base = estimates[..., j]
                    result = base * np.exp(w * shifts[name][k][..., j])
                    delta = (np.abs(result - truth[..., j]) - np.abs(base - truth[..., j])).mean(1)
                    by_fold = [float(delta[f].mean()) for f in folds]
                    evidence[name] = {'delta': float(delta.mean()), 'folds': by_fold, 'wins': sum(x < 0 for x in by_fold)}
                eligible = not w or all(x['delta'] < 0. and x['wins'] >= 4 for x in evidence.values())
                options.append({'arm': k, 'strength': w, 'eligible': eligible, 'evidence': evidence,
                                'worst_delta': max(x['delta'] for x in evidence.values())})
        chosen.append(min((x for x in options if x['eligible']), key=lambda r: r['worst_delta']))
        trials.append(options)
    return chosen, trials


def run(args):
    data = Development.load(uni.common.PREPARED)
    bank, labels, provenance = ingredients.prepare(data)
    rgb, _, outline, geometry = bank
    inputs = rgb, outline, geometry
    strong, slots, energy = latest.updated_reference(data)
    aligned = strong[np.arange(len(slots))[:, None], slots].copy()
    aligned[..., 1] = energy
    dp, stamp = uni.depthpro.read_features(data, 'train', data.train, slots)
    archive = uni.OUTPUT / 'unidepth-train.npz'
    if read_json(uni.OUTPUT / 'training-lock.json')['feature_sha256'] != sha256(archive):
        raise ValueError('The signed UniDepth feature archive changed.')
    frame = data.view_indices[data.train[:, None], slots]
    with np.load(archive, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['frames'], frame)
        u = cache['values']
    raw_oof = uni.OUTPUT / 'training-oof.npz'
    if read_json(uni.OUTPUT / 'training-lock.json')['oof_sha256'] != sha256(raw_oof):
        raise ValueError('The matching dual-depth control archive changed.')
    with np.load(raw_oof, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['frames'], frame)
        refs = {'matched': cache['matched'], 'strong': aligned}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'seed': uni.common.SEED,
            'images_per_prediction': 1, 'test_evaluations': 0, 'anchor_sha256': sha256(latest.ANCHOR), 'prior': provenance,
            'unidepth_sha256': sha256(archive), 'anchor_oof_sha256': sha256(raw_oof), 'depthpro_sha256': stamp['archive_sha256'],
            'mass_states': MODE, 'arm_columns': {k: list(v) for k, v in ARMS.items()}}
    protocol, lock, package = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(protocol, plan)
        oof = {kind: {k: np.full((*slots.shape, 2), np.nan) for k in tuple(ARMS)[1:]} for kind in refs}
        m = {k: np.full(slots.shape, np.nan) for k in ARMS}
        for i, (fit, held) in enumerate(data.folds(uni.common.SEED), 1):
            a, b = (np.searchsorted(data.train, f) for f in (fit, held))
            known, query = (uni.gather(inputs, j, slots[k], dp[k], u[k]) for j, k in ((fit, a), (held, b)))
            changes, mass = reconcile(data, bank, labels, fit, held, slots[b], known, query, {k: v[b] for k, v in refs.items()})
            for name, group in changes.items():
                for k, delta in group.items():
                    oof[name][k][b] = delta
            for k, value in mass.items():
                m[k][b] = np.exp(value)
            print(f'UniDepth mass transfer fold {i}/5.', flush=True)
        if not all(np.isfinite(v).all() for d in oof.values() for v in d.values()) or not all(np.isfinite(v).all() for v in m.values()):
            raise ValueError('Incomplete held training sample forecasts.')
        chosen, trials = select(data, refs, oof)
        np.savez_compressed(package, ids=data.train, frames=frame, **{f'{name}-{k}': value for name, d in oof.items() for k, value in d.items()},
                            **{f'mass-{k}': value for k, value in m.items()})
        value = {'choices': chosen, 'trials': trials, 'plan_sha256': sha256(protocol), 'oof_sha256': sha256(package),
                 'fold_mass_mae_g': {k: float(np.abs(v - labels[0][data.train, None]).mean()) for k, v in m.items()},
                 'development_evaluations': 0, 'test_evaluations': 0}
        atomic_json(lock, value)
        print(value['fold_mass_mae_g'], [(r['arm'], r['strength']) for r in chosen], flush=True)
        return

    rules = read_json(lock)
    if read_json(protocol) != plan or rules['plan_sha256'] != sha256(protocol) or rules['oof_sha256'] != sha256(package):
        raise ValueError('Frozen depth-mass inputs or training selection changed.')
    if not any(r['strength'] for r in rules['choices']):
        print('Grouped training kept zero mass-derived correction.', flush=True)
        return
    result = output / 'results.json'
    if result.exists():
        raise FileExistsError(result)
    dev_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    dev_depth, _ = uni.depthpro.read_features(data, 'dev', data.val, dev_slots)
    dev_uni = uni.extract(data, data.view_indices[data.val], 16)
    known = uni.gather(inputs, data.train, slots, dp, u)
    query = uni.gather(inputs, data.val, dev_slots, dev_depth, dev_uni)
    original = open_ledger(latest.ANCHOR, data)
    changes, _ = reconcile(data, bank, labels, data.train, data.val, dev_slots, known, query, {'strong': original})
    proposal = original.copy()
    for j, rule in enumerate(rules['choices']):
        if rule['strength']:
            proposal[..., j] *= np.exp(rule['strength'] * changes['strong'][rule['arm']][..., j])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, proposal, data.val)
    np.testing.assert_array_equal(proposal, open_ledger(ledger, data))
    scores = {'baseline': metrics(data, original, data.val), 'candidate': metrics(data, proposal, data.val),
              'paired': paired(data, original, proposal), 'ledger_sha256': sha256(ledger), 'lock_sha256': sha256(lock),
              'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(result, scores)
    print(f"Locked depth-mass composite {scores['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(p.parse_args())
