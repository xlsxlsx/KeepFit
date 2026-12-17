"""Match energy-to-volume ratios through a learned ordinal same-image likelihood."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_geo_reconcile as linear
from . import metafood3d_v2_phase4_shape_surface as prior
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase3_nested_readout import subfolds
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = linear.shape.common.ROOT / 'metafood3d-v2-phase4-geo-ratio-likelihood-v1'
BINS = 48
ARMS = ('ordinal-prior', 'gaussian-posterior', 'laplace-posterior', 'conditional-posterior')
STRENGTHS = (0., .125, .25, .50, .75, 1.)
CONSTRAINT = np.array([-1., 1.])


def fit_readouts(data, bank, fit, held):
    common = linear.shape.common
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Held specimens cannot contribute fit labels.')
    rgb, outline, geometry = bank
    v, o, g = (fn(features, fit, held) for fn, features in
               ((common.visual_kernel, rgb), (common.physical_kernel, outline), (common.physical_kernel, geometry)))
    relative = common.physical_kernel(linear.shape.shape_inputs(geometry), fit, held)
    truth = np.log(data.targets[fit].astype(np.float64).clip(.01))
    density = truth[:, 1] - truth[:, 0]
    fitted_edges = np.quantile(density, (.005, .995))
    edges = np.linspace(*fitted_edges, BINS + 1)
    labels = (density[:, None] <= edges[None, 1:-1]).astype(np.float64)
    q = common.readout(*(a + .4 * b + .3 * c for a, b, c in zip(v, o, g, strict=True)), truth)[0]
    cdf = common.readout(*(a + .30 * b for a, b in zip(v, relative, strict=True)), labels)[0]
    cdf = np.maximum.accumulate(np.column_stack((np.zeros(len(q)), cdf.clip(0., 1.), np.ones(len(q)))), axis=1)
    # The 1% uniform floor avoids a hard zero when the ordinal readout is overconfident.
    weights = .99 * np.diff(cdf, axis=-1) + .01 / BINS
    return q.reshape(len(held), VIEWS, 2), weights.reshape(len(held), VIEWS, BINS), .5 * (edges[1:] + edges[:-1])


def log_normalize(raw):
    x = raw - raw.max(axis=-1, keepdims=True)
    mass = np.exp(x)
    return mass / mass.sum(axis=-1, keepdims=True)


def median(weights, support):
    idx = (weights.cumsum(-1) < .5).sum(-1).clip(0, len(support) - 1)
    return support[idx]


def physical_update(anchor, prior, support, global_model, conditional_model):
    estimate = np.log(anchor.clip(.01))
    observed = estimate[..., 1] - estimate[..., 0]
    global_direction = global_model @ CONSTRAINT
    conditional_direction = conditional_model @ CONSTRAINT
    k0 = global_direction / (global_direction @ CONSTRAINT + .04)
    k1 = conditional_direction / (conditional_direction @ CONSTRAINT + .04)[..., None]

    difference = (support[None, None] - observed[..., None])
    q = difference / np.sqrt((global_direction @ CONSTRAINT + .04))
    q1 = difference / np.sqrt((conditional_direction @ CONSTRAINT + .04)[..., None])
    logprior = np.log(prior)
    choices = ((prior, k0), (log_normalize(logprior - .5 * q ** 2), k0),
               (log_normalize(logprior - np.sqrt(2.) * np.abs(q)), k0),
               (log_normalize(logprior - .5 * q1 ** 2), k1))
    updated = {}
    for name, (weights, allocation) in zip(ARMS, choices, strict=True):
        change = (median(weights, support) - observed).clip(-.8, .8)
        updated[name] = (allocation * change[..., None]).clip(-.4, .4)
    return updated


def fitted(data, bank, fit, query):
    oof = np.full((len(fit), VIEWS, 2), np.nan)
    for inner_fit, inner_held in subfolds(data, fit):
        v, _, _ = fit_readouts(data, bank, inner_fit, inner_held)
        oof[np.searchsorted(fit, inner_held)] = v
    if not np.isfinite(oof).all():
        raise ValueError('Inner RGB coverage is incomplete.')
    views, likelihood, support = fit_readouts(data, bank, fit, query)
    truth = np.log(data.targets[fit].astype(np.float64).clip(.01))
    residuals = oof - truth[:, None]
    # Reuse the numeric moment estimator with a zero third channel.
    incomplete = np.pad(residuals, ((0, 0), (0, 0), (0, 1)))
    _, whole, conditional = linear.covariance_model(incomplete, linear.evidence(bank, fit, oof), linear.evidence(bank, query, views))
    return np.exp(views.clip(-5., 9.3)), likelihood, support, whole[:2, :2], conditional[..., :2, :2]


def select(data, matched, strong, latest_energy, shift_by_ref, slots):
    truth = data.targets[data.train, None]
    partitions = [np.searchsorted(data.train, held) for _, held in data.folds(7)]
    results, table = [], []
    for endpoint in (0, 1):
        tests = []
        for kind in ARMS:
            for strength in STRENGTHS:
                anchors = {'matched': matched[..., endpoint], 'strong': strong[..., endpoint]}
                if endpoint == 1:
                    anchors['exact-energy'] = latest_energy
                checks = {}
                for name, anchor in anchors.items():
                    adjustment = shift_by_ref[name][kind][..., endpoint]
                    after = anchor * np.exp(strength * adjustment)
                    row = (np.abs(after - truth[..., endpoint]) - np.abs(anchor - truth[..., endpoint])).mean(1)
                    grouped = [float(row[ids].mean()) for ids in partitions]
                    checks[name] = {'mae_change': float(row.mean()), 'wins': sum(x < 0 for x in grouped), 'folds': grouped}
                tests.append({'arm': kind, 'strength': strength, 'evidence': checks,
                              'admissible': not strength or all(x['mae_change'] < 0. and x['wins'] >= 4 for x in checks.values()),
                              'worst': max(x['mae_change'] for x in checks.values())})
        results.append(min((x for x in tests if x['admissible']), key=lambda x: x['worst']))
        table.append(tests)
    return results, table


def run(stage, output):
    common = linear.shape.common
    data = Development.load(common.PREPARED)
    rgb, outline, dino = common.rgb_inputs(data)
    geo, spec = common.checked_moge(linear.shape.DENSE, data, linear.shape.WEIGHT_SHA256)
    bank = rgb, outline, geo
    strong, slots, energy = prior.updated_reference(data)
    same = np.arange(len(slots))[:, None], slots
    strongest = strong[same].copy()
    strongest[..., 1] = energy
    path, lock, package = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    plan = {'dataset': data.fingerprint, 'seed': 7, 'source_sha256': sha256(__file__),
            'covariance_source_sha256': sha256(linear.__file__), 'dino_sha256': dino, 'moge_sha256': spec['features_sha256'],
            'reference_sha256': sha256(prior.PARENT), 'bins': BINS, 'images_per_prediction': 1, 'test_evaluations': 0}
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(path, plan)
        matched = np.full_like(strong, np.nan)
        panels = {ref: {name: np.full_like(anchor, np.nan) for name in ARMS} for ref, anchor in
                  (('matched', strong), ('strong', strong), ('exact-energy', strongest))}
        for n, (fit, held) in enumerate(data.folds(7), 1):
            rows = np.searchsorted(data.train, held)
            estimate, likelihood, centers, full, local = fitted(data, bank, fit, held)
            matched[rows] = estimate
            same_views = np.arange(len(rows))[:, None], slots[rows]
            sets = (('matched', estimate, likelihood, local), ('strong', strong[rows], likelihood, local),
                    ('exact-energy', strongest[rows], likelihood[same_views], local[same_views]))
            for name, anchor, mass, cov in sets:
                proposals = physical_update(anchor, mass, centers, full, cov)
                for arm, shift in proposals.items():
                    panels[name][arm][rows] = shift
            print(f'Ordinal likelihood fold {n}/5 completed.', flush=True)
        if any(not np.isfinite(x).all() for p in panels.values() for x in p.values()):
            raise ValueError('Missing exact training frame mapping.')
        selected, trials = select(data, matched, strong, energy, panels, slots)
        np.savez_compressed(package, ids=data.train, frames=data.view_indices[data.train], slots=slots,
                            matched=matched, **{f'{ref}-{name}': arr for ref, sub in panels.items() for name, arr in sub.items()})
        atomic_json(lock, {'plan_sha256': sha256(path), 'oof_sha256': sha256(package), 'selected': selected, 'trials': trials,
                           'development_evaluations': 0, 'test_evaluations': 0})
        print([(x['arm'], x['strength']) for x in selected], flush=True)
        return
    recorded = read_json(lock)
    if read_json(path) != plan or recorded['plan_sha256'] != sha256(path) or recorded['oof_sha256'] != sha256(package):
        raise ValueError('Training selection differs from its frozen protocol.')
    if not any(x['strength'] for x in recorded['selected']):
        print('No candidate passed the grouped training gate. Development skipped.', flush=True)
        return
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    _, likelihood, centers, all_cov, local = fitted(data, bank, data.train, data.val)
    anchor = open_ledger(prior.PARENT, data)
    proposals = physical_update(anchor, likelihood, centers, all_cov, local)
    result = anchor.copy()
    for endpoint, selected in enumerate(recorded['selected']):
        if selected['strength']:
            result[..., endpoint] *= np.exp(selected['strength'] * proposals[selected['arm']][..., endpoint])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    final = {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, result, data.val),
             'paired': paired(data, anchor, result), 'ledger_sha256': sha256(ledger), 'lock_sha256': sha256(lock),
             'images_per_prediction': 1, 'test_evaluations': 0}
    atomic_json(result_path, final)
    print(f"Locked development composite {final['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
