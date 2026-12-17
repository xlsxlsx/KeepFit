"""Test DINO crop directions supervised by independently weighed FPB training portions."""

import argparse

import numpy as np

from . import metafood3d_v2_phase4_geo_mass_reference as current
from . import metafood3d_v2_phase4_support_fpb as pilot
from . import metafood3d_v2_phase4_support_fpb_expand as source
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_seed7_density_gate import DINO
from .metafood3d_v2_seed7_moge3_dense_compare import DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = source.OUTPUT / 'crop-rank'
MODES = ('control', 'weighed-global', 'weighed-class', 'matched-permuted')
STRENGTHS = (0., .125, .25, .50, .75, 1.)


def independent_rank(data):
    cover = read_json(source.OUTPUT / 'plan.json')
    records = cover['groups']
    certificate = read_json(source.OUTPUT / 'external-crops.json')
    file = source.OUTPUT / 'external-crops.npz'
    if (cover['dataset'] != data.fingerprint or cover['encoding'] != certificate
            or certificate['feature_sha256'] != sha256(file) or certificate['original_bank_sha256'] != sha256(DINO)
            or certificate['external_rows'] != [r['image_sha256'] for r in records]
            or certificate['source_sha256'] != sha256(pilot.__file__)):
        raise ValueError('Pinned external training-only crop embeddings changed.')
    with np.load(file, allow_pickle=False) as f:
        external = common.unit(f['crop'].astype(np.float64))
    with np.load(DINO, allow_pickle=False) as f:
        rgb = common.unit(f['crop'].reshape(len(data.objects), VIEWS, -1).astype(np.float64))
    classes = np.array([data.labels.index(r['target_class']) for r in records])
    y = np.log(np.array([row['grams'] for row in records]))
    ordered = []
    real, permuted = [], []
    for c in np.unique(classes):
        good = classes == c
        if good.sum() < 3 or y[good].std() < .15:
            continue
        x = external[good] - external[good].mean(0)
        y0 = y[good] - y[good].mean()
        order = np.argsort(y0)
        reverse = order[::-1][np.argsort(order)]
        weighted = [common.unit((unit @ x)[None])[0] for unit in (y0, y0[reverse])]
        real.append(weighted[0])
        permuted.append(weighted[1])
        ordered.append(int(c))
    return rgb, (np.stack(real), np.stack(permuted)), ordered, sha256(file)


def construct(rgb, bases, data, fit, held, classes):
    reference, query = rgb[fit], rgb[held]
    overall = reference.mean((0, 1))
    train_centers = np.stack([reference[data.classes[fit] == c].mean((0, 1)) if np.any(data.classes[fit] == c) else overall
                             for c in classes])
    x = (reference - overall).reshape(-1, rgb.shape[-1])
    q = (query - overall).reshape(-1, rgb.shape[-1])
    sim_x = common.unit(x) @ common.unit(train_centers - overall).T
    sim_q = common.unit(q) @ common.unit(train_centers - overall).T

    def make(x, logits, basis):
        flow = 12. * logits
        probability = np.exp(flow - flow.max(1, keepdims=True))
        weights = probability / probability.sum(1, keepdims=True)
        signal = x @ basis.T - ((train_centers - overall) * basis).sum(1)
        shared = x @ common.unit(basis.mean(0, keepdims=True)).ravel()
        return shared[:, None], np.column_stack((shared, np.sqrt(weights) * signal))

    a, a_local = make(x, sim_x, bases[0])
    b, b_local = make(q, sim_q, bases[0])
    _, placebo_a = make(x, sim_x, bases[1])
    _, placebo_b = make(q, sim_q, bases[1])
    return ((a, b), (a_local, b_local), (placebo_a, placebo_b))


def forecasts(data, bank, aux, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('External RGB rank correction only fits disjoint original training folds.')
    rgb, outline, geo = bank
    a, b = common.visual_kernel(rgb, fit, held)
    for features, weight in ((outline, .4), (geo, common.GEO_WEIGHT)):
        g, q = common.physical_kernel(features, fit, held)
        a, b = a + weight * g, b + weight * q
    original, bases, classes = aux
    projected = construct(original, bases, data, fit, held, classes)
    panels = {'control': (a, b)}
    for mode, (baseline, trial) in zip(MODES[1:], projected, strict=True):
        values = np.concatenate((baseline, trial)).reshape(len(fit) + len(held), VIEWS, -1)
        g, q = common.physical_kernel(values, np.arange(len(fit)), np.arange(len(fit), len(values)))
        panels[mode] = a + .3 * g, b + .3 * q
    labels = np.log1p(data.targets[fit].astype(np.float64))
    return {mode: np.expm1(common.readout(train, query, labels)[0].clip(0., 9.3)).reshape(len(held), VIEWS, 2)
            for mode, (train, query) in panels.items()}


def selection(data, panels, strong, slots, latest_energy):
    y = data.targets[data.train, None]
    slot = np.arange(len(data.train))[:, None], slots
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(7)]
    result, evidence = [], []
    for d in (0, 1):
        records = []
        for arm in MODES[1:-1]:
            for amount in STRENGTHS:
                origin = panels['control'][..., d]
                candidate = panels[arm][..., d]
                referrals = {'control': (origin, origin, candidate), 'strong': (strong[..., d], origin, candidate)}
                if d == 1:
                    referrals['energy_exact'] = latest_energy, origin[slot], candidate[slot]
                checks = {}
                for key, (baseline, a, b) in referrals.items():
                    fixed = common.transfer(baseline, a, b, amount) if amount else baseline
                    delta = (np.abs(fixed - y[..., d]) - np.abs(baseline - y[..., d])).mean(1)
                    groups = [float(delta[g].mean()) for g in folds]
                    checks[key] = {'mae_delta': float(delta.mean()), 'folds': groups, 'wins': sum(x < 0 for x in groups)}
                allowed = not amount or all(p['wins'] >= 4 and p['mae_delta'] < 0 for p in checks.values())
                records.append({'arm': arm, 'strength': amount, 'eligible': allowed, 'checks': checks,
                                'worst': max(p['mae_delta'] for p in checks.values())})
        result.append(min((r for r in records if r['eligible']), key=lambda r: r['worst']))
        evidence.append(records)
    return result, evidence


def run(args):
    data = Development.load(common.PREPARED)
    crop, bases, classes, ext_sha = independent_rank(data)
    rgb, silhouette, rgb_sha = common.rgb_inputs(data)
    depths, found = common.checked_moge(DENSE, data, WEIGHT_SHA256)
    bank, aux = (rgb, silhouette, depths), (crop, bases, classes)
    strong, slots, energy = current.updated_reference(data)
    root = OUTPUT
    root.mkdir(parents=True, exist_ok=True)
    plan = {'seed': common.SEED, 'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
            'anchor_sha256': sha256(current.ANCHOR), 'external_sha256': ext_sha, 'image_sha256': rgb_sha,
            'moge_sha256': found['features_sha256'], 'classes': [data.labels[c] for c in classes], 'arms': list(MODES),
            'images_per_prediction': 1, 'test_evaluations': 0}
    spec, lock, pack, report = [root / x for x in ('plan.json', 'training-lock.json', 'training-oof.npz', 'results.json')]
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(spec, plan)
        oof = {k: np.full((len(data.train), VIEWS, 2), np.nan) for k in MODES}
        folds = []
        for fit, held in data.folds(common.SEED):
            v = forecasts(data, bank, aux, fit, held)
            for k, x in v.items():
                oof[k][np.searchsorted(data.train, held)] = x
            folds.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'Independent FPB crop rank fold {len(folds)}/5.', flush=True)
        if not all(np.isfinite(v).all() for v in oof.values()):
            raise ValueError('Incomplete FPB rank OOF.')
        choose, trials = selection(data, oof, strong, slots, energy)
        scores = {k: metrics(data, x, data.train) for k, x in oof.items()}
        np.savez_compressed(pack, ids=data.train, frames=data.view_indices[data.train], **oof)
        atomic_json(lock, {'plan_sha256': sha256(spec), 'archive_sha256': sha256(pack), 'chosen': choose, 'trials': trials,
                           'folds': folds, 'scores': scores, 'development_evaluations': 0, 'test_evaluations': 0})
        print({k: r['selection_score'] for k, r in scores.items()}, [(r['arm'], r['strength']) for r in choose], flush=True)
        return
    selected = read_json(lock)
    if read_json(spec) != plan or selected['plan_sha256'] != sha256(spec) or selected['archive_sha256'] != sha256(pack):
        raise ValueError('The externally supervised rank experiment lock changed.')
    if not any(r['strength'] for r in selected['chosen']):
        print('No FPB rank candidate passed the training-only gate.', flush=True)
        return
    if report.exists():
        raise FileExistsError(report)
    values = forecasts(data, bank, aux, data.train, data.val)
    old = open_ledger(current.ANCHOR, data)
    proposal = old.copy()
    for j, rule in enumerate(selected['chosen']):
        if rule['strength']:
            proposal[..., j] = common.transfer(old[..., j], values['control'][..., j], values[rule['arm']][..., j], rule['strength'])
    ledger = root / 'locked-predictions.csv'
    save_predictions(ledger, data, proposal, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), proposal)
    atomic_json(report, {'baseline': metrics(data, old, data.val), 'candidate': metrics(data, proposal, data.val),
                         'paired': paired(data, old, proposal), 'ledger_sha256': sha256(ledger),
                         'training_lock_sha256': sha256(lock), 'development_evaluations': 1, 'test_evaluations': 0})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    run(p.parse_args())
