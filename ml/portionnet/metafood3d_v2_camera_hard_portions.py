"""Learn within-class portion changes when the projected foreground area is misleading."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import metafood3d_v2_camera_real_pairs as challenge
from . import metafood3d_v2_paper_scale as prior
from . import metafood3d_v2_paper_scale_transfer as transfer
from .common import atomic_checkpoint, atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-camera-hard-portions-v1')
ARMS = {'fixed-camera': 0., 'plus-uniform-real-pairs': .30, 'plus-hard-real-pairs': .30}


def fit(images, truth, shape, scale, natural_pairs, physical, targets, seed, arm):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pair_rng = np.random.default_rng(seed + 997)
    X = torch.from_numpy(images)
    center, spread = X.mean((0, 1)), X.flatten(0, 1).std(0).clamp_min(.03)
    normalize = lambda values: ((torch.from_numpy(values) - center) / spread).clamp(-5., 5.)
    X, render = normalize(images), normalize(physical)
    y = torch.from_numpy(truth)
    ylog, means, goal = y.log1p(), y.mean(0), torch.from_numpy(targets)
    bias = ylog.mean(0)
    shape_target = prior.normalized(torch.from_numpy(shape))
    size_target = prior.normalized(torch.from_numpy(scale))
    net = prior.ScaleStudent(shape_target.shape[-1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0016, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, prior.EPOCHS, eta_min=.0002)
    left, right = natural_pairs.T
    scale_change = (images[right, :, 1024] - images[left, :, 1024]) / 2.
    close = np.argwhere(np.abs(scale_change) <= challenge.MARGIN)
    contrary = np.argwhere(scale_change < -challenge.MARGIN)
    if not len(close) or not len(contrary):
        raise ValueError('Each fold must expose the same-size and contrary-size appearance cases.')

    def difference(first, second):
        pred = net(torch.cat((first, second), 0))[0][:, 0]
        low, high = pred.chunk(2)
        return high - low

    for _ in range(prior.EPOCHS):
        order = rng.permutation(np.repeat(np.arange(len(X)), 4))
        views = rng.integers(VIEWS, size=len(order))
        for start in range(0, len(order), 196):
            a, b = order[start:start + 196], views[start:start + 196]
            net.train()
            q, s, d = net(X[a, b])
            q = q + bias
            amount = q.clamp(0., 9.3).expm1()
            loss = (F.smooth_l1_loss(q, ylog[a], beta=.25) + .20 * F.l1_loss(amount / means, y[a] / means)
                    + .15 * F.smooth_l1_loss(s, shape_target[a], beta=.4) + .15 * F.smooth_l1_loss(d, size_target[a], beta=.4))
            net.eval()
            k = len(a) // 2
            owner = pair_rng.integers(len(render), size=k)
            angle = pair_rng.integers(render.shape[2], size=k)
            side = pair_rng.choice((0, 2), size=k)
            from_render = difference(render[owner, 1, angle], render[owner, side, angle])
            loss = loss + .30 * F.smooth_l1_loss(from_render, goal[owner, side] - goal[owner, 1], beta=.2)
            picked = pair_rng.integers(len(natural_pairs), size=k)
            direction = pair_rng.integers(VIEWS, size=k)
            # Always draw the same sequences, so this comparison only changes which natural pairs are used.
            subset = k // 4
            almost_equal = close[pair_rng.integers(len(close), size=subset)]
            misleading = contrary[pair_rng.integers(len(contrary), size=subset)]
            if arm == 'plus-hard-real-pairs':
                picked[:2 * subset], direction[:2 * subset] = np.concatenate((almost_equal, misleading)).T
            if ARMS[arm]:
                i, j = left[picked], right[picked]
                real = difference(X[i, direction], X[j, direction])
                loss = loss + ARMS[arm] * F.smooth_l1_loss(real, ylog[j, 0] - ylog[i, 0], beta=.2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    return {'weights': net.state_dict(), 'center': center, 'spread': spread, 'log_center': bias,
            'shape_width': shape_target.shape[-1]}


def integrate(data, oof, development, signed_slots):
    incumbent, verified = transfer.base_oof(data)
    np.testing.assert_array_equal(verified, signed_slots)
    original = transfer.open_ledger(transfer.REFERENCE, data)
    target = data.targets[data.train, 0, None]
    upper, within = np.zeros((2, len(data.train)), dtype=bool)
    gates = {q: np.ones_like(incumbent, dtype=bool) for q in transfer.GATES}
    held_ids = []
    for fit, held in data.folds(prior.SEEDS[0]):
        local = np.searchsorted(data.train, held)
        upper[local], within[local] = transfer.groups.split_masks(data, fit, held)
        held_ids.append(local)
        for q in (q for q in gates if q is not None):
            gates[q][local] = incumbent[local] >= np.quantile(data.targets[fit, 0], q)
    reference = oof['fixed-camera']
    ranking = []
    for arm in (name for name in oof if name != 'fixed-camera'):
        for direction in ('upward', 'both'):
            for q, mask in gates.items():
                delta = transfer.proposal(reference, oof[arm], direction, mask)
                for strength in transfer.FRACTIONS:
                    new = transfer.phase6.apply(incumbent, delta, strength)
                    score = transfer.groups.trial_metrics(new, incumbent, target, upper, within, held_ids)
                    eligible = (score['fold_wins'] >= 4 and score['mae_change_ml'] < 0.
                                and score['upper_mae_change_ml'] <= 0. and score['within_mae_change_ml'] <= 0.
                                and score['mape_change_pp'] <= 0.)
                    ranking.append({'arm': arm, 'direction': direction, 'quantile': q, 'strength': strength,
                                    'eligible': eligible, **score})
    ranking.sort(key=lambda r: r['mae_change_ml'])
    choice = next((row for row in ranking if row['eligible']), None)
    lock = OUTPUT / 'transfer-lock.json'
    atomic_json(lock, {'selected': choice, 'candidates': ranking, 'phase6_sha256': sha256(transfer.REFERENCE)})
    trial = original.copy()
    if choice:
        q = choice['quantile']
        active = np.ones(trial.shape[:-1], dtype=bool) if q is None else trial[..., 0] >= np.quantile(data.targets[data.train, 0], q)
        delta = transfer.proposal(development['fixed-camera'], development[choice['arm']], choice['direction'], active)
        trial[..., 0] = transfer.phase6.apply(trial[..., 0], delta, choice['strength'])
    path = OUTPUT / 'phase6-transfer-predictions.csv'
    save_predictions(path, data, trial, data.val)
    np.testing.assert_array_equal(prior.open_ledger(path, data), trial)
    return {'selected': choice, 'candidates': len(ranking), 'best_training_candidate': ranking[0],
            'lock_sha256': sha256(lock), 'predictions_sha256': sha256(path),
            'changed_views': int(np.count_nonzero(trial[..., 0] != original[..., 0])),
            'development': metrics(data, trial, data.val), 'paired_vs_phase6': prior.paired(data, original, trial)}


def run():
    torch.set_num_threads(3)
    data = Development.load(PREPARED)
    reference = read_json(challenge.OUTPUT / 'results.json')
    if reference['dataset'] != data.fingerprint or reference['source_sha256'] != sha256(challenge.__file__):
        raise ValueError('The held real-portion challenge must match the reported diagnosis.')
    reps, outline, digest = prior.original.rgb_inputs(data)
    features = prior.contrast.merge(reps[1], outline[..., [0, 2, 1, 3]])
    del reps, outline
    shape, scale, geometry = prior.training_geometry(data)
    owners, scale_factors, mesh_features, render = prior.render_inputs(data, digest)
    target = np.log1p(data.targets[owners, 0, None] * scale_factors.astype(np.float32)[None, :] ** 3)
    pairs = prior.bookends(data, data.train)
    original_folds = list(prior.revised_folds(data, pairs))
    probe = {arm: np.full((len(data.train), VIEWS, 2), np.nan) for arm in ARMS}

    def train(ids, seed, arm):
        x = np.searchsorted(data.train, ids)
        meshes = np.isin(owners, ids)
        matched = pairs[np.isin(pairs[:, 0], ids)]
        if not np.isin(matched, ids).all() or np.intersect1d(ids, data.val).size:
            raise ValueError('Pairs must never cross the fitting boundary.')
        return fit(features[ids], data.targets[ids], shape[x], scale[x], np.searchsorted(ids, matched),
                   mesh_features[meshes], target[meshes], seed, arm)

    for i, (known, held) in enumerate(original_folds, 1):
        held_index = np.searchsorted(data.train, held)
        for arm in ARMS:
            state = train(known, prior.SEEDS[0], arm)
            probe[arm][held_index] = prior.forecast(state, features[held])
            print(f'Hard-portion fold {i}/5, {arm}.', flush=True)
    if not all(np.isfinite(values).all() for values in probe.values()):
        raise ValueError('Every original fit RGB must be scored out-of-fold.')
    smaller, bigger = np.searchsorted(data.train, pairs).T
    linear = (features[pairs[:, 1], :, 1024] - features[pairs[:, 0], :, 1024]) / 2.
    groups = {'all': np.ones_like(linear, dtype=bool), 'looks_equal': np.abs(linear) <= challenge.MARGIN,
              'looks_smaller': linear < -challenge.MARGIN}
    truth = data.targets[data.train].astype(np.float64)
    trials = {}
    for arm, p in probe.items():
        trials[arm] = {'natural_held_portion_pairs': {name: challenge.summarize(p, bigger, smaller, truth, mask)
                       for name, mask in groups.items()}, 'all_originals': metrics(data, p, data.train)}
    full = {arm: [train(data.train, seed, arm) for seed in prior.SEEDS] for arm in ARMS}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checkpoint, oof = OUTPUT / 'models.pt', OUTPUT / 'training-oof.npz'
    atomic_checkpoint(checkpoint, full)
    np.savez_compressed(oof, ids=data.train, **probe)
    lock_path = OUTPUT / 'training-lock.json'
    atomic_json(lock_path, {'dataset': data.fingerprint, 'script_sha256': sha256(__file__),
                'hard_cases_justification_sha256': sha256(challenge.OUTPUT / 'results.json'), 'epochs': prior.EPOCHS,
                'seeds': prior.SEEDS, 'training_folds': [known.tolist() for known, _ in original_folds], 'arms': ARMS,
                'oof_sha256': sha256(oof), 'checkpoint_sha256': sha256(checkpoint), 'rgb_sha256': digest,
                'geometry_sha256': geometry, 'mesh_source': render, 'test_evaluations': 0, 'training_only': trials})
    print('Hard-portion protocols and cross-fitted scores locked.', flush=True)
    archive, _, digest_data = prior.resize.cache(data, prior.resize.OUTPUT, 'dev')
    feature_dev = prior.contrast.merge(archive['full'], archive['outline'])
    records, values = {}, {}
    normalizer = data.targets[data.train].mean(0, dtype=np.float64)
    for arm, states in full.items():
        individual = [prior.forecast(state, feature_dev) for state in states]
        p = np.mean(individual, axis=0)
        values[arm] = p
        ledger = OUTPUT / f'{arm}-predictions.csv'
        save_predictions(ledger, data, p[0], data.val)
        np.testing.assert_array_equal(prior.open_ledger(ledger, data), p[0])
        records[arm] = {'original': metrics(data, p[0], data.val), 'digital': prior.resize.comparison(p, data.targets[data.val], normalizer),
                        'seed_original': [metrics(data, row[0], data.val) for row in individual], 'ledger_sha256': sha256(ledger)}
        print(arm, records[arm]['original'], trials[arm]['natural_held_portion_pairs'], flush=True)
    for arm, result in records.items():
        result['paired_vs_fixed_camera'] = prior.paired(data, values['fixed-camera'][0], values[arm][0])
    signed_slots = prior.resize.index(data, 'train')[1]
    center = (np.arange(len(data.train))[:, None], signed_slots)
    audit = integrate(data, {arm: p[center][..., 0] for arm, p in probe.items()},
                      {arm: p[0, ..., 0] for arm, p in values.items()}, signed_slots)
    atomic_json(OUTPUT / 'results.json', {'lock_sha256': sha256(lock_path), 'dev_resize_sha256': digest_data['sha256'],
                'development': records, 'phase6_transfer': audit, 'test_evaluations': 0})


if __name__ == '__main__':
    run()
