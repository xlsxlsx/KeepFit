"""Measure complementary one-RGB corrections using matched held predictions."""

from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from . import metafood3d_v2_phase11_rgb_local_quantiles as local
from . import metafood3d_v2_phase7_gate_extend as rescue
from . import metafood3d_v2_selective_rgb as stack
from . import metafood3d_v2_target_energy as energy
from . import metafood3d_v2_target_joint as joint
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-target-complement-v1')
GEOMETRY = ('scale-rescue', 'high-primary-control')
JOINT = ('guarded', 'lowest_oof', 'best_shared_trees', 'visual-pca')
ENERGY = ('locked', 'best-oof', 'best-tail-oof')


def verified(directory, archive, lock_field, result_field, lockkey):
    lock = directory / 'training-lock.json'
    audit = read_json(directory / 'results.json')
    plan = read_json(lock)
    digest = sha256(lock)
    if audit[lockkey] != digest:
        raise ValueError(f'The sealed experiment changed: {directory}.')
    if archive:
        path = directory / archive
        archive_stamp = sha256(path)
        if ((lock_field and archive_stamp != plan[lock_field]) or (result_field and archive_stamp != audit[result_field])):
            raise ValueError(f'The held forecasts changed: {path}.')
    return plan, audit, digest


def ledger(data, folder, name, digest):
    path = folder / name
    if sha256(path) != digest:
        raise ValueError(f'Incorrect signed RGB ledger: {path}.')
    return stack.open_ledger(path, data)


def phase7_train(data, split, phase6, slot_ids, choice):
    transport = rescue.parent
    bank = transport.ARCHIVE
    info = read_json(transport.OUTPUT / 'training-lock.json')
    if info['dataset'] != data.fingerprint or info['archive_sha256'] != sha256(bank):
        raise ValueError('The geometry sources changed.')
    with np.load(bank, allow_pickle=False) as values:
        np.testing.assert_array_equal(values['ids'], data.train)
        np.testing.assert_array_equal(values['slots'], slot_ids)
        primary, alternate = [values[info[key]] for key in ('primary_model', 'second_model')]
    phase5, ids, heat = transport.transport.incumbent.updated_reference(data)
    np.testing.assert_array_equal(ids, slot_ids)
    phase5 = phase5[np.arange(len(ids))[:, None], ids].copy()
    phase5[..., 1] = heat
    out = {tag: np.full(phase6.shape[:2], np.nan) for tag in GEOMETRY}
    for known, held in split:
        h = np.searchsorted(data.train, held)
        for tag in GEOMETRY:
            rule = choice['choices'][tag]
            limit = np.quantile(data.targets[known, 0].astype(np.float64), rule['q'])
            signal = rescue.amplitude(phase5[h], primary[h], alternate[h], limit)[rule['arm']]
            out[tag][h] = transport.transport.apply(phase6[h, :, 0], signal, rule['strength']) - phase6[h, :, 0]
    if not all(np.isfinite(z).all() for z in out.values()):
        raise ValueError('The phase-7 model must cover each held RGB.')
    return out, sha256(bank)


def train_sources(data):
    split = data.folds(7)
    indices = [(np.searchsorted(data.train, f), np.searchsorted(data.train, h)) for f, h in split]
    phase6, slots, phase6_evidence = local.reference_predictions(data)
    exact_volume, confirmed_slots = stack.frozen.base_oof(data)
    np.testing.assert_array_equal(confirmed_slots, slots)
    np.testing.assert_allclose(phase6[..., 0], exact_volume, rtol=0., atol=2.e-5)
    phase6[..., 0] = exact_volume
    recipe, _, recipe_hash = verified(rescue.OUTPUT, None, None, None, 'training_lock_sha256')
    geometry, geom_hash = phase7_train(data, split, phase6, slots, recipe)
    local_plan, _, local_hash = verified(local.OUTPUT, None, None, None, 'training_lock_sha256')
    local_bank, local_inputs = local.tail.features.inputs(data)
    local_features, local_depth_hash = local.feature_rows(data, local_bank, data.train, slots, phase6, 'train')
    if local_plan['source_sha256'] != sha256(local.__file__) or local_plan['train_depth_sha256'] != local_depth_hash:
        raise ValueError('Neighborhood calibration no longer matches its original settings.')
    labels = data.targets[data.train].astype(np.float64)
    neighbor = np.full_like(phase6, np.nan)
    rules = local_plan['exploratory']
    for f, h in indices:
        values = local.candidates(local.subset(local_features, f), local.subset(local_features, h), phase6[f], labels[f],
                                  phase6[h], {tuple(x['rule']) for x in rules})
        for i, row in enumerate(rules):
            key = tuple(row['rule'])
            neighbor[h, :, i] = local.apply(phase6[h, :, i], values[key][..., i], row['strength'], key[2]) - phase6[h, :, i]
    file = joint.OUTPUT / 'review-predictions.npz'
    _, _, joint_lock = verified(joint.OUTPUT, file.name, None, 'raw_prediction_sha256', 'training_lock_sha256')
    with np.load(file, allow_pickle=False) as original:
        np.testing.assert_array_equal(original['train_ids'], data.train)
        np.testing.assert_array_equal(original['train_slots'], slots)
        anchor = original['oof-protected']
        completed = {tag: original[f'oof-{tag}'] for tag in JOINT}
    other, _, energy_lock = verified(energy.OUTPUT, 'training-oof.npz', 'oof_sha256', None, 'lock_sha256')
    with np.load(energy.OUTPUT / 'training-oof.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], data.train)
        np.testing.assert_array_equal(archive['slots'], slots)
        np.testing.assert_allclose(archive['parent'], anchor, rtol=0., atol=3.e-5)
        cutoff = np.full((len(labels), 1), np.nan)
        for f, h in indices:
            cutoff[h] = np.quantile(phase6[f, :, 1], .65)
        for tag in ENERGY:
            spec = other['selections'][tag]
            p = anchor.copy()
            p[..., 1] = energy.modify(anchor[..., 1], archive['__'.join(spec['name'])], spec['power'],
                                      spec['region'], spec['direction'], cutoff)
            completed[f'energy-{tag}'] = p
    for tag, shift in geometry.items():
        p = anchor.copy()
        p[..., 0] += shift
        completed[tag] = p
    completed['phase11-neighborhood'] = (anchor + neighbor).clip(0.)
    evidence = {'phase6': phase6_evidence, 'geometry_sha256': geom_hash, 'phase7_lock_sha256': recipe_hash,
                'phase11_lock_sha256': local_hash, 'phase11_features': local_inputs, 'joint_lock_sha256': joint_lock,
                'energy_lock_sha256': energy_lock}
    return anchor, completed, labels, split, indices, evidence


def dev_sources(data):
    baseline = stack.open_ledger(stack.frozen.REFERENCE, data)
    file = joint.OUTPUT / 'review-predictions.npz'
    _, joint_result, _ = verified(joint.OUTPUT, file.name, None, 'raw_prediction_sha256', 'training_lock_sha256')
    with np.load(file, allow_pickle=False) as frames:
        np.testing.assert_array_equal(frames['dev_ids'], data.val)
        anchor = frames['dev-protected']
        out = {tag: frames[f'dev-{tag}'] for tag in JOINT}
    root = joint.tail.OUTPUT
    base_hash = read_json(root / 'results.json')['ledger_sha256']
    np.testing.assert_array_equal(anchor, ledger(data, root, 'locked-predictions.csv', base_hash))
    energy_dev = read_json(energy.OUTPUT / 'results.json')['development']
    for tag in ENERGY:
        out[f'energy-{tag}'] = ledger(data, energy.OUTPUT, f'{tag}-predictions.csv', energy_dev[tag]['ledger_sha256'])
    geom = read_json(rescue.OUTPUT / 'results.json')['results']
    for tag in GEOMETRY:
        p = ledger(data, rescue.OUTPUT, f'{tag}-predictions.csv', geom[tag]['ledger_sha256'])
        np.testing.assert_array_equal(p[..., 1], baseline[..., 1])
        out[tag] = anchor + (p - baseline)
    neighborhood = read_json(local.OUTPUT / 'results.json')['results']['exploratory']['ledger_sha256']
    out['phase11-neighborhood'] = (anchor + ledger(data, local.OUTPUT, 'exploratory-predictions.csv', neighborhood) - baseline).clip(0.)
    return anchor, out


def mix_weights(values, truth, normalizer, shrink, max_change):
    guesses = values.reshape(-1, values.shape[-1]) / normalizer
    target = np.broadcast_to(truth, values.shape[:-1]).ravel() / normalizer
    initial = np.eye(values.shape[-1])[0]
    columns = guesses - guesses[:, :1]

    def risk(w):
        error = guesses[:, 0] + columns @ w - target
        smooth = np.hypot(error, .03)
        return smooth.mean() + shrink * np.square(w-initial).sum(), columns.T @ (error/smooth) / len(error) + 2*shrink*(w-initial)

    weights = minimize(risk, initial, jac=True, method='SLSQP', constraints={'type': 'eq', 'fun': lambda w: w.sum()-1.,
                                                                          'jac': lambda w: np.ones_like(w)},
                       bounds=[(1.-max_change, 1.)]+[(0., max_change)]*(len(initial)-1),
                       options={'maxiter': 130, 'ftol': 1.e-10})
    if not weights.success or not np.isfinite(weights.x).all():
        raise RuntimeError(f'Convex blend optimization failed: {weights.message}')
    return weights.x


def choose_per_row(known, target, held, penalty, threshold):
    def signals(rows, selected):
        base = np.log1p(rows[..., :1])
        relative = np.log1p(rows[..., 1:]) - base
        first = relative[..., selected:selected+1]
        return np.concatenate((base, base**2, first, first * base, np.median(relative, axis=-1, keepdims=True),
                               np.ptp(relative, axis=-1, keepdims=True), (relative > 0.).mean(-1,keepdims=True)), -1)

    gain = np.abs(known[..., :1] - target[..., None]) - np.abs(known[..., 1:] - target[..., None])
    moves = known[..., 1:] - known[..., :1]
    query_moves = held[..., 1:] - held[..., :1]
    q_gain = np.full_like(query_moves, -np.inf)
    for k in range(gain.shape[-1]):
        valid = np.abs(moves[..., k]) > .02
        if valid.sum() < 18:
            continue
        x, q = signals(known, k)[valid], signals(held, k)
        center = np.median(x, axis=0)
        spread = x.std(0).clip(.03)
        x, q = [((z-center)/spread).clip(-5.,5.) for z in (x,q)]
        y = gain[..., k][valid] / np.abs(moves[..., k][valid])
        x_offset = x.mean(0)
        x -= x_offset
        coeff = np.linalg.solve(x.T@x + penalty*len(x)*np.eye(x.shape[-1]), x.T@(y-y.mean()))
        estimated = (q - x_offset) @ coeff + y.mean()
        q_gain[..., k] = np.where((estimated > threshold) & (np.abs(query_moves[...,k]) > .02),
                                  estimated * np.abs(query_moves[..., k]), -np.inf)
    chosen = q_gain.argmax(-1)
    return np.where(np.isfinite(q_gain.max(-1)), np.take_along_axis(held[..., 1:], chosen[..., None], -1)[..., 0], held[..., 0])


def forecast(train, truth, held, policy, scale):
    style, a, b = policy
    if style == 'single':
        return held[..., a]
    if style == 'simplex':
        return held @ mix_weights(train, truth, scale, a, b)
    return choose_per_row(train, truth, held, a, b)


def offers(data, training_pred, expected, split, indices, names):
    fit_options = [('single', k, None) for k in range(1, len(names))]
    fit_options += list(product(('simplex',), (.0001, .003, .02), (.3, .7, 1.)))
    fit_options += list(product(('local-gain',), (.1, .5), (0., .15, .35)))
    parent = training_pred[..., 0]
    chosen = []
    for i in (0, 1):
        guesses = training_pred[..., i, :]
        truth = expected[:, i:i+1]
        groups = {name: np.zeros(len(parent), bool) for name in stack.bins(data, data.train, data.train, i)}
        for (f, h), (known, held) in zip(indices, split, strict=True):
            for name, bit in stack.bins(data, known, held, i).items():
                groups[name][h] = bit
        entries = []
        for opt in fit_options:
            p = np.full_like(parent[..., i], np.nan)
            for f, h in indices:
                p[h] = forecast(guesses[f], truth[f], guesses[h], opt, truth[f].mean())
            if not np.isfinite(p).all():
                raise ValueError('A complement candidate missed held input predictions.')
            old = parent[..., i]
            summary = stack.quantify(p, old, truth, groups)
            difference = np.abs(p-truth) - np.abs(old-truth)
            deltas = [float(difference[h].mean()) for _, h in indices]
            wins = int(sum(z < 0. for z in deltas))
            eligible = summary['overall'] < 0. and wins >= 4 and all(summary[k] <= 0. for k in ('mape_pp', *groups))
            entries.append({'policy': opt, 'fold_changes': deltas, 'fold_wins': wins, 'eligible': eligible, 'assessment': summary})
        entries.sort(key=lambda r: r['assessment']['overall'])
        chosen.append({'strict': next((r for r in entries if r['eligible']), None), 'minimum-oof': entries[0],
                       'best-simplex': next(r for r in entries if r['policy'][0]=='simplex'),
                       'best-local-gain': next(r for r in entries if r['policy'][0]=='local-gain'), 'candidates': entries})
    return chosen


def oracle(data, anchor, table, true, query):
    candidates = np.stack([anchor, *table.values()], -1)
    target = true[:, None]
    best = np.abs(candidates-target[..., None]).argmin(-1)
    pick = np.take_along_axis(candidates,best[..., None],axis=-1)[...,0]
    within = np.clip(target, candidates.min(-1), candidates.max(-1))
    low, high = candidates.min(-1), candidates.max(-1)
    ordinary = np.abs(anchor-target)
    unexplained = np.abs(within-target)
    def summarize(fc):
        return {**metrics(data, fc, query), 'views': int(fc.shape[0] * fc.shape[1])}

    return {'fixed_parent': summarize(anchor), 'best_per_photo_per_endpoint': summarize(pick),
            'within_candidate_envelope': summarize(within),
            'truth_above_all_candidates_percent': (100 * (target > high).mean((0,1))).tolist(),
            'truth_below_all_candidates_percent': (100 * (target < low).mean((0,1))).tolist(),
            'absolute_error_remaining_even_with_envelope_pct': (100*unexplained.sum((0,1))/ordinary.sum((0,1))).tolist(),
            'requires_known_held_truth': True}


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    old, sources, labels, split, folds, receipts = train_sources(data)
    names = ['guarded-parent', *sources]
    training = np.stack([old, *sources.values()], -1)
    selection = offers(data, training, labels, split, folds, names)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'sources': receipts,
                       'original_folds': [h.tolist() for _, h in split], 'candidate_order': names, 'choices': selection,
                       'historical_test_evaluations': 0})
    base, by_arm = dev_sources(data)
    test = np.stack([base, *(by_arm[k] for k in list(sources))], -1)
    truth = data.targets[data.val].astype(np.float64)
    records = {}
    for label in ('strict','minimum-oof','best-simplex','best-local-gain','phase7-plus-protected'):
        pred = base.copy()
        if label == 'phase7-plus-protected':
            pred[..., 0] = by_arm['high-primary-control'][..., 0]
        else:
            for i in (0,1):
                item=selection[i][label]
                if item:
                    pred[...,i]=forecast(training[...,i,:],labels[:,i:i+1],test[...,i,:],item['policy'],labels[:,i].mean())
        path=OUTPUT/f'{label}-predictions.csv'
        save_predictions(path, data, pred, data.val)
        np.testing.assert_array_equal(stack.open_ledger(path,data), pred)
        scored = metrics(data,pred,data.val)
        exclusion = np.argmax(np.abs(((np.abs(pred-truth[:,None])-np.abs(base-truth[:,None])) / labels.mean(0)).mean((1,2))))
        a=np.abs(pred-truth[:,None])-np.abs(base-truth[:,None])
        records[label]={'dev_metrics': scored, 'paired_vs_protected': stack.paired(data,base,pred), 'ledger_sha256': sha256(path),
                        'highest_influence_object': data.objects[data.val[exclusion]]['object_id'],
                        'delta_excluding_highest_influence_pp': float(100*(np.delete(a, exclusion,0)/labels.mean(0)).mean()),
                        'strata': [stack.quantify(pred[...,t],base[...,t],truth[:,t:t+1],stack.bins(data,data.train,data.val,t)) for t in (0,1)]}
        print(label, scored, flush=True)
    spectrum={'train': oracle(data,old,sources,labels,data.train), 'development': oracle(data,base,by_arm,truth,data.val)}
    atomic_json(OUTPUT/'results.json', {'dataset': data.fingerprint, 'training_lock_sha256':sha256(lock), 'complement':records,
                                     'headroom_diagnostic':spectrum, 'historical_test_evaluations':0})
    print('Held-label headroom:',spectrum,flush=True)


if __name__=='__main__':
    run()
