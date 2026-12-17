"""Transfer training-only weight, density, and point-cloud thickness to a single RGB."""

from itertools import product
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as visual
from . import metafood3d_v2_single_consensus_gain as incumbent
from . import metafood3d_v2_single_short_axis as short_axis
from . import metafood3d_v2_target_joint as joint
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/portionnet-physical-multitask-v1')
ARMS = ('direct', 'thickness', 'physical', 'physical-shuffled', 'factorized')
STRENGTHS = (.125, .25, .5, .75, 1.)
CALORIE_PATHS = ('physical-volume-path', 'physical-mass-path', 'factorized-volume-path',
                 'factorized-mass-path', 'density-over-shuffled')


class Model(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.image = nn.Sequential(nn.Linear(width, 80), nn.LayerNorm(80), nn.SiLU(), nn.Dropout(.18),
                                   nn.Linear(80, 48), nn.LayerNorm(48), nn.SiLU())
        self.correction = nn.Sequential(nn.Linear(50, 32), nn.SiLU(), nn.Linear(32, 2))
        self.auxiliary = nn.Linear(48, 4)
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def prediction(self, image, baseline):
        x = torch.cat((image, (baseline - 4.5) / 2.), dim=1)
        return baseline + .60 * self.correction(x).tanh()


def fold_features(banks, fit, query):
    pairs = []
    for bank in banks[:3]:
        # Fit the appearance basis to independent foods. Each query keeps only its own image.
        sampler = PCA(n_components=32, svd_solver='randomized', random_state=114)
        sampler.fit(bank[fit].mean(1))
        pairs.append(tuple(sampler.transform(bank[ids].reshape(-1, bank.shape[-1])).reshape(len(ids), VIEWS, -1)
                           for ids in (fit, query)))
    pairs.extend(tuple(bank[ids] for ids in (fit, query)) for bank in banks[3:])
    a, b = (np.concatenate([part[side] for part in pairs], axis=-1) for side in (0, 1))
    flat = a.reshape(-1, a.shape[-1])
    center = np.median(flat, axis=0)
    spread = flat.std(0).clip(.018)
    return tuple(torch.as_tensor(((m - center) / spread).clip(-5., 5.), dtype=torch.float32) for m in (a, b))


def training_labels(data):
    mass = training_mass(data)[data.train].astype(np.float64)
    thickness, point_hash = short_axis.native_dimensions(data, data.train)
    volume, energy = data.targets[data.train].astype(np.float64).T
    labels = np.column_stack((thickness[:, 0], np.log(mass),
                              np.log(mass / volume), np.log(energy / mass)))
    weights = data.targets[data.train].astype(np.float64).mean(0)
    return labels, weights, point_hash


def fit_model(features, query, slots, anchor, held, truth, auxiliary, shuffled, amount_scale, arm, seed):
    torch.manual_seed(seed)
    model = Model(features.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.035)
    # The same target scale is shared by true and shuffled variants, as is initialization.
    location = torch.as_tensor(auxiliary.mean(0), dtype=torch.float32)
    spread = torch.as_tensor(auxiliary.std(0).clip(.08), dtype=torch.float32)
    targets = shuffled if arm == 'physical-shuffled' else auxiliary
    targets = (torch.as_tensor(targets, dtype=torch.float32) - location) / spread
    answer = torch.as_tensor(truth, dtype=torch.float32)
    label = answer.clamp_min(.01).log()
    baseline, evaluated = (torch.as_tensor(x, dtype=torch.float32).clamp_min(.01).log() for x in (anchor, held))
    scale = torch.as_tensor(amount_scale, dtype=torch.float32)
    training_slots = torch.as_tensor(slots)
    slots_per_food = slots.shape[1]
    n = len(features)
    rng = np.random.default_rng(seed)
    for _ in range(26):
        for ids in torch.randperm(n).split(48):
            actual = label[ids].repeat_interleave(slots_per_food, 0)
            original = baseline[ids].flatten(0, 1)
            known = features[ids[:, None], training_slots[ids]].flatten(0, 1)
            support = torch.as_tensor(rng.integers(0, VIEWS, (len(ids), 3)))
            views = features[ids[:, None], support].flatten(0, 1)
            latent, prior_latent = model.image(torch.cat((known, views))).chunk(2)
            estimation = model.prediction(latent, original)
            loss = .45 * F.smooth_l1_loss(estimation, actual, beta=.35)
            loss += F.smooth_l1_loss(estimation.exp() / scale, actual.exp() / scale, beta=.16)
            if arm != 'direct':
                lessons = model.auxiliary(prior_latent)
                expected = targets[ids].repeat_interleave(support.shape[1], 0)
                columns = slice(0, 1) if arm == 'thickness' else slice(None)
                loss += .30 * F.smooth_l1_loss(lessons[:, columns], expected[:, columns], beta=.35)
            if arm == 'factorized':
                pieces = model.auxiliary(latent) * spread + location
                factored = estimation[:, 0] + pieces[:, 2] + pieces[:, 3]
                loss += .25 * F.smooth_l1_loss(factored, actual[:, 1], beta=.35)
                loss += .12 * F.smooth_l1_loss(estimation[:, 0] + pieces[:, 2], pieces[:, 1], beta=.20)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        inputs = query.flatten(0, 1)
        guess = model.image(inputs)
        log_prediction = model.prediction(guess, evaluated.flatten(0, 1))
        direct = (log_prediction - evaluated.flatten(0, 1)).reshape(held.shape)
        components = model.auxiliary(guess) * spread + location
        # A dry-run without any further held photo verifies single-image independence.
        single = model.prediction(model.image(inputs[:1]), evaluated.flatten(0, 1)[:1])
        torch.testing.assert_close(single[0], log_prediction[0], atol=1.e-5, rtol=1.e-5)
        return direct.numpy().astype(np.float64), components.reshape(*held.shape[:2], 4).numpy().astype(np.float64)


def forecast(data, inputs, labels, amount_scale, slots, split, anchor, held):
    fit, query = split
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('A held food entered training.')
    f = np.searchsorted(data.train, fit)
    fit_x, query_x = fold_features(inputs, fit, query)
    if held.shape[1] != VIEWS:
        h = np.searchsorted(data.train, query)
        query_x = query_x[torch.arange(len(query))[:, None], torch.as_tensor(slots[h])]
    train_y = data.targets[fit].astype(np.float64)
    shuffled = short_axis.shuffled(labels[f], data.classes[fit])
    return {arm: tuple(np.mean(z, axis=0) for z in zip(*[
            fit_model(fit_x, query_x, slots[f], anchor, held, train_y, labels[f], shuffled,
                      amount_scale, arm, seed) for seed in (17, 79)
        ], strict=True)) for arm in ARMS}


def apply(base, delta, weight, protect, limit):
    if protect == 'upper':
        delta = np.where((base >= limit) & (delta < 0.), 0., delta)
    return base * np.exp(weight * delta.clip(-.55, .55))


def corrections_from_heads(base, direct, lessons):
    out = dict(direct)
    for arm in ('thickness', 'physical', 'factorized'):
        out[arm + '-over-direct'] = direct[arm] - direct['direct']
    log_volume, log_energy = np.moveaxis(np.log(base.clip(.01)), -1, 0)
    for arm in ('physical', 'factorized'):
        _, grams, bulk, energy_per_gram = np.moveaxis(lessons[arm], -1, 0)
        volume_from_head = log_volume + direct[arm][..., 0]
        for path, log_calories in (('volume-path', volume_from_head + bulk + energy_per_gram),
                                   ('mass-path', grams + energy_per_gram)):
            out[arm + '-' + path] = np.stack((np.zeros_like(log_energy), log_calories - log_energy), -1)
    density_update = (lessons['physical'][..., 2:] - lessons['physical-shuffled'][..., 2:]).sum(-1)
    out['density-over-shuffled'] = np.stack((np.zeros_like(log_energy), density_update), -1)
    return out


def screen(truth, base, oof, fold, net):
    choice, trials = [], []
    for t in range(2):
        baseline = abs(base[..., t] - truth[:, t:t+1])
        large = truth[:, t] >= np.quantile(truth[:, t], .75)
        options = []
        complete = [mode for mode in net if t == 1 or mode not in CALORIE_PATHS]
        for mode, strength, guard in product(complete, STRENGTHS, ('all', 'upper')):
            compare = oof[mode][..., t]
            predicted = apply(base[..., t], compare, strength, guard, fold['limit'][..., t])
            change = (abs(predicted - truth[:, t:t+1]) - baseline).mean(1)
            by_fold = np.asarray([change[k].mean() for k in fold['rows']])
            relative = float(100. * (change / truth[:, t]).mean())
            tail = float(change[large].mean())
            options.append({'config': [mode, strength, guard], 'change': float(change.mean()), 'p75_change': tail,
                            'fold_changes': by_fold.tolist(), 'mape_pp': relative,
                            'eligible': bool((by_fold < 0).sum() >= 4 and relative <= 0 and tail <= 0)})
        options.sort(key=lambda entry: entry['change'])
        choice.append({'locked': next((x for x in options if x['eligible'] and x['change'] < 0), None),
                       'best-training': options[0]})
        trials.append(options)
    return choice, trials


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    initial, slots, donors, _, parent, veto, proof = joint.sources(data)
    truth = data.targets[data.train].astype(np.float64)
    splits, anchor, nested = joint.nested_bases(data, initial, donors, truth, parent, veto)
    rgb, outline, dino_hash = visual.rgb_inputs(data)
    depth, density = visual.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    labels, scales, cloud_hash = training_labels(data)
    bank = (*rgb, outline, depth)
    scratch = {arm: np.zeros_like(anchor) for arm in ARMS}
    auxiliaries = {arm: np.zeros((*anchor.shape[:2], 4)) for arm in ARMS}
    limits = np.zeros((len(anchor), 1, 2))
    print('Fitting grouped physical auxiliary models', flush=True)
    for i, ((fit, held), fitted_anchor) in enumerate(zip(splits, nested, strict=True), start=1):
        assignments = forecast(data, bank, labels, scales, slots, (data.train[fit], data.train[held]),
                               fitted_anchor[fit], anchor[held])
        for arm, (correction, physical) in assignments.items():
            scratch[arm][held], auxiliaries[arm][held] = correction, physical
        limits[held] = np.quantile(fitted_anchor[fit], .75, axis=(0, 1))
        print('Held-food model fold', i, flush=True)
    corrections = corrections_from_heads(anchor, scratch, auxiliaries)
    fold = {'limit': limits, 'rows': [held for _, held in splits]}
    choices, trials = screen(truth, anchor, corrections, fold, tuple(corrections))
    setup = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'point_cloud_sha256': cloud_hash,
             'dino_features_sha256': dino_hash, 'depth_features_sha256': density['features_sha256'],
             'source_ledgers': proof, 'historical_test_evaluations': 0, 'images_per_prediction': 1,
             'fit_physical_label_columns': ['log_short_axis', 'log_mass', 'log_grams_per_ml', 'log_kcal_per_gram']}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    oof = OUTPUT / 'training-oof.npz'
    np.savez_compressed(oof, ids=data.train, slots=slots, anchor=anchor, **corrections)
    lock = OUTPUT / 'training-lock.json'
    oof_guesses = {arm: metrics(data, anchor * np.exp(deltas), data.train) for arm, deltas in scratch.items()}
    physical_errors = {arm: np.abs(y - labels[:, None]).mean(axis=(0, 1)).tolist() for arm, y in auxiliaries.items()
                       if arm in ('physical', 'physical-shuffled', 'factorized')}
    atomic_json(lock, {**setup, 'training_oof_sha256': sha256(oof), 'choices': choices, 'trials': trials,
                       'unshrunk_oof': oof_guesses, 'auxiliary_oof_mae_log_units': physical_errors,
                       'development_labels_used_to_select': 0})
    active_path = incumbent.OUTPUT / 'unit-cap-predictions.csv'
    confirmed = read_json(incumbent.OUTPUT / 'results.json')['results']['unit-cap']['sha256']
    if sha256(active_path) != confirmed:
        raise ValueError('The current combined reference changed.')
    active = open_ledger(active_path, data)
    train_parent = open_ledger(joint.tail.OUTPUT / 'locked-predictions.csv', data)
    models = forecast(data, bank, labels, scales, slots, (data.train, data.val), anchor, train_parent)
    residual = corrections_from_heads(train_parent, {arm: x for arm, (x, _) in models.items()},
                                       {arm: y for arm, (_, y) in models.items()})
    results = {}
    for name, reference in (('combined', active), ('matched', train_parent)):
        for tag in ('locked', 'best-training'):
            forecasted = reference.copy()
            for t, options in enumerate(choices):
                rule = options[tag]
                if rule is not None:
                    arm, weight, guard = rule['config']
                    lim = np.quantile(anchor[..., t], .75)
                    forecasted[..., t] = apply(reference[..., t], residual[arm][..., t], weight, guard, lim)
            path = OUTPUT / f'{name}-{tag}-predictions.csv'
            save_predictions(path, data, forecasted, data.val)
            np.testing.assert_array_equal(open_ledger(path, data), forecasted)
            results[name + '-' + tag] = {'metrics': metrics(data, forecasted, data.val),
                                        'paired': paired(data, reference, forecasted), 'ledger_sha256': sha256(path)}
    control = {arm: metrics(data, train_parent * np.exp(residual[arm]), data.val) for arm in (*ARMS, *CALORIE_PATHS)}
    output = {'training_lock_sha256': sha256(lock), 'combined_reference': metrics(data, active, data.val),
              'matched_reference': metrics(data, train_parent, data.val), 'development': results,
              'unshrunk_matched_development': control, 'historical_test_evaluations': 0}
    atomic_json(OUTPUT / 'results.json', output)
    print('Physical multitask results', {k: v['metrics']['selection_score'] for k, v in results.items()}, flush=True)


if __name__ == '__main__':
    run()
