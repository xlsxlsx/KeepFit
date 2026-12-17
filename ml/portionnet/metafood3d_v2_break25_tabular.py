"""Fit independent CPU RGB regressors and an object-disjoint OOF stack."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog
from scipy.special import softmax
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rgb import ASSETS


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-tabular-v1')
FOREGROUND = Path('research/portionnet/metafood3d-v2-under30-v1/foreground.npz')
PROFILES = Path('.cache/metafood3d-v2-profile-volume-v1/profiles.npy')
LABELS = ('volume', 'energy', 'mass', 'energy_per_gram', 'volume_per_gram')
def normalize(array):
    return array / np.linalg.norm(array, axis=-1, keepdims=True).clip(1e-8)


def scalar_targets(data):
    targets = np.zeros((len(data.objects), len(LABELS)), dtype=np.float32)
    volume, energy = data.targets[data.train].T
    mass = training_mass(data)[data.train]
    targets[data.train] = np.stack((volume, energy, mass, energy / mass, volume / mass), axis=-1)
    if np.min(targets[data.train]) <= 0.0:
        raise ValueError('Expected positive training volume, energy and mass for log regression.')
    return targets


def load_features(data, assets):
    paths = [assets / f'{name}.npy' for name in ('imagenet-crop', 'imagenet-full', 'spatial-texture')]
    raw = []
    for path in paths:
        ledger = read_json(path.with_suffix('.json'))
        if ledger['dataset_fingerprint'] != data.fingerprint:
            raise ValueError(f'Mismatched feature cache: {path}')
        value = np.load(path, allow_pickle=False).reshape(len(data.objects), VIEWS, 1280)
        raw.extend(normalize(value[..., start:stop]) for start, stop in ((0, 768), (768, 1280)))
    with np.load(FOREGROUND, allow_pickle=False) as ledger:
        if ledger['fingerprint'].item() != data.fingerprint:
            raise ValueError('Mismatched RGB foreground cache.')
        outline = ledger['features']
    ledger = read_json(PROFILES.with_suffix('.json'))
    if ledger['source']['dataset'] != data.fingerprint or ledger['output_sha256'] != sha256(PROFILES):
        raise ValueError('Mismatched RGB profile cache.')
    profile = np.load(PROFILES, allow_pickle=False)
    return raw, np.concatenate([outline, profile], axis=-1), [*paths, FOREGROUND, PROFILES]


def kernel_setup(raw, outline, fit, query):
    # Each reference is one training object. Every query is embedded independently.
    q = len(query) * VIEWS
    image_similarity = np.zeros((q, len(fit)), dtype=np.float32)
    components = []
    for source, weight in zip(raw, (.23, .17, .16, .14, .17, .13), strict=True):
        center = source[fit].mean((0, 1))
        reference = normalize(source[fit].mean(1) - center)
        view = normalize(source[query].reshape(q, -1) - center)
        cross = view @ reference.T
        common = reference @ reference.T
        image_similarity += weight * cross
        components.append((weight, cross, common, center, reference))
    scaler = StandardScaler().fit(outline[fit].reshape(len(fit) * VIEWS, -1))
    geometry = scaler.transform(outline[query].reshape(q, -1)).clip(-5, 5)
    anchors = scaler.transform(outline[fit].mean(1)).clip(-5, 5)
    geometry_linear = geometry @ anchors.T / geometry.shape[1]
    fit_geometry_linear = anchors @ anchors.T / geometry.shape[1]
    square = (geometry ** 2).mean(1)[:, None]
    anchor_square = (anchors ** 2).mean(1)
    geometry_distance = (square + anchor_square - 2 * geometry_linear).clip(0)
    fit_geometry_distance = (anchor_square[:, None] + anchor_square - 2 * fit_geometry_linear).clip(0)
    image_kernel = sum(w * (value + np.exp(3 * (value - 1))) for w, value, *_ in components)
    fit_image_kernel = sum(w * (value + np.exp(3 * (value - 1))) for w, _, value, *_ in components)
    kernel = image_kernel + .22 * geometry_linear + .3 * np.exp(-.55 * geometry_distance)
    square_kernel = fit_image_kernel + .22 * fit_geometry_linear + .3 * np.exp(-.55 * fit_geometry_distance)
    fitted_representation = [(weight, center, reference) for weight, _, _, center, reference in components]
    return kernel, square_kernel, image_similarity, (fitted_representation, scaler, anchors)


def regress_kernel(kernel, square_kernel, expected, penalties):
    average = expected.mean(0)
    residual = expected - average
    predictions, coefficients = [], []
    for penalty in penalties:
        regular = square_kernel.copy()
        regular.flat[::len(regular) + 1] += penalty
        weight = cho_solve(cho_factor(regular), residual)
        predictions.append(kernel @ weight + average)
        coefficients.append(weight)
    return predictions, (average, coefficients)


def weighted_quantile(values, strength, fraction=.5):
    index = np.argsort(values, axis=1)
    cumulative = np.take_along_axis(strength, index, 1).cumsum(1)
    slot = (cumulative < cumulative[:, -1:] * fraction).sum(1)
    return np.take_along_axis(values, index[np.arange(len(index)), slot, None], 1)[:, 0]


def priors(similarity, shape, expected, classes, fit, query):
    order = np.argsort(-similarity, axis=1)[:, :32]
    values = np.take_along_axis(similarity, order, 1)
    learned = softmax(values * 12., axis=1)
    areas = shape[query, :, 0].reshape(-1, 1) - np.median(shape[fit, :, 0], axis=1)[order]
    scale = np.exp((1.45 * areas).clip(-1.6, 1.6))
    all_values = expected[order]
    medians = np.stack([weighted_quantile(all_values[..., i], learned) for i in range(len(LABELS))], axis=1)
    scaled = all_values[..., :3] * scale[..., None]
    corrected = np.stack([weighted_quantile(scaled[..., i], learned) for i in range(3)], axis=1)
    known = classes[fit][order]
    probabilities = np.zeros((len(order), int(classes[fit].max()) + 1), dtype=np.float32)
    np.add.at(probabilities, (np.arange(len(order))[:, None], known), learned)
    # Compute statistics from the image's own reference affinities. A query has no class label.
    return medians, corrected, np.column_stack((
        np.log1p(medians), np.log1p(corrected), (all_values * learned[..., None]).sum(1),
        values[:, [0, 4, 15, 31]], probabilities.max(1), (probabilities ** 2).sum(1),
    ))


def supervised_features(raw, outline, fit, query, expected):
    nfit, nq = len(fit) * VIEWS, len(query) * VIEWS
    projections = []
    fit_features, query_features = [outline[fit].reshape(nfit, -1)], [outline[query].reshape(nq, -1)]
    for source in raw:
        object_features = source[fit].mean(1)
        objects = StandardScaler().fit(object_features)
        train_mean = objects.transform(object_features).clip(-6, 6)
        train_views = objects.transform(source[fit].reshape(nfit, -1)).clip(-6, 6)
        query_views = objects.transform(source[query].reshape(nq, -1)).clip(-6, 6)
        intrinsic = PCA(n_components=8, svd_solver='randomized', random_state=7).fit(train_mean)
        pl = PLSRegression(n_components=4, max_iter=250).fit(train_mean, np.log(expected))
        for original, dest in ((train_views, fit_features), (query_views, query_features)):
            dest.extend((intrinsic.transform(original), pl.transform(original)))
        projections.append((objects, intrinsic, pl))
    return np.concatenate(fit_features, axis=1), np.concatenate(query_features, axis=1), projections


def fold_fit(data, raw, outline, targets, fit, query, threads, seed):
    expected = targets[fit]
    kernel, square_kernel, similarity, representation = kernel_setup(raw, outline, fit, query)
    penalties = (.08, .35, 1.25)
    direct, independent = regress_kernel(kernel, square_kernel, expected, penalties)
    logged, logarithmic = regress_kernel(kernel, square_kernel, np.log(expected), penalties)
    prior, scale_prior, _ = priors(similarity, outline, expected, data.classes, fit, query)
    x_fit, x_query, projection = supervised_features(raw, outline, fit, query, expected)
    train_actual = np.repeat(expected, VIEWS, axis=0)
    predictions, trees = {}, {}
    for i, alpha in enumerate(penalties):
        predictions[f'kernel_absolute_{alpha}'] = direct[i][:, :2].clip(0)
        predictions[f'kernel_log_{alpha}'] = np.exp(logged[i][:, :2].clip(-5, 9))
    for mode in ('absolute', 'log'):
        target_slots = (0, 1) if mode == 'absolute' else (0, 1, 2, 3, 4)
        values = []
        for i in target_slots:
            goal = train_actual[:, i]
            if mode == 'log':
                goal = np.log(goal)
            tree = XGBRegressor(n_estimators=400, max_depth=3, learning_rate=.035, min_child_weight=6,
                                reg_lambda=5, subsample=.85, colsample_bytree=.8, max_bin=128,
                                n_jobs=threads, random_state=seed, objective='reg:absoluteerror',
                                device='cpu', tree_method='hist', verbosity=0)
            tree.fit(x_fit, goal)
            values.append(tree.predict(x_query))
            trees[f'{mode}:{LABELS[i]}'] = tree
        pred = np.stack(values, axis=1)
        if mode == 'log':
            predictions['tree_physical'] = np.exp(np.stack((pred[:, 2] + pred[:, 4],
                                                          pred[:, 2] + pred[:, 3]), axis=-1).clip(-5., 9.))
            pred = np.exp(pred.clip(-5., 9.))
        predictions[f'tree_{mode}'] = pred[:, :2].clip(0)
    predictions['appearance_prior'] = prior[:, :2]
    predictions['scale_corrected_prior'] = scale_prior[:, :2]
    state = dict(representation=representation, direct=independent, logarithmic=logarithmic,
                 projection=projection, trees=trees, fit=fit, penalties=penalties)
    return {key: value.reshape(len(query), VIEWS, 2) for key, value in predictions.items()}, state


def stack_weights(oof, observed, scale):
    # Linear programming learns one nonnegative unit-sum weight vector per physical target.
    from scipy.sparse import csr_matrix, eye, hstack, vstack

    weights = []
    all_values = np.stack(list(oof.values()), axis=-1)
    n, k = all_values.shape[0] * VIEWS, all_values.shape[-1]
    for target in range(2):
        predictions = all_values[..., target, :].reshape(n, k) / scale[target]
        values = np.repeat(observed[:, target], VIEWS) / scale[target]
        slack = -eye(n, format='csr')
        a = csr_matrix(predictions)
        constraints = vstack([hstack([a, slack]), hstack([-a, slack])], format='csr')
        equality = csr_matrix((np.ones(k), (np.zeros(k, dtype=int), np.arange(k))), shape=(1, k + n))
        result = linprog(np.r_[np.zeros(k), np.ones(n) / n], A_ub=constraints, b_ub=np.r_[values, -values],
                         A_eq=equality, b_eq=[1.], bounds=(0, None), method='highs')
        if not result.success:
            raise RuntimeError(f'OOF stack optimization failed: {result.message}')
        weights.append(result.x[:k])
    return np.asarray(weights)


def run(args):
    data = Development.load(args.prepared)
    raw, outline, sources = load_features(data, args.assets)
    targets = scalar_targets(data)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(dataset=data.fingerprint, seed=args.seed, input_views_per_prediction=1,
                    test_predictions=0, training_objects=len(data.train), development_objects=len(data.val),
                    targets=LABELS, model_selection='object-disjoint training OOF only',
                    source_sha256=sha256(Path(__file__)),
                    feature_sha256={str(path): sha256(path) for path in sources})
    atomic_json(args.output / 'protocol.json', protocol)
    oof = {}
    idx = np.full(len(data.objects), -1, dtype=np.int32)
    idx[data.train] = np.arange(len(data.train))
    folds = data.folds(args.seed)
    for number, (fit, held) in enumerate(folds, 1):
        print(f'Fitting object split {number}/{len(folds)}. {len(fit)} fitted, {len(held)} held.', flush=True)
        preds, _ = fold_fit(data, raw, outline, targets, fit, held, args.threads, args.seed)
        for arm, value in preds.items():
            holder = oof.setdefault(arm, np.full((len(data.train), VIEWS, 2), np.nan, dtype=np.float32))
            holder[idx[held]] = value
        print('Fold finished.', flush=True)
    if not all(np.isfinite(x).all() for x in oof.values()):
        raise ValueError('OOF did not cover all fitted specimens and views.')
    scale = data.targets[data.train].mean(0)
    observed = data.targets[data.train]
    chosen = stack_weights(oof, observed, scale)
    np.savez_compressed(args.output / 'training-oof.npz', **oof)
    print('Fitting final model with all training objects.', flush=True)
    predictions, state = fold_fit(data, raw, outline, targets, data.train, data.val, args.threads, args.seed)
    state.update(stack_weights=chosen, members=list(oof), targets=targets[data.train],
                 classes=data.classes[data.train], prior_outline=outline[data.train])
    joblib.dump(state, args.output / 'model.joblib', compress=3)
    oof['stack'] = (np.stack(list(oof.values()), axis=-1) * chosen).sum(-1)
    predictions['stack'] = (np.stack(list(predictions.values()), axis=-1) * chosen).sum(-1)
    results = {}
    for arm, value in predictions.items():
        score = metrics(data, value, data.val)
        fit_score = metrics(data, oof[arm], data.train)
        results[arm] = {'development': score, 'training_oof': fit_score}
        save_predictions(args.output / f'{arm}-validation.csv', data, value, data.val)
        print(f"{arm}: OOF {fit_score['selection_score']:.5f}. Development "
              f"{score['selection_score']:.5f}, {score['volume_mae_ml']:.2f} mL and "
              f"{score['energy_mae_kcal']:.2f} kcal.", flush=True)
    atomic_json(args.output / 'summary.json', dict(**protocol, results=results, weights=chosen.tolist(),
                arms=list(state['members']), checkpoint_sha256=sha256(args.output / 'model.joblib')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    with threadpool_limits(args.threads):
        run(args)
