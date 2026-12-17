"""Learn within-recipe changes in portion size using independent portions and their native scan shells."""

from itertools import product

import numpy as np

from . import metafood3d_v2_projected_scale as ruler
from . import metafood3d_v2_shell_mass_recipe as recipe
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = ruler.OUTPUT.parent / 'portionnet-recipe-shell-slopes-v1'
MODES = ('center-only', 'direct-size', 'residual-size')
GATES = ('all-supported', 'confident', 'larger-than-typical')
STEPS = (.125, .5, 1.)


def weighted_slope(x, y, weights, prior, ridge):
    """Shrink an origin-constrained robust within-recipe slope toward a shared slope."""
    estimate = prior
    for _ in range(8):
        residual = y - x[:, None] * estimate
        effective = weights[:, None] * np.minimum(1., .35 / np.abs(residual).clip(.0001))
        estimate = (ridge * prior + (effective * x[:, None] * y).sum(0)) / (
            ridge + (effective * x[:, None] ** 2).sum(0))
    return estimate.clip(-2., 2.)


def recipe_fit(codes, log_shell, y, parent, shuffled):
    unique, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)
    x = log_shell.copy()
    if shuffled:
        rng = np.random.default_rng(6301)
        for i in np.flatnonzero(counts > 1):
            locations = np.flatnonzero(inv == i)
            x[locations] = x[rng.permutation(locations)]
    # The first two outcomes fit physical amount, the other two fit the unexplained parent error.
    outcomes = np.column_stack((y, y - parent))
    xs, ys, ws = [], [], []
    centers = np.zeros(len(unique))
    amounts = np.zeros((len(unique), 2))
    support = np.zeros(len(unique))
    indices = []
    for group, count in enumerate(counts):
        sel = np.flatnonzero(inv == group)
        centers[group] = np.median(x[sel])
        amounts[group] = np.median(y[sel], axis=0)
        a, b = np.triu_indices(count, k=1)
        dx = x[sel[a]] - x[sel[b]]
        dy = outcomes[sel[a]] - outcomes[sel[b]]
        w = np.full(len(a), 2. / count)
        xs.append(dx)
        ys.append(dy)
        ws.append(w)
        indices.append((dx, dy, w))
        support[group] = np.ptp(x[sel])
    prior = weighted_slope(np.concatenate(xs), np.concatenate(ys), np.concatenate(ws), np.zeros(4), 2.)
    slopes = np.stack([weighted_slope(*v, prior, 1.5) for v in indices])
    return inv, counts, centers, amounts, support, slopes, prior


def forecasts(data, assets, fit, held, probability, parent, query_parent, shuffle=False):
    geo, recipe_rgb, codes = assets
    h, _, reg = ruler.forecast(data, geo, fit, held, probability)
    query_shell = 3 * reg['native_diameter'] + reg['shape']
    f = np.searchsorted(data.train, fit)
    observed = np.log(data.targets[fit].astype(float))
    donor_parent = np.log(parent[f]).mean(1)
    group, counts, center, typical, support, slopes, global_fit = recipe_fit(
        codes[f], geo[-1][1][f], observed, donor_parent, shuffle)
    ids, slots = geo[3][h], geo[4][h]
    normalize = ruler.physical.visible.visual.unit
    score = np.zeros((len(ids), len(fit)))
    for weight, rgb in ((.55, geo[0]), (.45, recipe_rgb)):
        score += weight * (normalize(rgb[ids, slots]) @ normalize(rgb[fit].mean(1)).T)
    nearest = np.argsort(-score, axis=1)[:, :12]
    sim = np.take_along_axis(score, nearest, axis=1)
    weight = np.exp(48 * (sim - sim[:, :1]))
    weight /= weight.sum(1, keepdims=True)
    votes = np.zeros((len(ids), len(counts)))
    np.add.at(votes, (np.arange(len(ids))[:, None], group[nearest]), weight)
    # One example cannot identify a within-recipe effect. Poorly separated examples provide little evidence.
    reliability = (counts >= 2) * np.minimum(1., support / .5)
    votes *= reliability
    delta = (query_shell[:, None] - center).clip(-1., 1.)
    parent_log = np.log(query_parent)
    modes = {
        'center-only': typical[None, :, :] - parent_log[:, None, :],
        'direct-size': typical[None, :, :] + delta[:, :, None] * slopes[None, :, :2] - parent_log[:, None, :],
        'residual-size': delta[:, :, None] * slopes[None, :, 2:],
    }
    out = {}
    for name, result in modes.items():
        for gate in GATES:
            use = votes
            if gate == 'confident':
                use = use * (votes.max(1, keepdims=True) >= .65)
            elif gate == 'larger-than-typical':
                use = use * (delta > .25)
            out[name, gate] = (use[:, :, None] * result.clip(-.65, .65)).sum(1)
    return h, out, {'groups':len(counts),'repeated_groups':int(np.sum(counts >= 2)),
        'foods_in_repeated_groups':int(counts[counts >= 2].sum()),'pooled_slopes':global_fit.tolist(),
        'mean_supported_vote':float(votes.sum(1).mean()), 'confident_photos':int((votes.max(1)>=.65).sum())}


def run():
    data = Development.load(PREPARED)
    pose = ruler.physical.pose.load(data)
    rgb, outline, image_hash = ruler.physical.visible.visual.rgb_inputs(data)
    depth, provenance = ruler.physical.visible.visual.checked_moge(
        ruler.physical.visible.DENSE, data, ruler.physical.visible.WEIGHT_SHA256)
    ir, ir_record = recipe.recipe.verify_features(data, recipe.recipe.IR_FEATURES, 768, ['recipe_crop'])
    _, codes, book_hash = recipe.workbook(data, data.train)
    ids, slots = pose['ids'], pose['slots']
    geo = (rgb[0], outline, depth, ids, slots, ruler.scans(data, data.train))
    assets = geo, ir[0], codes
    parent, parent_receipt = ruler.physical.parent.training_reference(data)
    base = parent.reshape(-1, 2)
    actual = data.targets[ids[:len(base)]]
    trials = {k:[] for k in product(MODES, GATES, STEPS, (0,1))}
    training = {}
    for seed in (7, 53):
        all_delta = {}
        folds = []
        training[str(seed)] = []
        for fit, held in data.folds(seed):
            ix = np.flatnonzero(np.isin(ids[:len(base)], held))
            h, pred, info = forecasts(data, assets, fit, held, pose[str(seed)][ix], parent, base[ix])
            np.testing.assert_array_equal(h, ix)
            folds.append(h)
            training[str(seed)].append(info)
            for key, values in pred.items():
                all_delta.setdefault(key, np.full_like(base, np.nan))[h] = values
        for (name, gate, step, endpoint), runs in trials.items():
            new = base[:, endpoint] * np.exp(step * all_delta[name, gate][:, endpoint])
            y = actual[:, endpoint]
            change = abs(new - y) - abs(base[:, endpoint] - y)
            grouped = change.reshape(-1, parent.shape[1]).mean(1)
            runs.append({'mean':float(change.mean()),'folds':[float(change[h].mean()) for h in folds],
                'large':float(change[y >= np.quantile(y,.75)].mean()), 'drop_best':float(np.sort(grouped)[1:].mean())})
    records = []
    for key, runs in trials.items():
        method, gate, step, endpoint = key
        eligible = all(r['mean'] < 0 and r['large'] <= 0 and r['drop_best'] < 0
            and sum(v < 0 for v in r['folds']) >= 4 for r in runs)
        records.append({'method':method,'gate':gate,'strength':step,'endpoint':endpoint,'runs':runs,
            'eligible':eligible,'mean':float(np.mean([r['mean'] for r in runs]))})
    choices = {}
    for name, methods, strict in [('locked',MODES[1:],True),('training-best',MODES[1:],False),('center-control',MODES[:1],False)]:
        choices[name] = [min((r for r in records if r['method'] in methods and r['endpoint'] == t and
            (not strict or r['eligible'])),key=lambda r:r['mean'],default=None) for t in (0,1)]
    OUTPUT.mkdir(exist_ok=True, parents=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock, {'dataset':data.fingerprint,'script':sha256(__file__),'image_features':image_hash,
        'shape_features':provenance['features_sha256'],'recipe_features':ir_record['sha256'],'workbook':book_hash,
        'parent':parent_receipt,'ruler_lock':sha256(ruler.OUTPUT/'training-lock.json'),'choices':choices,
        'records':records,'calibration':training,'dev_labels_in_choice':0})
    ledger = ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(ledger) != read_json(ledger.with_name('results.json'))['results']['locked']['ledger_sha256']:
        raise ValueError('Previous single-photo predictions changed.')
    anchor = open_ledger(ledger, data)
    before = anchor.reshape(-1, 2)
    _, forecast, diagnostics = forecasts(data, assets, data.train, data.val, pose['dev'], parent, before)
    _, scramble, _ = forecasts(data, assets, data.train, data.val, pose['dev'], parent, before, shuffle=True)
    results = {}
    for name, rules in (choices|{'shuffle-within-code':choices['training-best']}).items():
        current = before.copy()
        for t, r in enumerate(rules):
            if r:
                table = scramble if name == 'shuffle-within-code' else forecast
                current[:,t] *= np.exp(r['strength']*table[r['method'],r['gate']][:,t])
        current = current.reshape(anchor.shape)
        dest = OUTPUT/(name+'-predictions.csv')
        save_predictions(dest,data,current,data.val)
        np.testing.assert_array_equal(current,open_ledger(dest,data))
        d = abs(current-data.targets[data.val,None,:])-abs(anchor-data.targets[data.val,None,:])
        results[name] = {'metrics':metrics(data,current,data.val),'paired':paired(data,anchor,current),
            'large': [float(d[data.targets[data.val,t]>=np.quantile(data.targets[data.train,t],.75),:,t].mean()) for t in (0,1)],
            'changed':(abs(current-anchor)>1.e-8).sum((0,1)).tolist(),'hash':sha256(dest)}
    atomic_json(OUTPUT/'results.json',{'training_lock':sha256(lock),'reference':metrics(data,anchor,data.val),
        'diagnostics':diagnostics,'results':results,'historical_test_evaluations':0})
    print('Recipe native-size study', {k:v['metrics']['selection_score'] for k,v in results.items()},flush=True)


if __name__ == '__main__':
    run()
