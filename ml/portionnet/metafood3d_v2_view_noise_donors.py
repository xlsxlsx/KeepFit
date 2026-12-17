"""Transfer persistent amount errors using each training specimen's measured camera noise."""

from itertools import product

import numpy as np
from scipy.stats import spearmanr

from . import metafood3d_v2_large_recipe_volume as large
from .common import atomic_json, read_json, sha256


model = large.model
OUTPUT = large.OUTPUT.parent / 'portionnet-donor-view-noise-v1'
NOISE = ('measured', 'uniform', 'permuted')


def changes(data, bank, similarity, fit, held, base):
    donors, visual, _, confidence, rows = model.gallery.nearest(data, bank, similarity, fit, held, 'none')
    f = np.searchsorted(data.train, fit)
    d = np.searchsorted(f, donors)
    np.testing.assert_array_equal(f[d], donors)
    parents = np.log(bank['ref'][f])
    centers = parents.mean(1)
    residual = np.log(data.targets[fit].astype(float)) - centers
    sample_var = parents.var(1, ddof=1)
    pool = np.median(sample_var, axis=0).clip(.015 ** 2)
    # With only three independent angle predictions, shrink the two sample degrees of
    # freedom toward four prior degrees of freedom; the effective count stays per food.
    var = (2 * sample_var + 4 * pool) / 6
    near_noise = var.copy()
    rng = np.random.default_rng(678)
    for t in (0, 1):
        # Exchange the uncertainty between similarly sized predicted training portions.
        for group in np.array_split(np.argsort(centers[:, t]), 8):
            near_noise[group,t] = rng.permutation(var[group,t])
    query = np.log(base)[:,None,:]
    distance = query - centers[d]
    out = {}
    for mode, noise in [('measured', var), ('permuted', near_noise), ('uniform', np.broadcast_to(pool, var.shape))]:
        for offset in (.18, .40):
            # A similar-looking new portion can still differ from every stored specimen.
            spread = noise[d] + offset ** 2
            logw = np.log(visual.clip(1.e-12))[:,:,None] - .5 * (distance ** 2 / spread + np.log(spread))
            w = np.exp(logw - logw.max(1, keepdims=True))
            w /= w.sum(1, keepdims=True)
            # Expected clean prediction given donor and query: Gaussian observation noise
            # shrinks only the part of the observed difference attributable to camera angle.
            shrink = noise[d] / spread
            for kind, transfer in [('persistent', residual[d]), ('posterior', residual[d] - shrink * distance)]:
                delta = (w * transfer).sum(1)
                neff = 1 / (w ** 2).sum(1)
                agrees = abs((w * np.sign(transfer)).sum(1)) >= .65
                for gate, mask in [('all', True), ('agreement', agrees & (neff >= 2) & (confidence[:,None] >= .65))]:
                    out[mode, offset, kind, gate] = np.where(mask, delta, 0.).clip(-.5,.5)
    return rows, out


def cv_record(diff, folds, truth):
    by_food = diff.reshape(-1, 3).mean(1)
    return {'mean':float(diff.mean()), 'high':float(diff[truth >= np.quantile(truth, .75)].mean()),
            'drop_best':float(np.sort(by_food)[1:].mean()), 'wins':int(sum(diff[h].mean() < 0 for h in folds))}


def cross_validate(data, bank, sim, views, codes, rule, seed):
    raw = bank['ref'].reshape(-1, 2)
    ids = bank['ids'][:len(raw)]
    truth = data.targets[ids]
    ref = raw.copy()
    motion, folds = {}, []
    for fit, held in data.folds(seed):
        h = np.flatnonzero(np.isin(ids, held))
        bounds, loc = large.merge.proposals(data, bank, sim, views, codes, fit, held, raw[h])
        np.testing.assert_array_equal(loc, h)
        f = np.searchsorted(data.train, fit)
        ref[h,0] *= np.exp(large.candidates(bounds, raw[h], bank['ref'][f])[rule])
        loc, proposals = changes(data, bank, sim, fit, held, raw[h])
        np.testing.assert_array_equal(loc, h)
        for k,v in proposals.items():
            motion.setdefault(k, np.full_like(raw, np.nan))[h] = v
        folds.append(h)
    scores = {}
    for k, delta in motion.items():
        assert np.isfinite(delta).all()
        for t, step in product((0, 1), (.125, .375)):
            p = ref[:, t] * np.exp(step * delta[:, t])
            scores[k + (t, step)] = cv_record(abs(p - truth[:, t]) - abs(ref[:, t] - truth[:, t]), folds, truth[:, t])
    return scores


def noise_check(p, truth):
    x = np.log(p)
    v = x[:,::2].std(1)
    residual = abs(x[:,1::2].mean(1) - np.log(truth))
    return {'spearman_disjoint_angles': [float(spearmanr(v[:,t], residual[:,t]).statistic) for t in (0, 1)],
            'odd_even_noise_rank': [float(spearmanr(v[:,t], x[:,1::2,t].std(1)).statistic) for t in (0, 1)]
                if p.shape[1] > 3 else None,
            'relative_multiplicative_error_by_dispersion_quartile': [
                [float(np.expm1(residual[ix,t]).mean()) for ix in np.array_split(np.argsort(v[:,t]),4)] for t in (0,1)]}


def run():
    data = model.Development.load(model.PREPARED)
    bank = model.gallery.gallery.inputs(data)
    sim = model.gallery.image_scores(data, bank)['three-views']
    appearance, proof = model.representations(data)
    _, codes, _ = model.gallery.gallery.prior.prior.workbook(data, data.train)
    report = read_json(large.OUTPUT/'confirmation.json')
    rule = tuple(report['chosen_after_confirmation'])
    print('Training-only folds', flush=True)
    scores = [cross_validate(data, bank, sim, appearance, codes, rule, seed) for seed in (7,53)]
    passes = lambda r: r['mean'] < 0 and r['high'] <= 0 and r['drop_best'] < 0 and r['wins'] >= 4
    choices = {}
    for label in ('measured', 'uniform', 'forced'):
        picks = []
        for t in (0,1):
            name = 'measured' if label == 'forced' else label
            keys = [k for k in scores[0] if k[0] == name and k[-2] == t]
            if label != 'forced':
                keys = [k for k in keys if all(passes(s[k]) for s in scores)]
            picks.append(min(keys, key=lambda k: np.mean([s[k]['mean'] for s in scores]), default=None))
        choices[label] = picks
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock, {'source':sha256(__file__), 'baseline_rule':rule, 'reference':bank['proof'], 'features':proof,
        'reliability_prior_df':4, 'selection_seeds':[7,53], 'confirmation_seed':139, 'choices':choices,
        'scores':[{'rule':k,'runs':[s[k] for s in scores]} for k in scores[0]], 'dev_labels_for_choice':0})
    third = cross_validate(data, bank, sim, appearance, codes, rule, 139)
    confirmed = [k if k and passes(third[k]) else None for k in choices['measured']]
    conf = OUTPUT/'confirmation.json'
    atomic_json(conf,{'training_lock':sha256(lock),'confirmed':confirmed,
        'third':[{'rule':k,'run':third[k]} for k in sorted(set(filter(None, sum(choices.values(),[]))))]})
    parent_path = large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(parent_path) == read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    parent = model.open_ledger(parent_path,data)
    original = model.gallery.gallery.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    assert sha256(original) == read_json(original.with_name('results.json'))['results']['locked']['ledger_sha256']
    raw = model.open_ledger(original,data)
    loc, proposals = changes(data,bank,sim,data.train,data.val,raw.reshape(-1,2))
    np.testing.assert_array_equal(bank['ids'][loc], np.repeat(data.val, parent.shape[1]))
    outcomes = {}
    compare = dict(choices, confirmed=confirmed)
    for alternative in ('uniform','permuted'):
        compare['forced-'+alternative] = [(alternative, *k[1:]) for k in choices['forced']]
    for name, choices_here in compare.items():
        vals = parent.reshape(-1,2).copy()
        for t,k in enumerate(choices_here):
            if k:
                vals[:,t] *= np.exp(k[-1] * proposals[k[:4]][:,t])
        vals = vals.reshape(parent.shape)
        file = OUTPUT/(name+'-predictions.csv')
        model.save_predictions(file, data, vals, data.val)
        np.testing.assert_array_equal(vals, model.open_ledger(file,data))
        err = abs(vals-data.targets[data.val,None])-abs(parent-data.targets[data.val,None])
        high = data.targets[data.val] >= np.quantile(data.targets[data.train],.75,axis=0)
        outcomes[name] = {'metrics':model.metrics(data,vals,data.val),'paired':model.paired(data,parent,vals),
            'high_change_ml_kcal':[float(err[high[:,t],:,t].mean()) for t in (0,1)],
            'changed':(abs(vals-parent)>1e-8).sum((0,1)).tolist(), 'ledger_sha256':sha256(file)}
    diagnostic = {'train_three_views':noise_check(bank['ref'],data.targets[data.train]),
                  'dev_twenty_views':noise_check(parent,data.targets[data.val])}
    atomic_json(OUTPUT/'results.json',{'confirmation':sha256(conf),'parent_sha256':sha256(parent_path),
        'parent_metrics':model.metrics(data,parent,data.val),'outcomes':outcomes,'noise_checks':diagnostic,
        'objects_train_dev_test_evaluated':[len(data.train),len(data.val),0]})
    print('Rules',choices,confirmed,'scores',{n:v['metrics']['selection_score'] for n,v in outcomes.items()},flush=True)


if __name__ == '__main__':
    run()
