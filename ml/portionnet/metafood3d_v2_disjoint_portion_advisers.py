"""Train two physically disjoint recipe galleries and require both to agree before changing single-photo estimates."""

from collections import defaultdict
from itertools import product

import numpy as np

from . import metafood3d_v2_large_recipe_volume as large
from .common import atomic_json, read_json, sha256


model = large.model
OUT = large.OUTPUT.parent / 'portionnet-disjoint-portion-advisers-v1'
RULES = ('typical', 'observed-range', 'ordered-range', 'typical-error')
STEPS = (.125, .375, .75)
DIRECTIONS = ('either', 'raise', 'lower')
CHOICES = tuple(product(RULES, STEPS, DIRECTIONS))


def panels(data, bank, fit):
    """Split each recipe evenly by independent specimen, without examining its amount."""
    rng = np.random.default_rng(20512)
    labels = bank['fit_codes'][np.searchsorted(data.train, fit)]
    destinations = [[], []]
    for code in np.unique(labels):
        order = rng.permutation(fit[labels == code])
        first = int(rng.integers(2))
        destinations[first].extend(order[::2])
        destinations[1-first].extend(order[1::2])
    a, b = (np.sort(v) for v in destinations)
    np.testing.assert_array_equal(np.union1d(a, b), fit)
    assert not np.intersect1d(a, b).size
    return a, b


def advice(data, bank, sim, x, fit, held, base):
    cols = np.searchsorted(data.train, fit)
    labels = bank['fit_codes'][cols]
    _, _, winner, confidence, rows = model.gallery.nearest(data, bank, sim, fit, held, 'none')
    truth = np.log(data.targets[fit].astype(float))
    shift = truth - np.log(bank['ref'][cols]).mean(1)
    beta = model.fit_differences(x[fit], labels, truth, False, 1.)
    qrank = x[bank['ids'][rows], bank['slots'][rows]] @ beta
    rrank = x[fit].mean(1) @ beta
    center = np.log(base)
    forecasts = {k: np.zeros_like(base) for k in RULES}
    for code in np.unique(winner):
        query = np.flatnonzero((winner == code) & (confidence >= .65))
        donors = np.flatnonzero(labels == code)
        if not len(query) or not len(donors):
            continue
        measured = truth[donors]
        forecasts['typical'][query] = np.median(measured, axis=0) - center[query]
        forecasts['typical-error'][query] = np.median(shift[donors], axis=0)
        if len(donors) < 2:
            continue
        forecasts['observed-range'][query] = center[query].clip(measured.min(0), measured.max(0)) - center[query]
        for t in (0, 1):
            difference = qrank[query, t, None] - rrank[donors, t][None, :]
            levels = measured[:, t]
            lo = np.where(difference > .15, levels, -np.inf).max(1)
            hi = np.where(difference < -.15, levels, np.inf).min(1)
            old = center[query, t]
            forecasts['ordered-range'][query, t] = np.where(lo <= hi, old.clip(lo, hi) - old, 0.)
    return winner, confidence, {k:v.clip(-.5, .5) for k,v in forecasts.items()}, rows


def proposals(data, bank, sim, x, fit, held, base):
    a, b = panels(data, bank, fit)
    aw, ac, av, rows = advice(data, bank, sim, x, a, held, base)
    bw, bc, bv, rows2 = advice(data, bank, sim, x, b, held, base)
    np.testing.assert_array_equal(rows, rows2)
    agreed = (aw == bw) & (ac >= .65) & (bc >= .65)
    both = {k: np.where(agreed[:,None] & (av[k] * bv[k] > 0),
                        np.sign(av[k]) * np.minimum(abs(av[k]), abs(bv[k])), 0.) for k in RULES}
    return both, av, rows, {'first':len(a), 'second':len(b), 'name_agreement':int(agreed.sum()),
                             'photos':len(rows)}


def adjustment(moves, spec, t):
    name, strength, direction = spec
    v = moves[name][:,t]
    if direction == 'raise':
        v = v.clip(min=0.)
    elif direction == 'lower':
        v = v.clip(max=0.)
    return strength * v


def cv(data, bank, sim, x, codes, seed):
    base = bank['ref'].reshape(-1, 2).copy()
    ids = bank['ids'][:len(base)]
    grouped, panels_used, changes = [], [], {k:np.full_like(base, np.nan) for k in RULES}
    large_mask = np.zeros_like(base, dtype=bool)
    for fit, held in data.folds(seed):
        idx = np.flatnonzero(np.isin(ids, held))
        proposals0, reference_rows = large.merge.proposals(data, bank, sim, x, codes, fit, held, base[idx])
        np.testing.assert_array_equal(idx, reference_rows)
        parent_delta = large.candidates(proposals0, base[idx], bank['ref'][np.searchsorted(data.train, fit)])
        base[idx, 0] *= np.exp(parent_delta['exact', 'either', .5])
        moves, _, rows, mix = proposals(data, bank, sim, x, fit, held, base[idx])
        np.testing.assert_array_equal(rows, idx)
        grouped.append(idx)
        panels_used.append(mix)
        large_mask[idx] = data.targets[ids[idx]] >= np.quantile(data.targets[fit], .75, axis=0)
        for name in RULES:
            changes[name][idx] = moves[name]
    assert all(np.isfinite(v).all() for v in changes.values())
    stats = {}
    for k, t in product(CHOICES, (0, 1)):
        delta = adjustment(changes, k, t)
        y = data.targets[ids, t]
        e = abs(base[:,t] * np.exp(delta) - y) - abs(base[:,t] - y)
        by_food = e.reshape(len(data.train), -1).mean(1)
        stats[k,t] = {'mean':float(e.mean()), 'large':float(e[large_mask[:,t]].mean()),
                      'drop_best_food':float(np.sort(by_food)[1:].mean()), 'wins':int(sum(e[i].mean()<0 for i in grouped)),
                      'changed_foods':int(np.unique(ids[delta != 0]).size), 'changed_photos':int((delta != 0).sum())}
    return stats, panels_used


def passes(r):
    return r['mean'] < 0 and r['large'] <= 0 and r['wins'] >= 4 and r['drop_best_food'] < 0 and r['changed_foods'] >= 5


def run():
    data = model.Development.load(model.PREPARED)
    bank = model.gallery.gallery.inputs(data)
    x, proof = model.representations(data)
    sim = model.gallery.image_scores(data, bank)['three-views']
    _, codes, _ = model.gallery.gallery.prior.prior.workbook(data, data.train)
    cfg = read_json(large.OUTPUT/'confirmation.json')['chosen_after_confirmation']
    assert cfg == ['exact', 'either', .5]
    OUT.mkdir(exist_ok=True, parents=True)
    protocol = OUT / 'protocol.json'
    atomic_json(protocol, {'source':sha256(__file__), 'seed_for_panels':20512, 'frozen_parent':sha256(large.OUTPUT/'confirmation.json'),
                           'features':proof, 'seeds_for_choice':[7,53], 'confirmation':139,
                           'rules':RULES, 'steps':STEPS, 'direction':DIRECTIONS,
                           'gate':'two different specimen galleries, each independently assigns same recipe with at least .65 votes; both request same sign',
                           'guard':'per target in each seed: lower mean, upper quartile no worse, 4/5 fold wins, lower after best specimen removed, edits reach 5 foods',
                           'no_rule':'return original; report best nonzero train-selected attempt separately'})
    trials, composition = zip(*(cv(data,bank,sim,x,codes,s) for s in (7,53)), strict=True)
    approved, best = [], []
    for t in (0, 1):
        score = lambda k: np.mean([run[k,t]['mean'] for run in trials])
        qualified = [k for k in CHOICES if all(passes(run[k,t]) for run in trials)]
        approved.append(min(qualified, key=score, default=None))
        best.append(min((k for k in CHOICES if all(run[k,t]['changed_foods'] >= 5 for run in trials)), key=score))
    lock = OUT / 'training-lock.json'
    atomic_json(lock, {'protocol':sha256(protocol), 'approved':approved, 'best_nonzero':best, 'fold_panels':composition,
                       'trials':[{'condition':k,'target':t,'runs':[r[k,t] for r in trials]} for k,t in product(CHOICES,(0,1))]})
    check, confirm_panels = cv(data,bank,sim,x,codes,139)
    kept = [k if k and passes(check[k,t]) else None for t,k in enumerate(approved)]
    confirm = OUT / 'confirmation.json'
    atomic_json(confirm, {'lock':sha256(lock), 'kept':kept, 'fold_panels':confirm_panels,
                          'audited':[{'condition':k, 'target':t, 'run':check[k,t]} for t in (0,1)
                                     for k in (approved[t],best[t]) if k]})
    ledger = large.OUTPUT / 'confirmed-predictions.csv'
    assert sha256(ledger) == read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    anchor = model.open_ledger(ledger,data)
    base = anchor.reshape(-1,2)
    moves, single, rows, mix = proposals(data, bank, sim, x, data.train, data.val, base)
    np.testing.assert_array_equal(bank['ids'][rows], np.repeat(data.val, model.VIEWS))
    y = data.targets[data.val,None,:]
    denom = data.targets[data.train].astype(float).mean(0)
    high = y[:,0] >= np.quantile(data.targets[data.train], .75, axis=0)
    stats = {}
    for name, proposals_by_name, spec in [('confirmed',moves,kept),('training-best-nonzero',moves,best),
                                          ('nonzero-volume-only',moves,[best[0],None]),
                                          ('nonzero-energy-only',moves,[None,best[1]]),
                                          ('first-panel-only',single,best)]:
        p = base.copy()
        for t,k in enumerate(spec):
            if k:
                p[:,t] *= np.exp(adjustment(proposals_by_name,k,t))
        forecast = p.reshape(anchor.shape)
        difference = abs(forecast-y) - abs(anchor-y)
        path = OUT / (name+'-predictions.csv')
        model.save_predictions(path, data, forecast, data.val)
        np.testing.assert_array_equal(forecast, model.open_ledger(path,data))
        per = (difference/denom).mean((1,2))*100
        draws = np.random.default_rng(4057).integers(len(per),size=(20000,len(per)))
        stats[name] = {'rules':spec, 'volume_ml_energy_kcal_mae':abs(forecast-y).mean((0,1)).tolist(),
                       'score_pct':float((abs(forecast-y)/denom).mean()*100), 'change_pp':float(per.mean()),
                       'change_ci95_pp':np.quantile(per[draws].mean(1),[.025,.975]).tolist(),
                       'changed_photos':(p!=base).sum(0).tolist(),
                       'changed_foods':(forecast!=anchor).any(1).sum(0).tolist(),
                       'upper_quartile_change_ml_kcal':[float(difference[high[:,t],:,t].mean()) for t in (0,1)],
                       'better_tied_worse_foods':[int((per<-1.e-8).sum()),int((abs(per)<=1.e-8).sum()),int((per>1.e-8).sum())],
                       'sha256':sha256(path)}
    atomic_json(OUT/'results.json', {'confirmation':sha256(confirm), 'parent':sha256(ledger),
                                    'development_panels':mix, 'scores':stats,'historical_test_evaluations':0})
    print(approved, best, kept, mix, {k:v['score_pct'] for k,v in stats.items()}, flush=True)


if __name__ == '__main__':
    run()
