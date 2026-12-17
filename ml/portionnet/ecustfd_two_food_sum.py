"""Compare whole-photo regression and item-wise sums on independently measured two-food scenes."""

from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from scipy.linalg import solve

from . import ecustfd_semantic_ruler as vision
from .common import atomic_json, sha256
from .compare_subset import save_csv


OUTPUT = Path('research/portionnet/ecustfd-two-food-sum-v1')
GRID = vision.GRID
YY, XX = np.mgrid[:GRID, :GRID]
LOCATION = (np.column_stack((XX.ravel(), YY.ravel())) + .5) / GRID
OPTIONS = ((4, .045), (7, .08), (10, .12), (14, .18))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-6)


def radii(box):
    box = np.asarray(box)
    return (LOCATION - (box[:2] + box[2:]) / 2) / np.maximum((box[2:] - box[:2]) / 2, .5/GRID)


def core(box):
    r2 = (radii(box)**2).sum(1)
    mask = r2 < .64
    mask[r2.argmin()] = True
    return mask


def training_stats(x, boxes):
    parts = []
    for tokens, (food, coin) in zip(x, boxes):
        outside = (abs(radii(food)).max(1) > 1.12) & (abs(radii(coin)).max(1) > 1.12)
        if not outside.any():
            outside = abs(radii(food)).max(1) > np.quantile(abs(radii(food)).max(1), .75)
        sets = [tokens[mask] for mask in (outside, core(coin), core(food))]
        parts.append([(s.mean(0), s.T @ s / len(s)) for s in sets])
    return parts


def fit_detector(stats, rows, fit):
    cats = sorted({rows[i]['label'] for i in fit})
    states = defaultdict(list)
    id_groups = Counter(rows[i]['id'] for i in fit)
    amounts = {}
    for i in fit:
        row = rows[i]
        amounts[row['id']] = row
        for name, (mean, second) in zip(('_bg', '_coin', row['label']), stats[i]):
            states[name].append((1/id_groups[row['id']], mean, second))
    names = ['_bg', '_coin', *cats]
    means, moments = [], []
    for c in names:
        weights, first, second = zip(*states[c])
        means.append(np.average(first, weights=weights, axis=0))
        moments.append(np.average(second, weights=weights, axis=0))
    means = np.stack(means)
    cov = (moments - means[:, :, None] * means[:, None, :]).mean(0)
    shrink = max(1.e-6, np.trace(cov) / len(cov) * .65)
    coef = solve(cov + shrink*np.eye(len(cov)), means.T, assume_a='pos')
    offset = -.5 * (means * coef.T).sum(1)
    typical = {c: np.median([[r['volume_ml'], r['mass_g']] for r in amounts.values() if r['label']==c], axis=0)
               for c in cats}
    return names, coef.astype('f4'), offset.astype('f4'), typical


def regions(score, names, rule):
    area_min, relative = rule
    winner = score.argmax(1)
    margin = score - np.maximum(score[:, :1], score[:, 1:2])
    proposals = []
    for index in np.unique(winner[winner >= 2]):
        mask = (winner.reshape(GRID, GRID) == index).astype('u1')
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for j in range(1, n):
            left, top, width, height, count = stats[j]
            if count < area_min:
                continue
            strength = float(margin[labels.ravel()==j, index].clip(0).sum())
            proposals.append((strength, names[index], (np.array([left, top, left+width, top+height])/GRID).tolist()))
    proposals.sort(key=lambda x: -x[0])
    if proposals:
        return [p for p in proposals[:6] if p[0] >= relative*proposals[0][0]]
    # Guarantee a usable whole-photo estimate even for very small responses.
    best = margin[:, 2:].clip(0).sum(0).argmax()
    return [(0., names[2+best], [0., 0., 1., 1.])]


def score_map(tokens, model):
    return tokens @ model[1] + model[2]


def select_rule(x, stats, rows, fit):
    # Use object-disjoint single photos plus artificial two-object layouts from the same held training objects.
    ids = sorted({rows[i]['id'] for i in fit})
    folds = np.array_split(np.random.default_rng(1775).permutation(ids), 3)
    losses = [[] for _ in OPTIONS]
    for fold, held_ids in enumerate(folds):
        held_set = set(held_ids)
        f = [i for i in fit if rows[i]['id'] not in held_set]
        model = fit_detector(stats, rows, f)
        unique = {}
        for i in fit:
            if rows[i]['id'] in held_set and rows[i]['label'] in model[0]:
                unique.setdefault(rows[i]['id'], i)
        indices = list(unique.values())
        if len({rows[i]['label'] for i in indices}) < 2:
            continue
        maps = {i: score_map(x[i], model).reshape(GRID, GRID, -1) for i in indices}
        rng = np.random.default_rng(23+fold)
        for k,i in enumerate(indices):
            j = int(rng.choice([z for z in indices if rows[z]['label'] != rows[i]['label']]))
            axis = k % 2
            a, b = (np.take(maps[z], np.arange(0, GRID, 2), axis=axis) for z in (i, j))
            fake_pair = np.concatenate([a, b], axis=axis)
            for score, truth in ((maps[i], [rows[i]['label']]), (fake_pair, [rows[i]['label'],rows[j]['label']])):
                for o, rule in enumerate(OPTIONS):
                    pred = [p[1] for p in regions(score.reshape(GRID*GRID, -1), model[0], rule)]
                    hits = sum((Counter(pred) & Counter(truth)).values())
                    losses[o].append(1-2*hits/(len(pred)+len(truth)))
    average = [float(np.mean(v)) for v in losses]
    return OPTIONS[int(np.argmin(average))], average


def familiar(rows, fit, item):
    return any(rows[i]['label']==item['label'] for i in fit)


def conflicts(row, item):
    return row['label']==item['label'] and (row['volume_ml']==item['volume_ml'] or row['mass_g']==item['mass_g'])


def item_predictions(x, stats, train, fit, held, offset, widths, rule):
    model = fit_detector(stats, train, fit)
    names, _, _, medians = model
    by_id = {train[i]['id']:train[i] for i in fit}
    fallback = np.median([[r['volume_ml'], r['mass_g']] for r in by_id.values()],axis=0)
    out = []
    for j, row in held:
        score = score_map(x[offset+j], model)
        auto = regions(score, names, rule)
        pred_labels = [entry[1] for entry in auto]
        oracle_loc = []
        for item in row['items']:
            box = np.array(item['food']) / np.tile(widths[offset+j], 2)
            oracle_loc.append(names[2 + score[core(box), 2:].mean(0).argmax()])
        labels = [p['label'] for p in row['items']]
        estimates = {'automatic-sum':np.sum([medians[c] for c in pred_labels],axis=0),
                     'given-boxes':np.sum([medians[c] for c in oracle_loc],axis=0),
                     'given-names':np.sum([medians.get(c,fallback) for c in labels],axis=0)}
        # Absolute errors on individual items reveal cancellation when estimating a dish total.
        item_error = [abs(medians[p]-[v['volume_ml'],v['mass_g']]).tolist() for p,v in zip(oracle_loc,row['items'])]
        out.append((estimates, {'detected':'|'.join(pred_labels),'boxed_names':'|'.join(oracle_loc),
               'expected':'|'.join(labels),'both_known':all(c in medians for c in labels),
               'correct_list':Counter(pred_labels)==Counter(labels),'boxed_item_absolute_errors':item_error,
               'boxes':auto}))
    return out


def summarize(ledger, arms):
    truth = np.array([[r['actual_ml'],r['actual_g']] for r in ledger])
    ids = np.array([r['id'] for r in ledger])
    dishes = sorted(set(ids))
    known = np.array([r['both_known'] for r in ledger])
    results = {}
    for arm in arms:
        pred = np.array([[r[arm+'_ml'],r[arm+'_g']] for r in ledger])
        error = abs(pred-truth)
        result = {}
        for subset, mask in [('all',np.ones(len(ledger),bool)),('both_known',known),('any_unseen',~known)]:
            if mask.any():
                e,y = error[mask],truth[mask]
                result[subset]={'pictures':int(mask.sum()),'mae_ml_g':e.mean(0).tolist(),
                     'mape_pct':(100*e/y).mean(0).tolist(),'wape_pct':(100*e.sum(0)/y.sum(0)).tolist(),
                     'within_20':(e<=.2*y).sum(0).tolist()}
        per_dish = np.array([(error[ids==d]/truth[ids==d]).mean(0)*100 for d in dishes])
        result['per_dish_mape_range_pct']=[per_dish.min(0).tolist(),per_dish.max(0).tolist()]
        results[arm]=result
    return results


def run():
    from . import ecustfd_mixed_inputs as data
    from . import ecustfd_mix_composition as whole
    OUTPUT.mkdir(parents=True,exist_ok=True)
    train, held, pixels, protocol = data.load(fold_pool=True)
    n = len(train)
    assert len(held)==28 and len({r['id'] for r in held})==14
    features = OUTPUT/'features'
    features.mkdir(exist_ok=True)
    with patch.object(vision,'OUTPUT',features):
        raw, boxes, sizes = vision.encode(train+held,pixels)
    x = unit(raw)
    moments = training_stats(x[:n],boxes[:n])
    all_items = [it for r in held for it in r['items']]
    scenes = sorted({r['id'] for r in held})
    metadata = {}
    for setup,groups in [('global-exclusion',[scenes]),('per-dish-exclusion',[[name] for name in scenes])]:
        records, fitted, proposals = [],[],[]
        for group in groups:
            h = [(j,r) for j,r in enumerate(held) if r['id'] in group]
            excluded = all_items if len(group)>1 else h[0][1]['items']
            fit = np.array([i for i, row in enumerate(train) if not any(conflicts(row,v) for v in excluded)])
            assert not any(conflicts(train[i],item) for i in fit for _,row in h for item in row['items'])
            rule, cv_loss = select_rule(x,moments,train,fit)
            compact = np.r_[fit,[n+j for j,_ in h]]
            # Pass no held metadata or target information to the whole-photo controls.
            controls = whole.predict(raw[compact],len(fit),[train[i] for i in fit],[{} for _ in h])
            estim = item_predictions(x,moments,train,fit,h,n,sizes,rule)
            fitted.append({'scenes':group,'train_specimens':len({train[i]['id'] for i in fit}),
                'fit_ids':sorted({train[i]['id'] for i in fit}),'rule':rule,'training_object_cv_one_minus_F1':cv_loss})
            for k,((j,row),(arms,extra)) in enumerate(zip(h,estim)):
                proposals.append({'path':row['path'],'detections':extra.pop('boxes'),
                        'boxed_item_absolute_errors':extra.pop('boxed_item_absolute_errors')})
                arms.update({a:values[k] for a,values in controls.items()})
                truth = np.array([[a['volume_ml'],a['mass_g']] for a in row['items']]).sum(0)
                record = {'id':row['id'],'photo':row['path'],'view':row['angle'],'actual_ml':truth[0],'actual_g':truth[1],**extra}
                record.update({a+'_'+u:float(v[t]) for a,v in arms.items() for t,u in enumerate(('ml','g'))})
                records.append(record)
            print(setup,group,len(fit),'rule',rule,flush=True)
        ledger=OUTPUT/(setup+'-predictions.csv')
        save_csv(ledger,records)
        atomic_json(OUTPUT/(setup+'-regions.json'),proposals)
        metadata[setup]={'protocols':fitted,'ledger':sha256(ledger),'results':summarize(records,arms),
             'count_correct':sum(len(r['detected'].split('|'))==2 for r in records),
             'both_named':sum(r['correct_list'] for r in records),
             'correct_boxed_names':sum(a==b for r in records for a,b in zip(r['boxed_names'].split('|'),r['expected'].split('|'))),
             'photos':len(records),'scenes':len(scenes)}
        atomic_json(OUTPUT/'results.json',{'source':sha256(__file__),'whole_model':sha256(whole.__file__),
            'input_source':sha256(data.__file__),'features':sha256(features/'features.json'),'setups':metadata})
        print({a:r['all']['mape_pct'] for a,r in metadata[setup]['results'].items()},flush=True)


if __name__=='__main__':
    run()
