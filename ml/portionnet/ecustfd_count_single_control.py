"""Test the locked variable-count pipeline on single objects and blinded mixed-size scenes."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import ecustfd_mixed_inputs as data
from . import ecustfd_two_food_sum as parent
from . import ecustfd_whole_object_masks as intact
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUTPUT = Path('research/portionnet/ecustfd-single-count-control-v1')
METHODS = ('patch', 'intact', 'known-count', 'known-names')


def folds_by_specimen(rows):
    # Group identical measurement signatures as an additional guard for any duplicate single-object ID.
    signatures = defaultdict(set)
    for row in rows:
        signatures[(row['label'], row['volume_ml'], row['mass_g'])].add(row['id'])
    by_class = defaultdict(list)
    for signature, group in sorted(signatures.items()):
        by_class[signature[0]].append(group)
    rng = np.random.default_rng(14061)
    folds = [set() for _ in range(5)]
    for groups in sorted(by_class.values(), key=len, reverse=True):
        start = np.argmin([len(f) for f in folds])
        for slot, j in enumerate(rng.permutation(len(groups))):
            folds[(start + slot) % len(folds)].update(groups[j])
    return folds


def amounts(labels, typical, fallback):
    return np.stack([typical.get(label, fallback) for label in labels]).sum(0)


def predict(x, masks, model, patch_rule, mask_rule):
    score = parent.score_map(x, model)
    patch_labels = [a[1] for a in parent.regions(score, model[0], patch_rule)]
    found = intact.choose(intact.candidates(masks, score, model[0]), mask_rule)
    labels = [v[0] for v in found] if found else patch_labels[:1]
    return patch_labels, labels, len(found)


def evaluate(name, train, held, x, masks, stats, folds, mixed, globally_excluded):
    rng = np.random.default_rng(121)
    scene_folds = np.array_split(rng.permutation(sorted({r['id'] for r in held})), 5)
    records, assignments = [], []
    for i, val_ids in enumerate(folds):
        fit = [j for j,r in enumerate(train) if r['id'] not in val_ids and
               (not mixed or r['id'] not in globally_excluded)]
        with_amounts = {train[j]['id']:train[j] for j in fit}
        fallback = np.median([[r['volume_ml'],r['mass_g']] for r in with_amounts.values()],axis=0)
        if mixed:
            assert not any(parent.conflicts(r,it) for r in with_amounts.values() for h in held for it in h['items'])
        f_id = set(with_amounts)
        assert f_id.isdisjoint(val_ids)
        patch_rule, patch_loss = parent.select_rule(x,stats,train,fit)
        mask_rule, mask_loss = intact.train_rule(train,fit,x,stats,masks)
        model = parent.fit_detector(stats,train,fit)
        val = [(j, r) for j,r in enumerate(train) if r['id'] in val_ids]
        if mixed:
            val += [(len(train)+j,r) for j,r in enumerate(held) if r['id'] in scene_folds[i]]
        assignments.append({'fold':i, 'train':sorted(f_id), 'val':sorted({r['id'] for _,r in val}),
               'patch_rule':patch_rule, 'patch_loss':patch_loss, 'mask_rule':mask_rule, 'mask_loss':mask_loss})
        for j,r in val:
            patch, blind, raw_count = predict(x[j],masks[j],model,patch_rule,mask_rule)
            items = r['items'] if 'items' in r else [r]
            truth = np.array([[it['volume_ml'],it['mass_g']] for it in items]).sum(0)
            names = [it['label'] for it in items]
            # Count-only diagnostic may truncate or, for missed items, repeat the least-ranked surviving estimate.
            counted = (blind+[blind[-1]]*len(items))[:len(items)]
            result = {'id':r['id'], 'path':r['path'], 'fold':i, 'angle':r['angle'], 'names':'|'.join(names),
               'count':len(names), 'raw_mask_count':raw_count, 'known':all(c in model[-1] for c in names),
               'volume_ml':truth[0], 'mass_g':truth[1]}
            for arm, guesses in zip(METHODS, (patch,blind,counted,names)):
                q = amounts(guesses,model[-1],fallback)
                result.update({arm+'_guess':'|'.join(guesses),arm+'_ml':q[0],arm+'_g':q[1]})
            records.append(result)
    assert len(records)==len({r['path'] for r in records})==len(train)+(len(held) if mixed else 0)
    dest=OUTPUT/(name+'-predictions.csv')
    save_csv(dest,records)
    subsets = {'one':[r for r in records if r['count']==1]}
    if mixed:
        subsets['two']=[r for r in records if r['count']==2]
    return {'folds':assignments,'sha256':sha256(dest),'groups':{s:summarize(v) for s,v in subsets.items()}}


def summarize(rows):
    ids = np.array([r['id'] for r in rows])
    unique = sorted(set(ids))
    actual = np.array([[r['volume_ml'],r['mass_g']] for r in rows])
    y_count = np.array([r['count'] for r in rows])
    labels = [Counter(r['names'].split('|')) for r in rows]
    res = {}
    base_errors = 100*abs(np.array([r['patch_ml'] for r in rows])-actual[:,0])/actual[:,0]
    draws = np.random.default_rng(571).integers(len(unique), size=(12000,len(unique)))
    for method in METHODS:
        p = np.array([[r[method+'_ml'],r[method+'_g']] for r in rows])
        guesses = [Counter(r[method+'_guess'].split('|')) for r in rows]
        counts = np.array([g.total() for g in guesses])
        e = abs(p-actual)
        per = 100*e/actual
        object_level = np.stack([per[ids==k].mean(0) for k in unique])
        delta = np.array([(per[:,0]-base_errors)[ids==k].mean() for k in unique])
        by_class = defaultdict(list)
        for j,r in enumerate(rows):
            by_class[r['names']].append(j)
        res[method]={'count_exact':int((counts==y_count).sum()),'overcount':int((counts>y_count).sum()),
             'undercount':int((counts<y_count).sum()),'list_exact':sum(a==b for a,b in zip(guesses,labels)),
             'any_named':sum(bool(a & b) for a,b in zip(guesses,labels)),
             'mae_ml_g':e.mean(0).tolist(),'mape':per.mean(0).tolist(),
             'wape':(100*e.sum(0)/actual.sum(0)).tolist(),'within20':(per<=20).sum(0).tolist(),
             'equal_specimen_mape':object_level.mean(0).tolist(),
             'equal_specimen_mape_95':np.quantile(object_level[draws].mean(1),[.025,.975],axis=0).T.tolist(),
             'paired_equal_specimen_volume_mape_change_vs_patch_95':np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
             'by_class':{k:{'photos':len(v),'named':sum(guesses[j]==labels[j] for j in v),
                    'volume_mape':float(per[v,0].mean())} for k,v in by_class.items()}}
    return {'photos':len(rows),'specimens':len(unique),'classes':len(set(k for c in labels for k in c)),
            'no_mask_fallback':sum(r['raw_mask_count']==0 for r in rows),'all_categories_known':sum(r['known'] for r in rows),
            'models':res}


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    train,held,pixels,info=data.load(fold_pool=True)
    feat=parent.OUTPUT/'features'
    path=intact.OUTPUT/'rgb-proposals.json'
    assert sha256(path)==read_json(intact.OUTPUT/'results.json')['mask_cache']
    masks=intact.bank(train+held,pixels)
    assert sha256(feat/'patches.npz')==read_json(feat/'features.json')['sha256']
    with np.load(feat/'patches.npz') as cache:
        np.testing.assert_array_equal(cache['paths'],[r['path'] for r in train+held])
        x=parent.unit(cache['patches'].astype('f4'))
        stats=parent.training_stats(x[:len(train)],cache['boxes'][:len(train)])
    folds=folds_by_specimen(train)
    result={'code':sha256(__file__),'mask_file':sha256(path),'feature_file':sha256(feat/'patches.npz'),
          'input_commit':info['commit'],'outer_seed':14061,'mixed_assignment_seed':121,'setups':{}}
    for name,mixed in [('single-held-out',False),('blinded-counts',True)]:
        result['setups'][name]=evaluate(name,train,held,x,masks,stats,folds,mixed,set(info['excluded_singletons_global']))
        atomic_json(OUTPUT/'results.json',result)
        for group, metrics in result['setups'][name]['groups'].items():
            print(name,group,{k:[m['count_exact'],m['list_exact'],m['mape'][0]] for k,m in metrics['models'].items()},flush=True)


if __name__=='__main__':
    run()
