"""Predict whether a new angle could change the answer, keeping the point forecast fixed."""

import numpy as np
from scipy.stats import spearmanr

from . import metafood3d_v2_camera_and_food_errors as camera
from . import metafood3d_v2_view_noise_donors as parent
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


def fit_predict(data, bank, sim, appearance, fit, held, target):
    neighbors, weights, _, _, rows = parent.model.gallery.nearest(data,bank,sim,fit,held,'none')
    f = np.searchsorted(data.train, fit)
    # Log scale reduces sensitivity to a single unusual training view.
    y = np.log(target + .02)
    votes = np.einsum('ij,ijt->it',weights,y[neighbors])
    obj = appearance[fit].mean(1)
    q = appearance[bank['ids'][rows],bank['slots'][rows]]
    regression = camera.regression(obj,q,y[f],'near')
    return rows, {'similar_looking_foods':votes,'one_image_regression':regression}


def run():
    model = parent.model
    data = model.Development.load(model.PREPARED)
    bank = model.gallery.gallery.inputs(data)
    sim = model.gallery.image_scores(data,bank)['three-views']
    x, proof = model.representations(data)
    n = len(data.train)
    target = np.log(bank['ref']).std(axis=1)
    train_y = np.repeat(target,3,axis=0)
    methods = ('similar_looking_foods','one_image_regression')
    seeds = (7,53,139)
    cross, stats = {}, []
    for seed in seeds:
        p = {m:np.empty_like(train_y) for m in methods}
        holds = []
        for fit,held in data.folds(seed):
            rows, predictions = fit_predict(data,bank,sim,x,fit,held,target)
            holds.append(rows)
            for m in methods:
                p[m][rows] = predictions[m]
        cross[seed] = p
        losses = {m:[] for m in methods}
        for m in methods:
            for t in (0,1):
                grouped = p[m][:,t].reshape(n,3).mean(1)
                losses[m].append({'rank':float(spearmanr(grouped,target[:,t]).statistic),
                    'fold_rank':[float(spearmanr(p[m][h,t].reshape(-1,3).mean(1),train_y[h,t][::3]).statistic) for h in holds]})
        stats.append(losses)
    chosen = [max(methods, key=lambda m:np.mean([s[m][t]['rank'] for s in stats[:2]])) for t in (0,1)]
    threshold = [float(np.quantile(np.concatenate([cross[s][chosen[t]][:,t] for s in seeds[:2]]), .75)) for t in (0,1)]
    lock = parent.OUTPUT/'warning-lock.json'
    atomic_json(lock,{'source':sha256(__file__), 'features':proof,'training_rows':n,'target':'log(three-view log-SD + .02)',
        'selection_seeds':seeds[:2], 'check':seeds[2], 'stats':stats,'models':chosen,'threshold_at_training_q75':threshold,
        'calibration_uses_measured_quantities':False,'historical_test_evaluations':0})
    rows, preds = fit_predict(data,bank,sim,x,data.train,data.val,target)
    paths = parent.large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(paths) == read_json(parent.OUTPUT/'results.json')['parent_sha256']
    ref = model.open_ledger(paths,data)
    y = data.targets[data.val,None]
    scores = np.column_stack([preds[m][:,t] for t,m in enumerate(chosen)]).reshape(ref.shape)
    flags = scores >= threshold
    # For every held image measure variation on the other 19 directions only.
    obs = np.log(ref)
    nview = ref.shape[1] - 1
    held_mean = (obs.sum(1,keepdims=True) - obs) / nview
    held_var = ((obs ** 2).sum(1,keepdims=True) - obs ** 2) / nview - held_mean ** 2
    swing = np.sqrt(held_var.clip(0))
    pairwise = np.abs(ref[:,:,None,:] - ref[:,None,:,:])
    total = pairwise.sum((1,2))[:,None,:] / 2
    remaining_diff = (total - pairwise.sum(2)) / (nview*(nview-1)/2)
    relative_swing = 100 * remaining_diff / ((ref.sum(1,keepdims=True)-ref)/nview)
    ledger = parent.OUTPUT/'one-image-warning.csv'
    save_csv(ledger,[{'object':data.objects[k]['object_id'],'slot':int(slot),'ml':ref[i,slot,0],'kcal':ref[i,slot,1],
        'volume_flag':int(flags[i,slot,0]),'energy_flag':int(flags[i,slot,1]),'volume_score':scores[i,slot,0],'energy_score':scores[i,slot,1],
        'other_volume_log_sd':swing[i,slot,0],'other_energy_log_sd':swing[i,slot,1],
        'other_pair_volume_change_pct':relative_swing[i,slot,0],'other_pair_energy_change_pct':relative_swing[i,slot,1]}
        for i,k in enumerate(data.val) for slot in range(ref.shape[1])])
    error = abs(ref - y)
    results = []
    draws = np.random.default_rng(612).integers(len(ref),size=(10000,len(ref)))
    for t in (0,1):
        f = flags[:,:,t]
        # Cluster bootstrap revisits entire food specimens, preserving all view dependence.
        counts = np.stack([f.sum(1),(~f).sum(1)],axis=1)
        value = swing[:,:,t]
        sums = np.stack([(value*f).sum(1),(value*~f).sum(1)],axis=1)
        totals = counts[draws].sum(1)
        good = (totals>0).all(1)
        d = (sums[draws].sum(1)[good] / totals[good])
        # Compare flagged and quiet views in predicted portion bands fixed by training images.
        bins = np.quantile(bank['ref'][:,:,t],[.25,.5,.75])
        band = np.digitize(ref[:,:,t],bins)
        within = []
        for i in range(4):
            take = band == i
            yes,no = take & f,take & ~f
            within.append({'flagged':int(yes.sum()),'quiet':int(no.sum()),'difference_pp':
                float(relative_swing[:,:,t][yes].mean()-relative_swing[:,:,t][no].mean()) if yes.any() and no.any() else None})
        results.append({'flagged_images':int(f.sum()),'flagged_objects':int(f.any(1).sum()),
            'log_sd_on_other_views_flagged_unflagged':[float(value[f].mean()),float(value[~f].mean())],
            'log_sd_difference_ci95':np.quantile(d[:,0]-d[:,1],[.025,.975]).tolist(),
            'point_mae_flagged_unflagged':[float(error[:,:,t][f].mean()),float(error[:,:,t][~f].mean())],
            'pair_relative_change_percent_flagged_unflagged':[float(relative_swing[:,:,t][f].mean()),float(relative_swing[:,:,t][~f].mean())],
            'within_training_size_quartiles':within,
            'rank_object_mean':float(spearmanr(scores[:,:,t].mean(1),value.mean(1)).statistic)})
    atomic_json(parent.OUTPUT/'warning-results.json',{'lock':sha256(lock),'ledger':sha256(ledger),'endpoints':results,
        'objects':len(ref),'image_count':len(rows),'point_prediction_source':sha256(paths),'unchanged_point_score':model.metrics(data,ref,data.val)})
    print('Warning',chosen,results,flush=True)


if __name__ == '__main__':
    run()
