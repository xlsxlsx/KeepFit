"""Try a surface-grain ruler only against visually similar labeled training foods."""

import numpy as np

from . import metafood3d_v2_texture_wavelength as texture
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = texture.OUTPUT/'neighbor-ruler'
MODES = ('relative', 'material', 'fixed-cubic', 'wrong-training-texture')
WAVELENGTH = np.sqrt(np.array([24.,15.,10.,7.,4.8,3.25])*np.array([15.,10.,7.,4.8,3.25,2.1]))


def retrieve(food, visual, fit, query):
    gallery = np.unique(food[fit])
    subjects = food[fit].reshape(len(gallery),3)
    np.testing.assert_array_equal(subjects, np.repeat(gallery[:,None],3,axis=1))
    images = visual[fit].reshape(len(gallery),3,-1)
    center = images.mean((0,1))
    unit = texture.prior.visible.visual.unit
    similarity = unit(visual[query]-center) @ unit(images.mean(1)-center).T
    similarity[food[query,None]==gallery[None,:]] = -np.inf
    rank = np.argsort(-similarity,axis=1)[:,:5]
    matched = images[rank]-center
    sim_view = np.einsum('ij,ikvj->ikv',unit(visual[query]-center),unit(matched))
    donor_rows = fit.reshape(len(gallery),3)[rank,sim_view.argmax(-1)]
    similarity = np.take_along_axis(similarity,rank,axis=1)
    weights = np.exp(14.*(similarity-similarity.max(1,keepdims=True)))
    return donor_rows, weights/weights.sum(1,keepdims=True)


def weighted_slope(x, y, weights, penalty, maximum, signed=True):
    bottom = np.sum(weights*x*x)+penalty
    return float(np.clip(np.sum(weights*x*y)/bottom, -maximum if signed else 0., maximum))


def forecast(data, food, features, fit_ids, held_ids):
    if np.intersect1d(fit_ids,held_ids).size or not np.isin(fit_ids,data.train).all():
        raise ValueError('Training and held subjects overlap.')
    fit,held = (np.flatnonzero(np.isin(food,rows)) for rows in (fit_ids,held_ids))
    # High frequency means smaller features in the width-normalized object.
    shares = np.exp(features[-1][:,:6])
    grain = -(shares @ np.log(WAVELENGTH))/shares.sum(1)
    grouped_shuffle = texture.prior.visible.shuffled_group_rows(data,food[fit])
    wrong = grain.copy()
    wrong[fit] = grain[fit][grouped_shuffle]
    area = features[1][:,0]
    visual = features[0]
    y = np.full(len(data.objects),np.nan)
    y[fit_ids] = np.log(data.targets[fit_ids,0].astype(np.float64))
    donors,weight = retrieve(food,visual,fit,fit)
    def delta(x,rows,refs):
        return x[rows,None]-x[refs]
    d_area = delta(area,fit,donors)
    reply = y[food[fit],None]-y[food[donors]]
    beta = weighted_slope(d_area,reply,weight,20.,2.,signed=False)
    leftover = reply-beta*d_area
    same = data.classes[food[fit],None]==data.classes[food[donors]]
    reference, importance = retrieve(food,visual,fit,held)
    base = y[food[reference]]+beta*delta(area,held,reference)
    written = {'ordinary': np.exp((base*importance).sum(1))}
    global_slopes = {}
    for name in MODES:
        noisy = name=='wrong-training-texture'
        measurement = wrong if noisy else grain
        dx = delta(measurement,fit,donors)
        without_prior = weighted_slope(dx,leftover,weight*same,0.01,6.)
        global_slopes[name] = without_prior
        coefficient = weighted_slope(dx,leftover,weight*same,9.,4.,signed=False)
        test_diff = delta(measurement,held,reference)
        if name=='material':
            beta_by_class = np.full(len(data.labels),coefficient)
            for cls in np.unique(data.classes[fit_ids]):
                rows = data.classes[food[fit]]==cls
                w = weight[rows]*same[rows]
                a,b = dx[rows],leftover[rows]
                beta_by_class[cls] = np.clip((np.sum(w*a*b)+4*coefficient)/(np.sum(w*a*a)+4),0.,4.)
            coefficients = beta_by_class[data.classes[food[reference]]]
        elif name=='fixed-cubic':
            coefficients = 3.
        else:
            coefficients = coefficient
        pred = base+(coefficients*test_diff).clip(-.55,.55)
        written[name] = np.exp((pred*importance).sum(1))
    return held,written,global_slopes


def run(stage):
    data = Development.load(PREPARED)
    food,bank,source = texture.inputs(data)
    parent,provenance = texture.prior.training_base(data)
    contract = {'dataset':data.fingerprint,'inputs':source,'parent':provenance,'source_sha256':sha256(__file__)}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock = OUTPUT/'training-lock.json'
    if stage=='train':
        y = data.targets[food[:len(parent)],0]
        trials = {(m,w):[] for m in MODES[:-1] for w in (.125,.375,.75,1.)}
        diagnostics = []
        for seed in texture.prior.SEEDS:
            folds = []
            slopes = []
            oof = {k:np.full(len(parent),np.nan) for k in ('ordinary',*MODES)}
            for a,b in data.folds(seed):
                h,raw,coefs = forecast(data,food,bank,a,b)
                folds.append(h)
                slopes.append(coefs['relative'])
                for k,v in raw.items():
                    oof[k][h] = v
            if not all(np.isfinite(v).all() for v in oof.values()):
                raise ValueError('A held training food is missing.')
            diagnostics.append({'seed':seed,'raw_ml':{k:float(abs(v-y).mean()) for k,v in oof.items()},'slopes':slopes})
            for (name,w), table in trials.items():
                pred = texture.prior.visible.visual.transfer(parent,oof['ordinary'],oof[name],w)
                d = abs(pred-y)-abs(parent-y)
                table.append({'folds':[float(d[h].mean()) for h in folds], 'mean':float(d.mean()),
                              'large':float(d[y>=np.quantile(y,.75)].mean())})
        tested = []
        for (name,w), table in trials.items():
            valid = all(t['mean']<0 and t['large']<=0 and sum(v<0 for v in t['folds'])>=4 for t in table)
            tested.append({'mode':name,'weight':w,'eligible':valid,'mean':float(np.mean([t['mean'] for t in table])), 'folds':table})
        tested.sort(key=lambda x:x['mean'])
        choices = {'locked':next((t for t in tested if t['eligible']),None),'training-best':tested[0]}
        atomic_json(lock,{**contract,'training':diagnostics,'trials':tested,'choices':choices,'development_evaluations':0})
        print('Neighbor decision',choices,flush=True)
        return
    decided = read_json(lock)
    if any(decided[k]!=v for k,v in contract.items()):
        raise ValueError('Training and evaluation source differ.')
    h,raw,slopes = forecast(data,food,bank,data.train,data.val)
    y = data.targets[food[h],0]
    path = texture.prior.latest.OUTPUT/'locked-predictions.csv'
    if sha256(path)!=read_json(texture.prior.latest.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Signed parent mismatch.')
    parent = open_ledger(path,data)
    results = {}
    for role,r in decided['choices'].items():
        pred = parent.copy()
        if r:
            shape = pred.shape[:2]
            pred[...,0] = texture.prior.visible.visual.transfer(parent[...,0],raw['ordinary'].reshape(shape),
                                                                raw[r['mode']].reshape(shape),r['weight'])
        out = OUTPUT/(role+'-predictions.csv')
        save_predictions(out,data,pred,data.val)
        np.testing.assert_array_equal(pred,open_ledger(out,data))
        results[role] = {'metrics':metrics(data,pred,data.val),'paired':paired(data,parent,pred),'sha256':sha256(out)}
    matched = {k:float(abs(v-y).mean()) for k,v in raw.items()}
    atomic_json(OUTPUT/'results.json',{'lock_sha256':sha256(lock),'matched':matched,'fit_slopes':slopes,'results':results,
                                       'historical_test_evaluations':0})
    print('Matched',matched,'transfer',{k:v['metrics']['selection_score'] for k,v in results.items()},flush=True)


if __name__=='__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('train','evaluate'))
    run(cli.parse_args().stage)
