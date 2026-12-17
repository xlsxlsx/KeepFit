"""Transfer nutrients per gram between matched foods without transferring their portion sizes."""

from itertools import product

import numpy as np

from . import metafood3d_v2_recipe_family_search as family
from . import metafood3d_v2_reciprocal_gallery as image_bank
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = image_bank.OUTPUT.parent / 'portionnet-reciprocal-nutrients-v1'
MATCHES = {'old': ('centroid','none'), 'aligned': ('three-views','none'),
           'specific': ('three-views','common')}
ESTIMATORS = ('log-mean','arithmetic','median','range')
DIRECTIONS = ('both','only-up','only-down')
GATES = ('all','winner-confident')


def vote(data, bank, matrices, fit, held, amount, grams):
    density = bank['table'][:,2] / bank['table'][:,0]
    positions = bank['fit_codes']
    has_code = positions >= 0
    density[has_code] = bank['pergram'][positions[has_code]]
    sources, diagnoses = {}, {}
    for name,(mode,penalty) in MATCHES.items():
        near, weight, winner, confidence, rows = image_bank.nearest(data,bank,matrices[mode],fit,held,penalty)
        values = density[near]
        order = np.argsort(values,axis=1)
        sorted_value = np.take_along_axis(values,order,axis=1)
        cumulative = np.take_along_axis(weight,order,axis=1).cumsum(1)
        def quantile(q):
            return sorted_value[np.arange(len(rows)), (cumulative<q).sum(1).clip(max=values.shape[1]-1)]
        implied = amount/grams
        densities = {'log-mean':np.exp((weight*np.log(values)).sum(1)), 'arithmetic':(weight*values).sum(1),
                     'median':quantile(.5), 'range':np.clip(implied,quantile(.25),quantile(.75))}
        for method,value in densities.items():
            delta = np.log(value/implied).clip(-.55,.55)
            for direction in DIRECTIONS:
                edit = {'both':delta,'only-up':delta.clip(min=0),'only-down':delta.clip(max=0)}[direction]
                for gate in GATES:
                    sources[name,method,direction,gate] = edit if gate=='all' else np.where(confidence>=.65,edit,0.)
        diagnoses[name] = (densities, winner, rows)
    return sources, diagnoses


def run():
    data = Development.load(PREPARED)
    bank = family.openfood.inputs(data)
    matrices = image_bank.image_scores(data,bank)
    mass_assets = family.mass_model.prepare(data)
    mass_lock = family.mass_model.OUTPUT/'training-lock.json'
    mass_rule = read_json(mass_lock)['choices']['locked']
    reference = bank['ref'].reshape(-1,2)
    ids = bank['ids'][:len(reference)]
    y = data.targets[ids,1]
    true_density = np.repeat(bank['table'][:,2]/bank['table'][:,0],3)
    records, densities = {}, {}
    for seed in (7,53):
        folds, all_delta, density_errors = [],{},{}
        for fit,held in data.folds(seed):
            rows = np.flatnonzero(np.isin(ids, held))
            indexes,grams = family.mass_forecast(data,mass_assets,fit,held,bank['ref'],reference[rows],mass_rule,seed)
            np.testing.assert_array_equal(rows,indexes)
            deltas, info = vote(data,bank,matrices,fit,held,reference[rows,1],grams)
            for key,d in deltas.items():
                all_delta.setdefault(key,np.full(len(reference),np.nan))[rows] = d
            for match,(est,_,index) in info.items():
                np.testing.assert_array_equal(index,rows)
                for method,values in est.items():
                    if method!='range':
                        density_errors.setdefault((match,method),np.zeros(len(reference)))[rows] = abs(values-true_density[rows])
            folds.append(rows)
        for key,loss in density_errors.items():
            densities.setdefault(key,[]).append(float(loss.mean()))
        for key,delta in all_delta.items():
            for step in (.125,.375,.75):
                error = abs(reference[:,1]*np.exp(step*delta)-y)-abs(reference[:,1]-y)
                records.setdefault((*key,step),[]).append({'mean':float(error.mean()),
                    'high':float(error[y>=np.quantile(y,.75)].mean()),'folds':[float(error[ix].mean()) for ix in folds],
                    'drop_best':float(np.sort(error.reshape(-1,3).mean(1))[1:].mean())})
    trials = []
    for key,runs in records.items():
        ok = all(r['mean']<0 and r['high']<=0 and r['drop_best']<0 and sum(v<0 for v in r['folds'])>=4 for r in runs)
        trials.append({'rule':list(key),'eligible':ok,'runs':runs,'mean':float(np.mean([r['mean'] for r in runs]))})
    choices = {key:min((r for r in trials if (r['eligible'] or key=='nonzero') and
                  (key!='plain-locked' or r['rule'][0]=='old')), key=lambda r:r['mean'],default=None)
               for key in ('locked','nonzero','plain-locked')}
    choice = min(densities,key=lambda k:np.mean(densities[k]))
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source':sha256(__file__),'inputs':bank['proof'],
                      'match_code':sha256(image_bank.__file__),'gram_rule':sha256(mass_lock),'choices':choices,'trials':trials,
                      'density_choice':list(choice),'density_scores':{'/'.join(k):v for k,v in densities.items()},
                      'development_labels_used_in_choice':0})
    source = family.openfood.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(source)!=read_json(source.with_name('results.json'))['results']['locked']['ledger_sha256']:
        raise ValueError('The reference predictions changed.')
    anchor = open_ledger(source,data)
    query = anchor.reshape(-1,2)
    ix, grams = family.mass_forecast(data,mass_assets,data.train,data.val,bank['ref'],query,mass_rule,None)
    proposals,info = vote(data,bank,matrices,data.train,data.val,query[:,1],grams)
    for _,_,rows in info.values():
        np.testing.assert_array_equal(rows,ix)
    outcomes = {}
    for name,rule in choices.items():
        revised = query.copy()
        if rule:
            spec = rule['rule']
            revised[:,1] *= np.exp(spec[-1]*proposals[tuple(spec[:-1])])
        revised = revised.reshape(anchor.shape)
        path = OUTPUT/(name+'-predictions.csv')
        save_predictions(path,data,revised,data.val)
        np.testing.assert_array_equal(revised,open_ledger(path,data))
        y = data.targets[data.val,None,1]
        err = abs(revised[:,:,1]-y)-abs(anchor[:,:,1]-y)
        high = y[:,0]>=np.quantile(data.targets[data.train,1],.75)
        outcomes[name] = {'metrics':metrics(data,revised,data.val),'paired':paired(data,anchor,revised),
                          'high_change_kcal':float(err[high].mean()),'ledger_sha256':sha256(path)}
    table, true_code,_ = family.openfood.prior.prior.workbook(data,data.val)
    measured = table[:,2]/table[:,0]
    rng = np.random.default_rng(5804)
    draws = rng.integers(len(data.val),size=(12000,len(data.val)))
    def summarize(d):
        return {'mean':float(d.mean()),'ci95':np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                'better_tied_worse':[int((d< -1.e-7).sum()), int((abs(d)<=1.e-7).sum()),int((d>1.e-7).sum())]}
    baseline = abs(info['old'][0]['log-mean'].reshape(-1,VIEWS)-measured[:,None]).mean(1)
    diagnostics = {}
    matches = {}
    for name,(estimate,winner,_) in info.items():
        matches[name] = (np.where(winner>=0,bank['codes'][winner.clip(0)],'').reshape(-1,VIEWS)==true_code[:,None]).mean(1)
        for method,val in estimate.items():
            loss = abs(val.reshape(-1,VIEWS)-measured[:,None]).mean(1)
            diagnostics[name+'/'+method] = {'mae':float(loss.mean()),'vs_old':summarize(loss-baseline)}
    ds = info[choice[0]][0][choice[1]]
    dest = OUTPUT/'single-photo-recipes.csv'
    save_csv(dest,[{'object_id':data.objects[i]['object_id'],'rgb_member':data.objects[i]['views'][s],
                    'predicted_kcal_g':float(v),'old_code':str(bank['codes'][w]) if w>=0 else '',
                    'matched_code':str(bank['codes'][n]) if n>=0 else ''}
                   for i,s,v,w,n in zip(bank['ids'][ix],bank['slots'][ix],ds,info['old'][1],info['specific'][1],strict=True)])
    atomic_json(OUTPUT/'results.json',{'training_lock':sha256(lock),'outcomes':outcomes,'density_choice':list(choice),
                'density':diagnostics,'matched_code':{k:{'accuracy':float(v.mean()),
                    'old_minus_new':summarize(matches['old']-v)} for k,v in matches.items()},
                'photo_records':sha256(dest),'historical_test_evaluations':0})
    print('Nutrient correction',choice,{k:v['metrics']['selection_score'] for k,v in outcomes.items()},flush=True)


if __name__=='__main__':
    run()
