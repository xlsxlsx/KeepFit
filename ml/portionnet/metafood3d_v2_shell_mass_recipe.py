"""Decompose native scan conversion into mass per shell, volume per gram, and kcal per gram."""

import hashlib
from io import BytesIO
from itertools import combinations, product
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from . import metafood3d_v2_projected_scale as ruler
from . import metafood3d_v2_seed7_irclip_compare as recipe
from . import metafood3d_v2_seed7_usda_portions as usda
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_smoke import XLSX_NS
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = ruler.OUTPUT.parent/'portionnet-shell-mass-recipe-v1'
AXES = ('mass-per-shell', 'mL-per-gram', 'kcal-per-gram')
ARMS = ('packing', 'recipe', 'separate', 'narrow-code', 'usda-code')
STEPS = (.125, .25, .5, 1.)


def workbook(data, ids):
    manifest = read_json(data.root/'dataset.json')
    with ZipFile(manifest['archive']) as z:
        book = z.read(manifest['audit']['workbook_member'])
    if hashlib.sha256(book).hexdigest() != manifest['audit']['workbook_sha256']:
        raise ValueError('Nutrition workbook changed.')
    with ZipFile(BytesIO(book)) as z:
        strings = [''.join(t.text or '' for t in r.findall('.//m:t', XLSX_NS))
                   for r in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        rows = ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('m:sheetData/m:row', XLSX_NS)
    def fields(row):
        out = {}
        for cell in row:
            value = cell.findtext('m:v', namespaces=XLSX_NS)
            if value is not None:
                out[cell.get('r').rstrip('0123456789')] = strings[int(value)] if cell.get('t') == 's' else value
        return out
    columns = {v:k for k,v in fields(rows[0]).items()}
    numbered = {int(r.get('r')):r for r in rows[1:]}
    keys = ('Weight (g)', 'Volume', 'Energy (Kcal)', 'Fat (g)', 'Carbs (g)', 'Protein (g)')
    records = [fields(numbered[data.objects[i]['workbook_row']]) for i in ids]
    vals = np.array([[float(r[columns[k]]) for k in keys] for r in records])
    np.testing.assert_allclose(vals[:,1:3], data.targets[ids], rtol=1.e-6)
    if (vals[:,:3]<=0).any():
        raise ValueError('Invalid portion labels.')
    codes = np.array([r[columns['FNDDS Food Code']] for r in records])
    return vals, codes, manifest['audit']['workbook_sha256']


def factors(table, log_shell):
    logs = np.log(table[:,:3])
    return np.column_stack((logs[:,0]-log_shell, logs[:,1]-logs[:,0], logs[:,2]-logs[:,0]))


def conversion(f):
    return f[:,:1] + f[:,1:]


def prototype_values(code, label, survey):
    keys, inverse = np.unique(code, return_inverse=True)
    middle = np.stack([np.median(label[inverse == i],axis=0) for i in range(len(keys))])
    external = middle.copy()
    for i,k in enumerate(keys):
        row = survey.get(k,{})
        if row.get('kcal_g') is not None:
            external[i,1] = np.log(row['kcal_g'])
        if row.get('g_ml') is not None:
            external[i,0] = -np.log(row['g_ml'])
    return keys, inverse, middle, external


def forecasts(data, inputs, fit, held, probability):
    assets, recipe_features, labels, codes, survey = inputs
    h, values, camera = ruler.forecast(data, assets, fit, held, probability)
    f = np.searchsorted(data.train, fit)
    ids, slots = (assets[3][h],assets[4][h])
    rgb = ruler.gallery(assets[0],fit,ids,slots)
    sem = ruler.gallery(recipe_features,fit,ids,slots)
    local = ruler.numeric(assets[1],fit,ids,slots)
    depth = ruler.numeric(assets[2],fit,ids,slots)
    packing = tuple(rgb[i]+.45*local[i]+.55*depth[i] for i in (0,1))
    mix = tuple(.5*(rgb[i]+sem[i]) for i in (0,1))
    ordinary = ruler.solve(rgb,labels[f])
    np.testing.assert_allclose(conversion(ordinary),camera['fill'],atol=3.e-6)
    weight = ruler.solve(packing, labels[f,:1])
    nutrients = ruler.solve(mix,labels[f,1:])
    keys,inverse,prior,external = prototype_values(codes[f],labels[f,1:],survey)
    kernel_weights = ruler.solve(mix,np.eye(len(fit)))
    votes = kernel_weights.clip(min=0)
    # Nearest positive visual exemplars can vote for the same recipe code.
    nearest = np.argpartition(-votes, 11, axis=1)[:,:12]
    keep = np.zeros_like(votes)
    np.put_along_axis(keep,nearest,np.take_along_axis(votes,nearest,axis=1),axis=1)
    class_prob = (keep / keep.sum(1,keepdims=True).clip(1.e-10)) @ np.eye(len(keys))[inverse]
    pred_code = keys[class_prob.argmax(1)]
    separate = np.column_stack((weight,nutrients))
    all_factors = {'original':ordinary,'packing':np.column_stack((weight,ordinary[:,1:])),
                   'recipe':np.column_stack((ordinary[:,0],nutrients)),'separate':separate,
                   'narrow-code':np.column_stack((weight,class_prob@prior)),
                   'usda-code':np.column_stack((weight,class_prob@external))}
    shell = 3*camera['native_diameter']+camera['shape']
    return h, shell, all_factors, pred_code


def shifted(anchor,plain,modified,strength):
    return anchor*np.exp(strength*(conversion(modified)-conversion(plain)).clip(-.5,.5))


def audit(data,fit_labels,fit_codes,survey,dev_table,dev_codes,dev_hull,predicted_hull,forecasts,pred_code):
    gold = factors(dev_table,dev_hull)
    match = np.repeat(gold,VIEWS,axis=0)
    base = forecasts['original']
    shape = (len(data.val),VIEWS,2)
    results = {}
    for n in range(4):
        for axes in combinations(range(3),n):
            x = base.copy()
            x[:,list(axes)] = match[:,list(axes)]
            pred = np.exp(predicted_hull[:,None]+conversion(x)).reshape(shape)
            results['+'.join(AXES[i] for i in axes) or 'photo'] = metrics(data,pred,data.val)
    exact = np.repeat(dev_hull,VIEWS)
    y = np.repeat(data.targets[data.val].astype(float),VIEWS,axis=0)
    full_log_error = (predicted_hull[:,None] + conversion(base)) - np.log(y)
    log_shell = predicted_hull-exact
    decomposition = []
    # The component covariance with total error measures its additive share of MSE, including cross terms.
    for t in range(2):
        columns = np.column_stack((log_shell,base[:,0]-match[:,0],base[:,t+1]-match[:,t+1]))
        error = full_log_error[:,t]
        np.testing.assert_allclose(columns.sum(1),error,atol=2e-6)
        decomposition.append({'rms_log_error':np.sqrt((columns**2).mean(0)).tolist(),
                              'mse_shares':((columns*error[:,None]).mean(0)/np.mean(error**2)).tolist()})
    known,_,median,_ = prototype_values(fit_codes,fit_labels[:,1:],survey)
    internal = {k:v for k,v in zip(known,median,strict=True)}
    known_mask = np.isin(dev_codes,known)
    db_mask = np.array([survey.get(k,{}).get('kcal_g') is not None for k in dev_codes])
    rows = []
    for i,k in enumerate(dev_codes):
        item = survey.get(k,{})
        rows.append({'food':data.objects[data.val[i]]['object_id'],'code':k,'train_code':bool(known_mask[i]),
                     'kcal_g':float(np.exp(gold[i,2])),'train_median_kcal_g':float(np.exp(internal[k][1])) if k in internal else None,
                     'database_kcal_g':item.get('kcal_g'),'g_per_ml':float(np.exp(-gold[i,1])),
                     'profile_code_accuracy':float(np.mean(pred_code.reshape(-1,VIEWS)[i]==k))})
    individual = {}
    for k,vals in forecasts.items():
        individual[k] = {'mae_log_per_factor':abs(vals-match).mean(0).tolist(),
                         'picture_to_outcome':metrics(data,np.exp(predicted_hull[:,None]+conversion(vals)).reshape(shape),data.val)}
    ext_values=np.array([survey.get(k,{}).get('kcal_g') or np.nan for k in dev_codes])
    local_lookup=np.array([np.exp(internal[k][1]) if k in internal else np.nan for k in dev_codes])
    def summarize(g,ref,mask):
        delta=abs(g[mask]-ref[mask])
        return {'foods':int(mask.sum()),'mae':float(delta.mean()),'median_abs':float(np.median(delta)),
                'within_0_05':int((delta<=.05).sum())}
    code_stats={'unique_train_codes':len(known),'unique_dev_codes':len(np.unique(dev_codes)),
                'photo_code_accuracy':float(np.mean(pred_code==np.repeat(dev_codes,VIEWS))),
                'photo_code_accuracy_seen':float((pred_code.reshape(-1,VIEWS)[known_mask]==dev_codes[known_mask,None]).mean()),
                'true_code_training_lookup_kcal_g':summarize(np.exp(gold[:,2]),local_lookup,known_mask),
                'true_code_usda_lookup_kcal_g':summarize(np.exp(gold[:,2]),ext_values,db_mask),
                'macro_energy_diagnostic':float(abs(dev_table[:,2]-dev_table[:,3:]@np.array([9.,4.,4.])).mean())}
    db_gold=base.copy()
    elig=np.repeat(db_mask,VIEWS)
    db_gold[elig,2]=np.repeat(np.log(ext_values[db_mask]),VIEWS)
    survey_prediction=np.exp(predicted_hull[:,None]+conversion(db_gold)).reshape(shape)
    return {'measured_factor_substitutions':results,'log_error_mse':decomposition,'factor_performance':individual,
            'code_matching':code_stats,'workbook_examples':rows,'true_database_code_diagnostic':metrics(data,survey_prediction,data.val)}


def main():
    data=Development.load(PREPARED)
    table,code,source=workbook(data,data.train)
    survey,_=usda.survey_foods()
    bg=ruler.physical.pose.load(data)
    rgb,shape,digest=ruler.physical.visible.visual.rgb_inputs(data)
    depth,stamp=ruler.physical.visible.visual.checked_moge(ruler.physical.visible.DENSE,data,ruler.physical.visible.WEIGHT_SHA256)
    recipes,recipe_info=recipe.verify_features(data,recipe.IR_FEATURES,768,['recipe_crop'])
    geo=ruler.scans(data,data.train)
    physical_labels=factors(table,geo[1])
    assets=rgb[0],shape,depth,bg['ids'],bg['slots'],geo
    inputs=assets,recipes[0],physical_labels,code,survey
    strong,proof=ruler.physical.parent.training_reference(data)
    strong=strong.reshape(-1,2)
    nt=len(strong)
    truth=data.targets[bg['ids'][:nt]]
    trials={key:[] for key in product(ARMS,STEPS,(0,1))}
    for seed in ruler.physical.pose.SEEDS:
        oof={}
        groups=[]
        for fit,held in data.folds(seed):
            ix=np.flatnonzero(np.isin(bg['ids'][:nt],held))
            h,_,f,_=forecasts(data,inputs,fit,held,bg[str(seed)][ix])
            np.testing.assert_array_equal(h,ix)
            groups.append(ix)
            for k,val in f.items():
                oof.setdefault(k,np.full((nt,3),np.nan))[h]=val
        for (arm,step,t),runs in trials.items():
            updated=shifted(strong,oof['original'],oof[arm],step)
            d=(abs(updated-truth)-abs(strong-truth))[:,t]
            runs.append({'mean':float(d.mean()),'folds':[float(d[g].mean()) for g in groups],
                         'high':float(d[truth[:,t]>=np.quantile(truth[:,t],.75)].mean())})
    details=[]
    for (arm,step,t),runs in trials.items():
        clean=all(r['mean']<0 and r['high']<=0 and sum(v<0 for v in r['folds'])>=4 for r in runs)
        details.append({'arm':arm,'step':step,'endpoint':t,'runs':runs,'qualified':clean,'mean':float(np.mean([r['mean'] for r in runs]))})
    choices={name:[min((r for r in details if r['endpoint']==t and (name=='strongest-nonzero' or r['qualified'])),
                       key=lambda r:r['mean'],default=None) for t in (0,1)] for name in ('locked','strongest-nonzero')}
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'code_sha256':sha256(__file__),'dataset':data.fingerprint,'selection':choices,'training_runs':details,
              'workbook_sha256':source,'fndds_sha256':sha256(usda.USDA),'recipe_features':recipe_info['sha256'],
              'rgb_sha256':digest,'depth':stamp['features_sha256'],'anchor':proof,'development_labels_in_selection':0})
    h,shell,heads,pred_code=forecasts(data,inputs,data.train,data.val,bg['dev'])
    p=ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(p)!=read_json(ruler.physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Anchor ledger changed.')
    anchor=open_ledger(p,data)
    all_scores={}
    for name,rules in choices.items():
        updated=anchor.reshape(-1,2).copy()
        for t,rule in enumerate(rules):
            if rule:
                updated[:,t]=shifted(anchor.reshape(-1,2),heads['original'],heads[rule['arm']],rule['step'])[:,t]
        updated=updated.reshape(anchor.shape)
        ledger=OUTPUT/(name+'-predictions.csv')
        save_predictions(ledger,data,updated,data.val)
        np.testing.assert_array_equal(updated,open_ledger(ledger,data))
        all_scores[name]={'metrics':metrics(data,updated,data.val),'paired':paired(data,anchor,updated),'ledger_sha256':sha256(ledger)}
    dev_table,dev_codes,_=workbook(data,data.val)
    _,hull=ruler.scans(data,data.val)
    diag=audit(data,physical_labels,code,survey,dev_table,dev_codes,hull,shell,heads,pred_code)
    np.testing.assert_allclose(diag['measured_factor_substitutions']['photo']['selection_score'],
                               read_json(ruler.OUTPUT/'results.json')['standalone']['full']['selection_score'],atol=2e-7)
    atomic_json(OUTPUT/'results.json',{'lock_sha256':sha256(lock),'strong':all_scores,'diagnostic':diag,'historical_test_evaluations':0})
    print('Strong', {k:v['metrics']['selection_score'] for k,v in all_scores.items()},
          'geometry', {k:round(v['selection_score']*100,3) for k,v in diag['measured_factor_substitutions'].items()},
          'code',diag['code_matching'], 'mse',diag['log_error_mse'],flush=True)


if __name__=='__main__':
    main()
