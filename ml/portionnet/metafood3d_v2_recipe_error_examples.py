"""Explain the signed single-photo recipe audit on individual held foods, after model selection."""

from collections import Counter
from zipfile import ZipFile
import json

import numpy as np

from . import metafood3d_v2_recipe_code_guard as guard
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


def run():
    prior=guard.prior
    data=Development.load(PREPARED)
    train,codes,book=prior.workbook(data,data.train)
    held,true_codes,_=prior.workbook(data,data.val)
    pose=prior.ruler.physical.pose.load(data)
    rgb,_,_=prior.ruler.physical.visible.visual.rgb_inputs(data)
    recipes,_=prior.recipe.verify_features(data,prior.recipe.IR_FEATURES,768,['recipe_crop'])
    survey,_=prior.usda.survey_foods()
    with ZipFile(prior.usda.USDA) as archive, archive.open('surveyDownload.json') as stream:
        descriptions={str(row['foodCode']):row['description'] for row in json.load(stream)['SurveyFoods']}
    ids,slots=pose['ids'],pose['slots']
    train_reference,_=prior.ruler.physical.parent.training_reference(data)
    base_file=prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(base_file)!=read_json(prior.ruler.physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Baseline ledger mismatch.')
    base=open_ledger(base_file,data)
    sources=rgb[0],recipes[0],ids,slots,train,codes,survey
    rows,_,_,mass,calorie,_=guard.forecast(data,sources,data.train,data.val,train_reference,base.reshape(-1,2))
    a=prior.ruler.gallery(rgb[0],data.train,ids[rows],slots[rows])
    b=prior.ruler.gallery(recipes[0],data.train,ids[rows],slots[rows])
    kernel=tuple((x+y)*.5 for x,y in zip(a,b,strict=True))
    weights=prior.ruler.solve(kernel,np.eye(len(data.train))).clip(min=0.)
    closest=np.argpartition(-weights,11,axis=1)[:,:12]
    sparse=np.zeros_like(weights)
    np.put_along_axis(sparse,closest,np.take_along_axis(weights,closest,axis=1),axis=1)
    sparse/=sparse.sum(1,keepdims=True)
    keys,inverse=np.unique(codes,return_inverse=True)
    votes=sparse@np.eye(len(keys))[inverse]
    top=keys[votes.argmax(1)].reshape(-1,VIEWS)
    predicted_g=np.exp(mass).reshape(-1,VIEWS)
    predicted_density=np.exp(calorie).reshape(-1,VIEWS)
    density=held[:,2]/held[:,0]
    err_with_mass=np.abs((predicted_density-density[:,None])*held[:,0,None])
    truth=read_json(guard.OUTPUT/'results.json')['diagnostic']
    np.testing.assert_allclose([err_with_mass.mean(),abs(predicted_g-held[:,0,None]).mean()],
                               [truth['true-grams-photo-code'],truth['estimated-mass-mae-g']])
    records=[]
    for j,row in enumerate(held):
        common,n=Counter(top[j]).most_common(1)[0]
        records.append({'food':data.objects[data.val[j]]['object_id'],'grams_true':float(row[0]),
            'grams_estimated_mean':float(predicted_g[j].mean()),'true_kcal':float(row[2]),
            'density_true_kcal_g':float(density[j]),'density_estimated_mean_kcal_g':float(predicted_density[j].mean()),
            'energy_mae_if_mass_known_kcal':float(err_with_mass[j].mean()),
            'current_energy_mae_kcal':float(abs(base[j,:,1]-row[2]).mean()),
            'true_code':true_codes[j],'true_description':descriptions[true_codes[j]],
            'training_specimens_with_true_code':int((codes==true_codes[j]).sum()),
            'top_code_matches_out_of_20':int((top[j]==true_codes[j]).sum()),
            'most_frequent_top_code':common,'most_frequent_description':descriptions.get(common),
            'most_frequent_top_code_views':int(n)})
    records.sort(key=lambda r:r['energy_mae_if_mass_known_kcal'],reverse=True)
    loss=err_with_mass.mean(1)
    ratios=abs(predicted_density-density[:,None]).mean(1)
    quant=float(np.quantile(train[:,0],.75))
    heavy=held[:,0]>=quant
    masks=top==true_codes[:,None]
    amounts=np.array([survey[k]['kcal_g'] if survey.get(k,{}).get('kcal_g') else
                      np.exp(np.median(np.log(train[codes==k,2]/train[codes==k,0]))) for k in keys])
    np.testing.assert_allclose(np.exp(votes@np.log(amounts)).reshape(-1,VIEWS),predicted_density)
    winner_density=amounts[votes.argmax(1)].reshape(-1,VIEWS)
    winner_loss=abs(winner_density-density[:,None])*held[:,0,None]
    per_food_delta=(winner_loss-err_with_mass).mean(1)
    draw=np.random.default_rng(2412).integers(len(held),size=(12000,len(held)))
    evidence={'mean_abs_kcal_if_grams_known_mixed_code':float(err_with_mass.mean()),
              'mean_abs_kcal_if_grams_known_top_code':float(winner_loss.mean()),
              'mean_delta_kcal_paired_food_ci95':np.quantile(per_food_delta[draw].mean(1),[.025,.975]).tolist(),
              'correct_incorrect_top_code_kcal_mae':[float(winner_loss[m].mean()) for m in (masks,~masks)],
              'mean_abs_kcal_if_estimated_grams_mixed_code':float(abs(predicted_density*predicted_g-held[:,2,None]).mean()),
              'mean_abs_kcal_if_estimated_grams_top_code':float(abs(winner_density*predicted_g-held[:,2,None]).mean())}
    result={'dataset':data.fingerprint,'script_sha256':sha256(__file__),'workbook_sha256':book,
            'basis_sha256':sha256(guard.OUTPUT/'results.json'),
            'foods':len(held),'photos':len(rows),'historical_test_rows':0,
            'density_error_if_mass_known_mean_kcal':float(loss.mean()),
            'worst_5_fraction_of_that_error':float(np.sort(loss)[-5:].sum()/loss.sum()),
            'training_upper_quarter_mass_cutoff_g':quant,'held_heavy_n':int(heavy.sum()),
            'heavy_ordinary_density_mae_kcal_g':[float(ratios[m].mean()) for m in (heavy,~heavy)],
            'heavy_ordinary_true_mass_calorie_mae':[float(loss[m].mean()) for m in (heavy,~heavy)],
            'top_code_matches':int(masks.sum()),'correct_wrong_code_true_mass_calorie_mae':[float(err_with_mass[m].mean()) for m in (masks,~masks)],
            'fixed_after_selection_top_code_vs_weighted_density_diagnostic':evidence,
            'records':records}
    atomic_json(prior.OUTPUT/'error-examples.json',result)
    print({k:v for k,v in result.items() if k not in ('records',)},[r['food'] for r in records[:5]],flush=True)


if __name__=='__main__':
    run()
