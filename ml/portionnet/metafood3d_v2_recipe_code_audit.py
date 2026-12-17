"""After selection, bound how much category and exact code each resolve the food-energy lookup."""

import numpy as np

from . import metafood3d_v2_shell_mass_recipe as prior
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


def run():
    data=Development.load(PREPARED)
    train,codes,_=prior.workbook(data,data.train)
    dev,true_codes,_=prior.workbook(data,data.val)
    source=prior.OUTPUT/'results.json'
    original=read_json(source)
    ids=np.repeat(data.val,VIEWS)
    slots=np.tile(np.arange(VIEWS),len(data.val))
    rgb,_,_=prior.ruler.physical.visible.visual.rgb_inputs(data)
    recipes,_=prior.recipe.verify_features(data,prior.recipe.IR_FEATURES,768,['recipe_crop'])
    a=prior.ruler.gallery(rgb[0],data.train,ids,slots)
    b=prior.ruler.gallery(recipes[0],data.train,ids,slots)
    weights=prior.ruler.solve(tuple(.5*(a[i]+b[i]) for i in (0,1)),np.eye(len(data.train)))
    keys,index=np.unique(codes,return_inverse=True)
    survey,_=prior.usda.survey_foods()
    kcal=np.array([survey[k]['kcal_g'] if survey.get(k,{}).get('kcal_g') else
                   np.median(train[index==j,2]/train[index==j,0]) for j,k in enumerate(keys)])
    actual=np.repeat(dev[:,2]/dev[:,0],VIEWS)
    code=np.repeat(true_codes,VIEWS)
    names=np.repeat(data.classes[data.val],VIEWS)
    use_category=data.classes[data.train][None,:]==names[:,None]
    code_family=np.array([k[:3] for k in codes])[None,:]==np.array([k[:3] for k in code])[:,None]
    flags={'original-photo':np.ones_like(use_category),'correct-category':use_category,'correct-code-prefix':code_family}
    outputs={}
    sample=np.random.default_rng(117).integers(len(data.val),size=(10000,len(data.val)))
    for name,m in flags.items():
        eligible=m.any(1)
        m=m.copy()
        m[~eligible]=True
        positive=np.where(m,weights,-np.inf)
        selected=np.argpartition(-positive,11,axis=1)[:,:12]
        nearest=np.zeros_like(positive)
        np.put_along_axis(nearest,selected,np.take_along_axis(positive,selected,axis=1).clip(min=0),axis=1)
        fallback=np.where(m,weights,-np.inf).argmax(1)
        missing=nearest.sum(1)<=0
        nearest[missing,fallback[missing]]=1
        prob=(nearest/nearest.sum(1,keepdims=True))@np.eye(len(keys))[index]
        top=prob.argmax(1)
        predicted=np.exp(prob@np.log(kcal))
        delta=abs(predicted-actual)
        right=keys[top]==code
        if name=='original-photo':
            base=delta.copy()
            np.testing.assert_allclose(np.mean(right),original['diagnostic']['code_matching']['photo_code_accuracy'])
        diff=(delta-base).reshape(-1,VIEWS).mean(1)
        outputs[name]={'eligible_photos':int(eligible.sum()),'top_code_accuracy':float(right.mean()),
                 'mean_absolute_kcal_g':float(delta.mean()),'mean_abs_kcal_g_delta_ci95':np.quantile(diff[sample].mean(1),[.025,.975]).tolist(),
                 'incorrect_code_but_top_kcal_within_0_2':int(((~right)&(abs(kcal[top]-actual)<=.2)).sum()),
                 'wrong_top_code_photos':int((~right).sum()),'mean_abs_kcal_g_with_true_mass_kcal':float((delta*np.repeat(dev[:,0],VIEWS)).mean())}
    code_lookup={k:(np.median(train[codes==k,1]/train[codes==k,0]),np.median(train[codes==k,2]/train[codes==k,0])) for k in keys}
    seen=np.isin(true_codes,keys)
    y=(dev[:,1:3]/dev[:,:1])[seen]
    estimate=np.stack([code_lookup[k] for k in true_codes[seen]])
    rel=100*abs(estimate/y-1)
    examples=[]
    for row in np.argsort(-rel[:,0])[:5]:
        i=np.flatnonzero(seen)[row]
        examples.append({'food':data.objects[data.val[i]]['object_id'],'code':true_codes[i],
                         'mL_g_workbook':float(y[row,0]),'mL_g_train_code_median':float(estimate[row,0]),
                         'kcal_g_workbook':float(y[row,1]),'kcal_g_train_code_median':float(estimate[row,1])})
    results={'source_results_sha256':sha256(source),'script_sha256':sha256(__file__),'known_recipe_or_category_diagnostic':outputs,
             'exact_code_training_lookup':{'foods':int(seen.sum()),'median_abs_relative_pct_ml_g_kcal_g':np.median(rel,axis=0).tolist(),
                'mean_abs_relative_pct_ml_g_kcal_g':rel.mean(0).tolist(),'worst_mL_g_examples':examples},'historical_test_rows':0}
    atomic_json(prior.OUTPUT/'code-audit.json',results)
    print(outputs,results['exact_code_training_lookup'],flush=True)


if __name__=='__main__':
    run()
