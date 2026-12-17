"""Cross-check food mass from a carved shell against donor density and recipe cues in one RGB."""

from itertools import product
import numpy as np

from . import metafood3d_v2_registered_empty_readout as gaps
from . import metafood3d_v2_recipe_code_guard as codes
from . import metafood3d_v2_shell_material_bounds as density
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics,save_predictions


OUTPUT=gaps.OUTPUT.parent/'portionnet-gap-recipe-agreement-v1'
MODES=('geometry','agreed','independent','range')
SCOPES=('all','visible-gap','protect-large')
STEPS=(.125,.25,.5)


def agreement(left,right):
    return np.where(left*right>0,np.sign(left)*np.minimum(abs(left),abs(right)),0.)


def fit_queries(data,assets,fit,held,ref,p,seed):
    geom,features,carved,code_features,bg=assets
    rgb,recipe,ids,slots,table,_,_=code_features
    f=np.searchsorted(data.train,fit)
    q=np.flatnonzero(np.isin(ids,held))
    h,_,camera=gaps.ruler.forecast(data,geom,fit,held,bg['dev'] if seed is None else bg[str(seed)][q])
    np.testing.assert_array_equal(q,h)
    h,_,occ=gaps.readouts(data,features,carved,fit,held)
    np.testing.assert_array_equal(q,h)
    h,code,wrong,ref_mass,kcal_g,_=codes.forecast(data,code_features,fit,held,ref,p)
    np.testing.assert_array_equal(q,h)
    hids,ss=ids[h],slots[h]
    logp=np.log(p)
    fit_targets=np.log(table[f,:3])
    phys=3*camera['native_diameter']+camera['shape']
    outer=np.log(carved['hull'][f])
    phys+=np.median(outer-geom[-1][1][f])
    # Geometry neighbors depend on DINO and per-photo outline gaps.
    normalize=gaps.ruler.physical.visible.visual.unit
    protos=rgb[fit].mean(1)
    center=protos.mean(0)
    sim=normalize(rgb[hids,ss]-center)@normalize(protos-center).T
    visibility=features[3]
    fit_gap=visibility[fit].mean(1)[:,0]
    single_gap=visibility[hids,ss,0]
    sim=sim-.5*abs(fit_gap[None,:]-single_gap[:,None])
    ix=np.argsort(-sim,axis=1)[:,:16]
    value=np.take_along_axis(sim,ix,axis=1)
    weights=np.exp(12.*(value-value.max(1,keepdims=True)))
    weights/=weights.sum(1,keepdims=True)
    def percentile(vec,level=.5):
        return density.quantile(vec[ix],weights,level)
    def recipe_factor(vec):
        # mL/g uses similar training foods only. Energy/g comes from photo-predicted USDA code probabilities.
        return np.column_stack((percentile(fit_targets[:,1]-fit_targets[:,0]),vec))
    conversion=recipe_factor(kcal_g)
    semantic=ref_mass[:,None]+conversion-logp
    effective=fit_targets[:,0]-np.log(ref[f]).mean(1)[:,0]
    amount_guess=logp[:,0]+percentile(effective)
    gap_teacher=np.log(carved['retained'][f,1].clip(.02,1.))
    perm=gaps.ruler.physical.visible.shuffled_group_rows(data,fit)
    shuffled_kcal=kcal_g+wrong['portion-point']-code['portion-point']
    predictions={}
    masses={}
    for label,target,query,conversion in (('aligned',gap_teacher,occ['all'],conversion),
        ('outer-only',np.zeros_like(gap_teacher),np.zeros(len(q)),conversion),
        ('wrong-gap',gap_teacher[perm],occ['shuffled'],conversion),
        ('wrong-code',gap_teacher,occ['all'],recipe_factor(shuffled_kcal))):
        mass_per_carved=fit_targets[:,0]-outer-target
        gram=phys+query+percentile(mass_per_carved)
        masses[label]=np.exp(gram)
        raw=gram[:,None]+conversion-logp
        sem=ref_mass[:,None]+conversion-logp
        # Independent votes use disjoint signals for the correction.
        # One compares two mass estimates, another uses energy/gram from the photo, anchored by the frozen portion.
        difference=gram-amount_guess
        independent=agreement(difference[:,None],sem)
        lo=phys+query+percentile(mass_per_carved,.2)
        hi=phys+query+percentile(mass_per_carved,.8)
        in_mass_units=logp-conversion
        mass_outside=np.clip(in_mass_units,lo[:,None],hi[:,None])-in_mass_units
        predictions[label]={'geometry':raw,'agreed':agreement(raw,sem),'independent':independent,
                            'range':agreement(mass_outside,sem)}
    masses['from-parent-portion']=np.exp(ref_mass)
    return h,predictions,masses,single_gap>=np.quantile(visibility[fit,:,0],.75)


def change(rule,delta,before,gap,limit):
    d=delta[rule['mode']][:,rule['endpoint']].clip(-.55,.55)
    if rule['scope']=='visible-gap':
        d=np.where(gap,d,0.)
    elif rule['scope']=='protect-large':
        d=np.where((before>limit)&(d<0),0.,d)
    return before*np.exp(d*rule['strength'])


def run():
    data=Development.load(PREPARED)
    train,geosig=gaps.geometry(data,'train')
    assets,gapsig=gaps.features(data,train,True)
    table,code,source=codes.prior.workbook(data,data.train)
    survey,_=codes.prior.usda.survey_foods()
    recipes,recipe_info=codes.prior.recipe.verify_features(data,codes.prior.recipe.IR_FEATURES,768,['recipe_crop'])
    bg=gaps.ruler.physical.pose.load(data)
    rgb,outline,depth,_,ids,slots=assets
    geo=rgb,outline,depth,ids,slots,gaps.ruler.scans(data,data.train)
    recipe_bank=rgb,recipes[0],ids,slots,table,code,survey
    all_features=geo,assets,train,recipe_bank,bg
    ref,proof=gaps.ruler.physical.parent.training_reference(data)
    flat=ref.reshape(-1,2)
    y=data.targets[ids[:len(flat)]]
    trials={key:[] for key in product(MODES,SCOPES,STEPS,(0,1))}
    for seed in gaps.ruler.physical.pose.SEEDS:
        outputs={k:np.full_like(flat,np.nan) for k in MODES}
        subsets=[]
        gap=np.zeros(len(flat),dtype=bool)
        cut=np.zeros_like(flat)
        for f,h in data.folds(seed):
            q=np.flatnonzero(np.isin(ids[:len(flat)],h))
            rows,parts,_,g=fit_queries(data,all_features,f,h,ref,flat[q],seed)
            np.testing.assert_array_equal(rows,q)
            subsets.append(q)
            for method,v in parts['aligned'].items():
                outputs[method][q]=v
            gap[q]=g
            cut[q]=np.quantile(ref[np.searchsorted(data.train,f)],.75,axis=(0,1))
        for (name,scope,step,t),runs in trials.items():
            rule={'mode':name,'scope':scope,'strength':step,'endpoint':t}
            pred=change(rule,outputs,flat[:,t],gap,cut[:,t])
            d=abs(pred-y[:,t])-abs(flat[:,t]-y[:,t])
            runs.append({'mean':float(d.mean()),'folds':[float(d[q].mean()) for q in subsets],
                'drop_best':float(np.sort(d.reshape(-1,3).mean(1))[1:].mean()),
                'large':float(d[y[:,t]>=np.quantile(y[:,t],.75)].mean())})
    trials=[{'mode':k[0],'scope':k[1],'strength':k[2],'endpoint':k[3],'runs':s,
             'mean':float(np.mean([v['mean'] for v in s])),'qualified':all(v['mean']<0 and v['drop_best']<0 and v['large']<=0
             and sum(i<0 for i in v['folds'])>=4 for v in s)} for k,s in trials.items()]
    selected={key:[min((r for r in trials if r['endpoint']==t and (r['qualified'] or key=='best-nonzero')),
                        key=lambda r:r['mean'],default=None) for t in (0,1)] for key in ('locked','best-nonzero')}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'geometry':geosig,
        'single_rgb':gapsig,'workbook':source,'usda':sha256(codes.prior.usda.USDA),'recipe':recipe_info['sha256'],
        'reference':proof,'selection':selected,'trials':trials,'development_labels_in_selection':0})
    path=gaps.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(path)!=read_json(gaps.ruler.physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Reference predictions changed.')
    baseline=open_ledger(path,data)
    q,parts,mass,gap=fit_queries(data,all_features,data.train,data.val,ref,baseline.reshape(-1,2),None)
    cut=np.quantile(ref,.75,axis=(0,1))
    report={}
    for key,choice in selected.items():
        for label,values in parts.items():
            before=baseline.reshape(-1,2)
            current=before.copy()
            for t,rule in enumerate(choice):
                if rule:
                    current[:,t]=change(rule,values,before[:,t],gap,cut[t])
            current=current.reshape(baseline.shape)
            # identical identity and output recovery for every condition
            ledger=OUTPUT/(key+'-'+label+'.csv')
            save_predictions(ledger,data,current,data.val)
            np.testing.assert_array_equal(current,open_ledger(ledger,data))
            err=abs(current-data.targets[data.val,None,:])-abs(baseline-data.targets[data.val,None,:])
            report[key+'-'+label]={'metrics':metrics(data,current,data.val),'paired':paired(data,baseline,current),'ledger_sha256':sha256(ledger),
                'edited':(abs(current-baseline)>1.e-7).sum((0,1)).tolist(),
                'foods_improved':(err.mean(1)<-1.e-8).sum(0).tolist()}
    quantities,_,_=codes.prior.workbook(data,data.val)
    mass_y=quantities[:,0,None]
    masserr={k:abs(v.reshape(len(data.val),VIEWS)-mass_y).mean(1) for k,v in mass.items()}
    diag={'mass_mae_g':{k:float(v.mean()) for k,v in masserr.items()},
          'carved_vs_outer_g':gaps.bootstrap(masserr['aligned']-masserr['outer-only']),
          'visible_gap_photos':int(gap.sum()),'visible_gap_foods':int(gap.reshape(-1,VIEWS).any(1).sum())}
    atomic_json(OUTPUT/'results.json',{'training_lock':sha256(lock),'reference':metrics(data,baseline,data.val),'outputs':report,
        'diagnostic':diag,'historical_test_evaluations':0})
    print('Gap and recipe agreement',[(k,round(v['metrics']['selection_score']*100,4)) for k,v in report.items()],diag,flush=True)


if __name__=='__main__':
    run()
