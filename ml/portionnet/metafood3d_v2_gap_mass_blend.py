"""Test whether the carved-shell estimate improves the stronger portion-derived gram estimate."""

from itertools import product
import numpy as np

from . import metafood3d_v2_gap_recipe_agreement as combo
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics,save_predictions


OUTPUT=combo.OUTPUT/'mass-blend'
DIRECTIONS=('both','add','subtract')
GATES=('all','visible-gap','ordinary','changes-mass-same-way')
STEPS=(.125,.25,.5)


def prepare(data):
    geo,geo_hash=combo.gaps.geometry(data,'train')
    assets,receipt=combo.gaps.features(data,geo,True)
    table,food_code,source=combo.codes.prior.workbook(data,data.train)
    survey,_=combo.codes.prior.usda.survey_foods()
    r=combo.gaps.ruler
    recipes,info=combo.codes.prior.recipe.verify_features(data,combo.codes.prior.recipe.IR_FEATURES,768,['recipe_crop'])
    pose=r.physical.pose.load(data)
    rgb,outline,depth,_,ids,slots=assets
    return (rgb,outline,depth,ids,slots,r.scans(data,data.train)),assets,geo,(rgb,recipes[0],ids,slots,table,food_code,survey),pose


def shift(rule,mass,gap,high,source):
    reference=mass['from-parent-portion']
    delta=np.log(mass[source]/reference).clip(-.7,.7)
    if rule['direction']=='add':
        delta=delta.clip(min=0.)
    elif rule['direction']=='subtract':
        delta=delta.clip(max=0.)
    gate=rule['gate']
    if gate in ('visible-gap','ordinary'):
        delta=np.where(gap if gate=='visible-gap' else ~gap,delta,0.)
    if gate=='changes-mass-same-way':
        # Require the act of carving to support the same change as the final geometry-to-parent comparison.
        amount=np.log(mass[source]/mass['outer-only'])
        delta=np.where(delta*amount>0.,delta,0.)
    if rule['protect-heavy']:
        delta=np.where((reference>high)&(delta<0.),0.,delta)
    return rule['strength']*delta


def run():
    data=Development.load(PREPARED)
    assets=prepare(data)
    r=combo.gaps.ruler
    ref,proof=r.physical.parent.training_reference(data)
    flat=ref.reshape(-1,2)
    ids=assets[0][3]
    table=assets[3][4]
    y=np.repeat(table[:,0],3)
    trials={k:[] for k in product(DIRECTIONS,GATES,(False,True),STEPS)}
    for seed in r.physical.pose.SEEDS:
        out={}
        gap=np.zeros(len(flat),dtype=bool)
        cut=np.zeros(len(flat))
        groups=[]
        for f,h in data.folds(seed):
            q=np.flatnonzero(np.isin(ids[:len(flat)],h))
            rows,_,mass,support=combo.fit_queries(data,assets,f,h,ref,flat[q],seed)
            np.testing.assert_array_equal(q,rows)
            for k,v in mass.items():
                out.setdefault(k,np.zeros(len(flat)))[q]=v
            groups.append(q)
            gap[q]=support
            cut[q]=np.quantile(table[np.searchsorted(data.train,f),0],.75)
        base=out['from-parent-portion']
        for (direction,gate,protect,step),rows in trials.items():
            rule={'direction':direction,'gate':gate,'protect-heavy':protect,'strength':step}
            d=shift(rule,out,gap,cut,'aligned')
            err=abs(base*np.exp(d)-y)-abs(base-y)
            rows.append({'mean':float(err.mean()),'folds':[float(err[q].mean()) for q in groups],
                'large':float(err[y>=np.quantile(y,.75)].mean()),'drop_best':float(np.sort(err.reshape(-1,3).mean(1))[1:].mean())})
    options=[{'direction':key[0],'gate':key[1],'protect-heavy':key[2],'strength':key[3],'seeds':v,
              'qualified':all(s['mean']<0 and s['drop_best']<0 and s['large']<=0 and sum(g<0 for g in s['folds'])>=4 for s in v),
              'mean':float(np.mean([s['mean'] for s in v]))} for key,v in trials.items()]
    rules={k:min((s for s in options if k=='training-best' or s['qualified']),key=lambda s:s['mean'],default=None)
           for k in ('locked','training-best')}
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source_sha256':sha256(__file__),'earlier_lock_sha256':sha256(combo.OUTPUT/'training-lock.json'),
                'dataset':data.fingerprint,'reference':proof,'options':options,'choices':rules,'dev_labels_during_choice':0})
    file=r.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(file)!=read_json(r.physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Reference ledger has changed')
    base=open_ledger(file,data)
    q,_,mass,support=combo.fit_queries(data,assets,data.train,data.val,ref,base.reshape(-1,2),None)
    old=mass['from-parent-portion']
    records={}
    led=[]
    idx,sl=assets[0][3:5]
    for i in range(len(q)):
        obj=data.objects[idx[q[i]]]
        led.append({'object_id':obj['object_id'],'rgb_member':obj['views'][sl[q[i]]],'parent_mass_g':old[i]})
    predictions={}
    for name,rule in rules.items():
        for src in ('aligned','outer-only','wrong-gap'):
            change=shift(rule,mass,support,np.quantile(table[:,0],.75),src) if rule else np.zeros_like(old)
            new=old*np.exp(change)
            predictions[name+'-'+src]=(new,change)
            for i,row in enumerate(led):
                row[name+'-'+src+'_g']=float(new[i])
    file=OUTPUT/'mass-predictions.csv'
    save_csv(file,led)
    truth,_,_=combo.codes.prior.workbook(data,data.val)
    target=np.repeat(truth[:,0],VIEWS)
    old_error=abs(target-old)
    for label,(new,change) in predictions.items():
        delta=(abs(new-target)-old_error).reshape(-1,VIEWS).mean(1)
        recal=base.copy()
        recal[...,1]*=np.exp(change.reshape(base.shape[:2]))
        records[label]={'mass_mae_g':float(abs(new-target).mean()),'paired_mass_g':combo.gaps.bootstrap(delta),
                        'foods_better_equal_worse':[int((delta<-1e-9).sum()),int((abs(delta)<=1e-9).sum()),int((delta>1e-9).sum())],
                        'edited_images':int((abs(change)>1e-9).sum()),'energy_only_transfer':metrics(data,recal,data.val),
                        'energy_only_transfer_vs_reference':paired(data,base,recal)}
    atomic_json(OUTPUT/'results.json',{'training_lock_sha256':sha256(lock),'mass_predictions_sha256':sha256(file),
             'parent_mass_mae_g':float(old_error.mean()),'results':records,'historical_test_evaluations':0})
    print('Mass endpoint',rules,[(k,v['mass_mae_g'],v['energy_only_transfer']['selection_score']) for k,v in records.items()],flush=True)


if __name__=='__main__':
    run()
