"""Test whether thick regions should count more than equal-area regions when reading food composition."""

from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch

from . import metafood3d_v2_cell_food_features as cells
from . import metafood3d_v2_registered_ray_readout as rays
from . import metafood3d_v2_shell_mass_recipe as recipe
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = cells.OUTPUT
MATERIAL = ('mass-and-recipe','energy-per-predicted-ml','energy-error')
ROUTES = ('spatial-difference','direct')
STEPS = (.125,.25,.5)


def pool(x,w):
    weights = w/w.sum(1,keepdim=True).clamp_min(1.e-7)
    first = torch.bmm(weights[:,None],x).squeeze(1)
    second = torch.bmm(weights[:,None],x.square()).squeeze(1)
    std = torch.sqrt((second-first.square()).clamp_min(1.e-8))
    return torch.cat((first,.6*std),1).cpu().numpy()


def geometry_design(photos,shapes):
    parts=[]
    for start in range(0,len(photos),32):
        ix=slice(start,start+32)
        a,_=rays.design(photos[ix,None],shapes[ix,None])
        parts.append(a[:,0].half())
    return torch.cat(parts)


def assets(data):
    with rays.checked('train',data) as z:
        np.testing.assert_array_equal(data.train,z['ids'])
        train_photos,truth=z['photos'],z['targets']
    with rays.checked('dev',data) as z:
        np.testing.assert_array_equal(data.val,z['ids'])
        # Only image-derived color and coverage are loaded for held foods.
        held_photos=z['photos']
    ids,slots,signature=cells.land.signed_rows(data)
    file=OUTPUT/'cell-descriptors.npz'
    meta=read_json(OUTPUT/'features.json')
    if sha256(file)!=meta['sha256'] or meta['signed_slots']!=signature:
        raise ValueError('Patch evidence does not align with the signed rows.')
    with np.load(file) as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['slots'],slots)
        patches=torch.from_numpy(z['tokens']).to('cuda',torch.float32)
    raw,outline,visual_digest=rays.ruler.physical.visible.visual.rgb_inputs(data)
    current=np.empty((len(ids),*train_photos.shape[2:]),dtype='f2')
    n=len(data.train)*3
    current[:n]=train_photos[np.searchsorted(data.train,ids[:n]),slots[:n]]
    current[n:]=held_photos[np.searchsorted(data.val,ids[n:]),slots[n:]]
    visible=torch.from_numpy(current[:,0].reshape(len(ids),256)).to('cuda',torch.float32)
    design=geometry_design(current,outline[ids,slots])
    return (ids,slots,patches,visible,design,raw[0],rays.statistics(data,train_photos,truth,outline)),visual_digest


def representations(bank,fit_pos):
    ids,slots,patches,visible,design,global_feat,stats=bank
    beta=rays.coefficients(stats,fit_pos)['local-rgb']
    b=torch.as_tensor(beta[:,1].copy(),device='cuda')
    field=(design.float()@b).clamp(0.,1.45)
    moved=field.reshape(-1,16,16).flip((1,2)).reshape(-1,256)
    # The model may hypothesize a hull over empty space. Only cells with visible food vote on ingredients.
    return {'area':pool(patches,visible),'volume':pool(patches,visible*field),
            'reversed':pool(patches,visible*moved),'center':pool(patches,visible*torch.as_tensor(
                center_weights(),device='cuda')[None])}


def center_weights():
    v=(np.arange(16,dtype='f')+.5)/8-1
    return np.exp(-(v[None,:]**2+v[:,None]**2)).ravel()


def image_kernel(x,fit_rows,held_rows):
    anchors=x[fit_rows].reshape(-1,3,x.shape[-1]).mean(1)
    return rays.ruler.physical.object_kernel(anchors,x[held_rows])


def forecasts(data,bank,ref,query_ref,table,fit,held):
    ids,slots,_,_,_,whole,_=bank
    fit=np.sort(fit)
    f=np.searchsorted(data.train,fit)
    tr=np.flatnonzero(np.isin(ids,fit))
    h=np.flatnonzero(np.isin(ids,held))
    np.testing.assert_array_equal(ids[tr],np.repeat(fit,3))
    materials=table[f]
    ref_fit=np.log(ref[f]).mean(1)
    y=np.column_stack((np.log(materials[:,0])-ref_fit[:,0],
                       np.log(materials[:,2]/materials[:,0]),
                       np.log(materials[:,2])-ref_fit[:,0],
                       np.log(materials[:,2])-ref_fit[:,1]))
    kernel=rays.ruler.gallery(whole,fit,ids[h],slots[h])
    raw=representations(bank,f)
    out={}
    for mode,x in raw.items():
        local=image_kernel(x,tr,h)
        gram,cross=(.35*kernel[i]+local[i] for i in (0,1))
        gram=gram.astype(np.float64)
        gram.flat[::len(gram)+1]+=.65
        # Separate penalties allow the mass component to remain smoother than the recipe component.
        centered=y-y.mean(0)
        sol=cho_solve(cho_factor(gram),centered)
        estimate=cross@sol+y.mean(0)
        smooth=gram+1.7*np.eye(len(gram))
        mass=cross@cho_solve(cho_factor(smooth),centered[:,0])+y[:,0].mean()
        v,e=np.log(query_ref).T
        estimates=np.stack((v+mass+estimate[:,1],v+estimate[:,2],e+estimate[:,3]),1)
        out[mode]=(estimates,estimate[:,1])
    return h,out


def adjust(ref,out,mode,route,source,step):
    j=MATERIAL.index(mode)
    current=np.log(ref)
    baseline=out['area'][0][:,j] if route=='spatial-difference' else current
    return np.exp(current+step*np.clip(out[source][0][:,j]-baseline,-.5,.5))


def run():
    data=Development.load(PREPARED)
    torch.set_num_threads(2)
    bank,visual_digest=assets(data)
    ids=bank[0]
    ref,provenance=rays.ruler.physical.parent.training_reference(data)
    flat=ref.reshape(-1,2)
    table,_,table_hash=recipe.workbook(data,data.train)
    gold=data.targets[ids[:len(flat)],1]
    trials={key:[] for key in product(MATERIAL,ROUTES,STEPS)}
    fold_density=[]
    for seed in rays.ruler.physical.pose.SEEDS:
        held_out={k:(np.full((len(flat),3),np.nan),np.full(len(flat),np.nan)) for k in ('area','volume','reversed','center')}
        groups=[]
        for fit,held in data.folds(seed):
            ix=np.flatnonzero(np.isin(ids[:len(flat)],held))
            h,choices=forecasts(data,bank,ref,flat[ix],table,fit,held)
            np.testing.assert_array_equal(ix,h)
            groups.append(ix)
            for k,pred in choices.items():
                for dest,src in zip(held_out[k],pred,strict=True):
                    dest[ix]=src
        actual=(table[:,2]/table[:,0]).repeat(3)
        fold_density.append({k:float(abs(np.exp(v[1])-actual).mean()) for k,v in held_out.items()})
        for (mode,route,step),runs in trials.items():
            pred=adjust(flat[:,1],held_out,mode,route,'volume',step)
            error=abs(pred-gold)-abs(flat[:,1]-gold)
            runs.append({'mean':float(error.mean()),'folds':[float(error[ix].mean()) for ix in groups],
                         'high':float(error[gold>=np.quantile(gold,.75)].mean()),
                         'drop_best':float(np.sort(error.reshape(-1,3).mean(1))[1:].mean())})
    rows=[]
    for (mode,route,step),runs in trials.items():
        qualified=all(r['mean']<0 and r['drop_best']<0 and r['high']<=0 and sum(x<0 for x in r['folds'])>=4 for r in runs)
        rows.append({'model':mode,'route':route,'strength':step,'qualified':qualified,'runs':runs,
                     'mean_change':float(np.mean([r['mean'] for r in runs]))})
    choices={'locked':min((r for r in rows if r['qualified']),key=lambda r:r['mean_change'],default=None),
             'best-nonzero':min(rows,key=lambda r:r['mean_change'])}
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'workbook':table_hash,
        'patches':sha256(OUTPUT/'features.json'),'ray_map':sha256(rays.OUTPUT/'maps.json'),'image_inputs':visual_digest,
        'strong_parent':provenance,'choices':choices,'trials':rows,'fold_density':fold_density,'dev_labels_in_selection':0})
    path=rays.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(path)!=read_json(rays.ruler.physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Frozen parent changed.')
    anchor=open_ledger(path,data)
    current=anchor.reshape(-1,2)
    h,held_out=forecasts(data,bank,ref,current,table,data.train,data.val)
    results={}
    for label,source,r in [('locked','volume',choices['locked']),('best-nonzero','volume',choices['best-nonzero']),
                           ('reverse-control','reversed',choices['best-nonzero']),('center-control','center',choices['best-nonzero'])]:
        output=current.copy()
        if r:
            output[:,1]=adjust(current[:,1],held_out,r['model'],r['route'],source,r['strength'])
        output=output.reshape(anchor.shape)
        ledger=OUTPUT/(label+'-predictions.csv')
        save_predictions(ledger,data,output,data.val)
        np.testing.assert_array_equal(output,open_ledger(ledger,data))
        results[label]={'metrics':metrics(data,output,data.val),'paired':paired(data,anchor,output),'sha256':sha256(ledger)}
    measured,_,_=recipe.workbook(data,data.val)
    true_density=(measured[:,2]/measured[:,0]).repeat(VIEWS)
    ingredient={}
    err_area=abs(np.exp(held_out['area'][1])-true_density).reshape(-1,VIEWS).mean(1)
    draw=np.random.default_rng(304).integers(len(data.val),size=(10000,len(data.val)))
    for k,(p,d) in held_out.items():
        err=abs(np.exp(d)-true_density).reshape(-1,VIEWS).mean(1)
        diff=err-err_area
        ingredient[k]={'kcal_per_gram_mae':float(err.mean()),'paired_vs_area_ci95':np.quantile(diff[draw].mean(1),[.025,.975]).tolist(),
                       'improved_foods_vs_area':int((diff<0).sum()),
                       'energy_mae_for_heads':abs(np.exp(p)-measured[:,2].repeat(VIEWS)[:,None]).mean(0).tolist()}
    atomic_json(OUTPUT/'results.json',{'lock_sha256':sha256(lock),'reference_sha256':sha256(path),'reference':metrics(data,anchor,data.val),
                'outputs':results,'density':ingredient,'historical_test_evaluations':0})
    print('Cell mixture',ingredient,{k:v['metrics']['selection_score'] for k,v in results.items()},flush=True)


if __name__=='__main__':
    run()
