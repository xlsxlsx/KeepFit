"""Fit one-photo central and edge thickness from the camera-registered training scans."""

from itertools import product

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull
from PIL import Image,ImageDraw
import torch
from torch.nn import functional as F

from . import metafood3d_v2_projected_scale as ruler
from . import metafood3d_v2_registered_ray_maps as maps
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics,save_predictions


OUTPUT=maps.OUTPUT
ARMS=('flat','outline','local-rgb','wrong-training-view')
STEPS=(.125,.25,.5,1.)


def hull_depths(mask):
    y,x=np.nonzero(mask>.35)
    pts=np.column_stack((x,y))
    support=np.array(mask,copy=True)
    if len(pts)>3 and np.linalg.matrix_rank(pts-pts.mean(0))==2:
        polygon=pts[ConvexHull(pts).vertices]
        image=Image.new('L',(maps.GRID,maps.GRID))
        ImageDraw.Draw(image).polygon([tuple(map(int,k)) for k in polygon],fill=1)
        support=np.maximum(mask,np.asarray(image))
    dist=distance_transform_edt(np.pad(support>.4,1))[1:-1,1:-1]/maps.GRID
    return np.stack((support,dist))


def design(photo,shape):
    n,v,_,g,_=photo.shape
    mask=photo[:,:,0]
    derived=np.stack([hull_depths(row) for row in mask.reshape(-1,g,g)]).reshape(n*v,2,g,g)
    def gpu(x):
        return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    support,dist=gpu(derived).unbind(1)
    shot=gpu(photo).reshape(n*v,4,g,g)
    mask=shot[:,0]
    gray=shot[:,1:].mean(1)
    weighted=lambda c:(c*mask).sum((-1,-2),keepdim=True)/mask.sum((-1,-2),keepdim=True).clamp_min(.01)
    luminance=(gray-weighted(gray)).clamp(-.7,.7)
    chroma=shot[:,1:].amax(1)-shot[:,1:].amin(1)
    valid=F.avg_pool2d(mask[:,None],3,stride=1,padding=1)[:,0].clamp_min(.01)
    local=F.avg_pool2d((gray*mask)[:,None],3,stride=1,padding=1)[:,0]/valid
    coords=(torch.arange(g,device='cuda')+.5)/g*2-1
    y,x=torch.meshgrid(coords,coords,indexing='ij')
    asp=gpu(shape[:,:,2]-shape[:,:,1]).reshape(-1,1,1).clamp(-2.,2.)
    size=(gpu(shape[:,:,0]).reshape(-1,1,1)+2).clamp(-2.,2.)
    fill=mask.mean((-2,-1),keepdim=True)
    dx,dy=(1-x*x).clamp_min(0.),(1-y*y).clamp_min(0.)
    common=[support,mask,support-mask,dist,torch.sqrt(dist),support*dx,support*dy,support*dx*dy,
            dist*dist,support*x,support*y,support*x*y,dist*x,dist*y,dist*asp,dist*abs(asp),
            support*asp,dist*size,support*size,dist*fill,support*fill,(support-mask)*dist]
    color=[mask*luminance,mask*luminance**2,dist*luminance,mask*(gray-local),dist*(gray-local),
           mask*chroma,dist*chroma,mask*weighted(gray),dist*weighted(gray),mask*weighted(chroma),
           mask*(shot[:,1]-shot[:,3]),dist*(shot[:,1]-shot[:,3]),mask*(gray-local).abs()]
    return torch.stack(common+color,-1).reshape(n,v,g*g,-1),len(common)


def checked(which,data):
    path=OUTPUT/(which+'-maps.npz')
    receipt=read_json(OUTPUT/'maps.json')
    if sha256(path)!=receipt['files'][which] or receipt['dataset']!=data.fingerprint:
        raise ValueError('Registered geometry map receipt differs.')
    return np.load(path,allow_pickle=False)


def statistics(data,photos,targets,shapes):
    stats=[]
    for i in range(0,len(data.train),12):
        ids=data.train[i:i+12]
        x,common=design(photos[i:i+12],shapes[ids])
        n=len(ids)
        y=torch.as_tensor(targets[i:i+12],device='cuda',dtype=torch.float32).permute(0,1,3,4,2).reshape(n,VIEWS,-1,2)
        shifts=torch.cat((y,torch.roll(y,-5,1)),dim=-1).reshape(n,-1,4)
        a=x.reshape(n,-1,x.shape[-1])
        stats.append(((a.transpose(1,2)@a).cpu().numpy(),(a.transpose(1,2)@shifts).cpu().numpy()))
    return np.concatenate([x[0] for x in stats]),np.concatenate([x[1] for x in stats]),common


def coefficients(stats,fit):
    gram,xy,ncommon=stats
    matrix=gram[fit].sum(0,dtype=np.float64)
    rhs=xy[fit].sum(0,dtype=np.float64)
    coeff={}
    for name,width in zip(ARMS,(1,ncommon,len(matrix),len(matrix)),strict=True):
        a=matrix[:width,:width].copy()
        a.flat[::width+1]+=.0008*matrix[0,0]
        y=rhs[:width,2:] if name=='wrong-training-view' else rhs[:width,:2]
        coeff[name]=np.linalg.solve(a,y).astype('f')
    return coeff


def apply(data,stats,fit,photo,shape,slots):
    betas=coefficients(stats,np.searchsorted(data.train,fit))
    predicted={m:[] for m in ARMS}
    for i in range(0,len(photo),12):
        x,_=design(photo[i:i+12],shape[i:i+12])
        at=torch.as_tensor(slots[i:i+12],device='cuda')
        x=x[torch.arange(len(x),device='cuda')[:,None],at]
        for name,beta in betas.items():
            b=torch.as_tensor(beta,device='cuda')
            y=(x[...,:len(beta)]@b).clamp(0.,1.45)
            predicted[name].append(y.cpu().numpy())
    return {k:np.concatenate(v).reshape(-1,maps.GRID,maps.GRID,2) for k,v in predicted.items()}


def hull_changes(physical,fields):
    baseline=3*physical['native_diameter']+physical['shape']
    fixed_box=2*physical['native_diameter']+physical['thickness']
    return {k:(fixed_box+np.log(v[:,:,:,1].mean((1,2)).clip(.02))-baseline).clip(-.5,.5)
            for k,v in fields.items()}


def run():
    torch.set_num_threads(2)
    data=Development.load(PREPARED)
    pose=ruler.physical.pose.load(data)
    ids,slots=pose['ids'],pose['slots']
    rgb,shape,digest=ruler.physical.visible.visual.rgb_inputs(data)
    depth,stamp=ruler.physical.visible.visual.checked_moge(ruler.physical.visible.DENSE,data,ruler.physical.visible.WEIGHT_SHA256)
    assets=rgb[0],shape,depth,ids,slots,ruler.scans(data,data.train)
    with checked('train',data) as z:
        np.testing.assert_array_equal(z['ids'],data.train)
        photos,targets=z['photos'],z['targets']
    stats=statistics(data,photos,targets,shape)
    train,upstream=ruler.physical.parent.training_reference(data)
    base=train.reshape(-1,2)
    truth=data.targets[ids[:len(base)]]
    train_slots=slots[:len(base)].reshape(-1,3)
    trials={key:[] for key in product(ARMS[1:3],STEPS,(0,1))}
    for seed in ruler.physical.pose.SEEDS:
        deltas={k:np.full(len(base),np.nan) for k in ARMS}
        folds=[]
        for fit,held in data.folds(seed):
            ix=np.flatnonzero(np.isin(ids[:len(base)],held))
            h,_,physical=ruler.forecast(data,assets,fit,held,pose[str(seed)][ix])
            np.testing.assert_array_equal(ix,h)
            ordered=np.sort(held)
            which=np.searchsorted(data.train,ordered)
            profile=apply(data,stats,fit,photos[which],shape[ordered],train_slots[which])
            folds.append(ix)
            for k,v in hull_changes(physical,profile).items():
                deltas[k][ix]=v
        for (mode,step,t),runs in trials.items():
            pred=base[:,t]*np.exp(step*deltas[mode])
            delta=abs(pred-truth[:,t])-abs(base[:,t]-truth[:,t])
            runs.append({'mean':float(delta.mean()),'folds':[float(delta[h].mean()) for h in folds],
                         'large':float(delta[truth[:,t]>=np.quantile(truth[:,t],.75)].mean())})
    options=[]
    for (name,s,t),runs in trials.items():
        ok=all(r['mean']<0 and r['large']<=0 and sum(v<0 for v in r['folds'])>=4 for r in runs)
        options.append({'method':name,'step':s,'endpoint':t,'qualified':ok,'mean':float(np.mean([r['mean'] for r in runs])),'runs':runs})
    choices={}
    for tag in ('locked','best-nonzero'):
        choices[tag]=[min((r for r in options if r['endpoint']==t and (r['qualified'] or tag=='best-nonzero')),
                          key=lambda r:r['mean'],default=None) for t in (0,1)]
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'code_sha256':sha256(__file__),'map_receipt':sha256(OUTPUT/'maps.json'),
                      'upstream':upstream,'rgb':digest,'depth':stamp['features_sha256'],'choices':choices,'trials':options,
                      'development_labels_in_choice':0,'historical_test_evaluations':0})
    with checked('dev',data) as z:
        np.testing.assert_array_equal(z['ids'],data.val)
        held_photos=z['photos']
    h,standalone,physical=ruler.forecast(data,assets,data.train,data.val,pose['dev'])
    profile=apply(data,stats,data.train,held_photos,shape[data.val],np.tile(np.arange(VIEWS),(len(data.val),1)))
    output=OUTPUT/'single-photo-profiles.npz'
    np.savez_compressed(output,ids=data.val,depth_scan_units=np.exp(physical['thickness']).reshape(-1,VIEWS),
                        relative_span=profile['local-rgb'][...,0].reshape(len(data.val),VIEWS,maps.GRID,maps.GRID).astype('f2'))
    delta=hull_changes(physical,profile)
    path=ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(path)!=read_json(ruler.physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Reference predictions changed.')
    anchor=open_ledger(path,data)
    results={}
    for label,rules in choices.items():
        pred=anchor.reshape(-1,2).copy()
        for t,r in enumerate(rules):
            if r:
                pred[:,t]*=np.exp(r['step']*delta[r['method']])
        pred=pred.reshape(anchor.shape)
        file=OUTPUT/(label+'-predictions.csv')
        save_predictions(file,data,pred,data.val)
        np.testing.assert_array_equal(pred,open_ledger(file,data))
        results[label]={'metrics':metrics(data,pred,data.val),'paired':paired(data,anchor,pred),'sha256':sha256(file)}
    with checked('dev',data) as z:
        real=z['targets'][:,:,0].astype('f').reshape(-1,maps.GRID,maps.GRID)
        integral=z['integrals']
    support=real>0
    axis=(np.arange(maps.GRID)+.5)/maps.GRID*2-1
    radial=np.maximum(abs(axis[:,None]),abs(axis[None,:]))
    valid={'all':support,'center':support&(radial<.5),'edge':support&(radial>=.75)}
    def region_error(value,mask):
        totals=(abs(value-real)*mask).sum((1,2))/mask.sum((1,2)).clip(1)
        return 100*totals.reshape(len(data.val),VIEWS).mean(1)
    scores={}
    source_hull=np.repeat(ruler.scans(data,data.val)[1],VIEWS)
    for name,field in profile.items():
        regional={key:float(region_error(field[...,0],mask).mean()) for key,mask in valid.items()}
        estimate=2*physical['native_diameter']+physical['thickness']+np.log(field[...,1].mean((1,2)).clip(.02))
        quantity=np.exp((estimate[:,None]+physical['fill']).clip(-2,10)).reshape(anchor.shape)
        scores[name]={'local_span_mae_pp':regional,'shell_volume_median_relative_error_pct':float(100*np.median(abs(np.expm1(estimate-source_hull)))),
                      'geometric_model':metrics(data,quantity,data.val)}
    relative=region_error(profile['local-rgb'][...,0],support)-region_error(profile['flat'][...,0],support)
    draws=np.random.default_rng(91).integers(len(data.val),size=(10000,len(data.val)))
    atomic_json(OUTPUT/'results.json',{'lock_sha256':sha256(lock),'predicted_profiles_sha256':sha256(output),
        'methods':scores,'outputs':results,'scalar_geometry':metrics(data,standalone['full'].reshape(anchor.shape),data.val),
        'relative_vs_flat_pp':{'mean':float(relative.mean()),'ci95':np.quantile(relative[draws].mean(1),[.025,.975]).tolist()},
        'target_integral_median_relative_error_pct':float(100*np.median(abs(integral-1))),
        'historical_test_evaluations':0,'images':len(h)})
    print('Ray thickness maps', scores,{k:v['metrics']['selection_score'] for k,v in results.items()},flush=True)


if __name__=='__main__':
    run()
