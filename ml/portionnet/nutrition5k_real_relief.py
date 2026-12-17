"""Recover a plate-relative height field from one RGB and check it against held sensor depths."""

from pathlib import Path
import numpy as np
from PIL import Image
import torch
from scipy.stats import spearmanr

from . import metafood3d_v2_moge_features as moge
from . import nutrition5k_real_mass_density as mass
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


plate = mass.plate
real = plate.real
OUTPUT = plate.OUTPUT.parent/'real-plate-relief-v1'
SIZE = (320,240)
NAMES = ('reference-availability','positive-mean','positive-q75','positive-q95','food-relief',
         'whole-relief','reference-depth','fraction-above-1pct','px-area-times-relief')


def measure(depth,plate_mask,food):
    valid = np.isfinite(depth)&(depth>0)
    ref = plate_mask&~food&valid
    if ref.sum()<60 or (valid&food).sum()<15:
        return np.zeros(len(NAMES))
    y,x = np.indices(depth.shape)
    design = np.stack((np.ones_like(x),x/depth.shape[1]-.5,y/depth.shape[0]-.5),axis=-1)
    z0 = np.median(depth[ref])
    positions = design[ref][::11]
    response = (z0/depth[ref])[::11]
    use = np.ones(len(response),bool)
    for _ in range(4):
        coef = np.linalg.lstsq(positions[use],response[use],rcond=None)[0]
        residual = abs(positions@coef-response)
        use = residual<=np.quantile(residual,.75)+1.e-8
    plane = z0/(design@coef).clip(.4,2.)
    relief = np.where(valid,(plane-depth)/z0,0.).clip(0.,.4)
    levels = relief[valid&food]
    cover = (valid&food).sum()/plate_mask.sum()
    mean = np.minimum(levels,np.quantile(levels,.985)).mean()
    return np.array([ref.sum()/plate_mask.sum(),mean,*np.quantile(levels,[.75,.95]),cover*mean,
                     relief[valid&plate_mask].mean(),z0,float((levels>.01).mean()),float((valid&food).mean()*mean)])


def masks(frame):
    p,f = plate.segment.extract(frame)
    def shrink(m):
        return np.asarray(Image.fromarray(m).resize(SIZE,Image.Resampling.NEAREST))
    return shrink(p),shrink(f)


@torch.inference_mode()
def extract(ids,paths,digests):
    output = OUTPUT/'photo-relief.npz'
    model = moge.load_model(moge.WEIGHT,moge.DEPENDENCIES,torch.device('cuda'))
    aligned,wrong = [],[]
    for start in range(0,len(ids),8):
        batch = [np.asarray(Image.open(paths[k]).convert('RGB')) for k in ids[start:start+8]]
        rois = [masks(img) for img in batch]
        rgb = np.stack([np.asarray(Image.fromarray(im).resize(SIZE,Image.Resampling.BILINEAR)) for im in batch])
        inp = torch.as_tensor(rgb,device='cuda').permute(0,3,1,2).float()/255
        result = model.infer(inp,num_tokens=700,apply_mask=False,use_fp16=True)
        depths = result['depth'].float().cpu().numpy()
        for depth,(p,f) in zip(depths,rois,strict=True):
            aligned.append(measure(depth,p,f))
            yy,xx = np.where(p)
            sy,sx = slice(yy.min(),yy.max()+1),slice(xx.min(),xx.max()+1)
            control = depth.copy()
            control[sy,sx] = depth[sy,sx][::-1,::-1]
            wrong.append(measure(control,p,f))
    arrays = {'relief':np.stack(aligned),'turned-depth':np.stack(wrong)}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('Invalid depth cues.')
    np.savez_compressed(output,ids=ids,names=NAMES,**arrays)
    atomic_json(OUTPUT/'features.json',{'file':sha256(output),'encoder':moge.WEIGHT_HASH,
                'code':sha256(__file__),'image_hashes':digests,'sensor_inputs':0})
    return arrays


def forecasts(old_features,geo,fit,q,y):
    def kernel(x):
        v = x[fit]
        center = v.mean(0)
        v = v-center
        scale = np.square(v).sum(1).mean().clip(1.e-9)
        return v@v.T/scale,(x[q]-center)@v.T/scale
    ref = [kernel(old_features[b]) for b in ('global','quantity','geometry')]
    base = tuple(np.mean([k[i] for k in ref],axis=0) for i in (0,1))
    outputs = {}
    for name,x in geo.items():
        # Normalize the columns on the current training fold only.
        physical = np.delete(x,6,axis=1)
        scale = np.maximum(np.std(physical[fit],axis=0),1.e-5)
        k,qk = kernel((physical/scale).clip(-50,50))
        for weight in (.0,.125,.375):
            op = np.linalg.solve((1-weight)*base[0]+weight*k+.1*np.eye(len(fit)),
                                 ((1-weight)*base[1]+weight*qk).T).T
            root = np.sqrt(y)
            p = (root.mean()+op@(root-root.mean())).clip(0.)**2
            outputs[name+'/'+str(weight)] = p
    return outputs


def run():
    protocol = read_json(real.OUTPUT/'training-lock.json')
    photos = sorted(protocol['image_hashes'])
    ids = {k:i for i,k in enumerate(photos)}
    paths,_,_,_,_ = real.cohorts()
    if any(sha256(paths[k])!=protocol['image_hashes'][k] for k in photos):
        raise ValueError('Image fingerprint changed.')
    OUTPUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    geo = extract(photos,paths,protocol['image_hashes'])
    with np.load(plate.OUTPUT/'features.npz') as z:
        np.testing.assert_array_equal(z['ids'],photos)
        old = {k:z[k].astype(float) for k in ('global','quantity','geometry')}
    tr = protocol['input_sets']['expanded']['train_ids']
    te = protocol['eval_ids']
    fit = np.array([ids[k] for k in tr])
    query = np.array([ids[k] for k in te])
    dates = np.array([real.frame_date(k) for k in tr])
    td = np.array([real.frame_date(k) for k in te])
    records,_ = real.food_records(set(tr))
    truth = mass.targets(tr,records)[:,2]
    oof = {}
    for d in np.unique(dates):
        train = dates!=d
        p = forecasts(old,geo,fit[train],fit[~train],truth[train])
        for k,v in p.items():
            oof.setdefault(k,np.full(len(tr),np.nan))[~train] = v
    score = {k:float(abs(v-truth).mean()) for k,v in oof.items()}
    keys = [k for k in score if k.startswith('relief/')]
    pick = min(keys,key=score.get)
    nonzero = min((k for k in keys if not k.endswith('/0.0')),key=score.get)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'features':sha256(OUTPUT/'photo-relief.npz'),'old_features':sha256(plate.OUTPUT/'features.npz'),
                'cv_mae':score,'selected':pick,'nonzero':nonzero,'training_days':len(set(dates))})
    out = forecasts(old,geo,fit,query,truth)
    records,_ = real.food_records(set(te))
    actual = mass.targets(te,records)[:,2]
    anchor = out['relief/0.0']
    outcomes = {}
    for k,p in out.items():
        delta = abs(p-actual)-abs(anchor-actual)
        outcomes[k] = {**real.score(p,actual),'paired_ci95':real.by_date_ci(delta,td)}
    dest = OUTPUT/'real-dish-kcal.csv'
    save_csv(dest,[{'dish_id':k,'date':td[i],'measured_kcal':actual[i],**{s:v[i] for s,v in out.items()}} for i,k in enumerate(te)])
    # Audit the monoscopic relief only AFTER all calorie predictions and choices are written.
    observed, estimated, mismatched = [],[],[]
    for dish in te:
        path = paths[dish].with_name('depth_raw.png')
        if path.is_file():
            rgb = np.asarray(Image.open(paths[dish]).convert('RGB'))
            actual_depth = np.array(Image.open(path).resize(SIZE,Image.Resampling.NEAREST)).astype(float)
            p,f = masks(rgb)
            observed.append(measure(actual_depth,p,f))
            estimated.append(geo['relief'][ids[dish]])
            mismatched.append(geo['turned-depth'][ids[dish]])
    sensor = {}
    for i in (1,3,4,5):
        a=np.asarray(observed)[:,i]
        sensor[NAMES[i]] = {'rgb_vs_sensor_rho':float(spearmanr(a,np.asarray(estimated)[:,i]).statistic),
                            'turned_vs_sensor_rho':float(spearmanr(a,np.asarray(mismatched)[:,i]).statistic)}
    atomic_json(OUTPUT/'results.json',{'training_lock':sha256(lock),'outputs':outcomes,'selected':pick,
                'photos_with_sensor_audit':len(observed),'sensor_check':sensor,'predictions':sha256(dest),
                'depth_as_inference_input':False,'ground_truth_volume_available':False})
    print(pick,outcomes[pick],sensor,flush=True)


if __name__=='__main__':
    run()
