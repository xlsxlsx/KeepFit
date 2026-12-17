"""Learn whole-plate calories from one RGB, preserving the amount of space different foods occupy."""

import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from . import metafood3d_v2_landmark_pairs as land
from . import nutrition5k_auto_foreground as segment
from . import nutrition5k_real_total_by_food as real
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUTPUT = real.OUTPUT.parent/'real-plate-area-energy-v1'
BRANCHES = ('global','food-mean','quantity','rotated','geometry','all-patches')
PANELS = {'global':('global',), 'food-mean':('food-mean',), 'quantity':('quantity','geometry'),
          'plate-plus-food':('global','food-mean'), 'plate-plus-quantity':('global','quantity','geometry'),
          'wrong-location':('global','rotated','geometry'), 'whole-grid':('global','all-patches'),
          'area-only':('geometry',)}


@torch.inference_mode()
def extract(ids,paths,digests):
    cached = OUTPUT/'features.npz'
    receipt = OUTPUT/'feature-source.json'
    if cached.exists() and receipt.exists():
        evidence = read_json(receipt)
        if (evidence['sha256']==sha256(cached) and evidence['hashes']==digests and
                evidence['source_sha256']==sha256(__file__)):
            with np.load(cached) as archive:
                np.testing.assert_array_equal(archive['ids'],ids)
                return {k:archive[k].astype(float) for k in BRANCHES}
    sys.path.append(str(Path('.cache/official-moge2/deps').resolve()))
    if sha256(land.weights.CHECKPOINT)!=land.dino.HF_SHA:
        raise ValueError('Visual encoder weights changed.')
    device = torch.device('cuda')
    net = land.dino.load_model(land.weights.CHECKPOINT, land.weights.SOURCE,device,torch.bfloat16)
    mu = torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    sd = torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    arrays = {key:[] for key in BRANCHES}
    for start in range(0,len(ids),8):
        images, masks, geo = [],[],[]
        for dish in ids[start:start+8]:
            frame = np.asarray(Image.open(paths[dish]).convert('RGB'))
            plate,food = segment.extract(frame)
            y,x = np.where(plate)
            # Use the same physical coordinate frame for all patches within this photograph.
            box = (x.min(),y.min(),x.max()+1,y.max()+1)
            background = np.where(plate[:,:,None],frame,0).astype(np.uint8)
            crop = Image.fromarray(background).crop(box).resize((224,224),Image.Resampling.BILINEAR)
            images.append(np.asarray(crop))
            mask = Image.fromarray(food.astype('f4')).crop(box).resize((16,16),Image.Resampling.BOX)
            masks.append(np.asarray(mask))
            cover = float(food.sum()/plate.sum())
            geo.append([cover,cover**1.5,plate.mean(),food.mean(),float((x.max()-x.min()+1)/(y.max()-y.min()+1))])
        batch = torch.as_tensor(np.stack(images),device=device).permute(0,3,1,2)
        feats = net.forward_features(((batch.float()/255-mu)/sd).bfloat16())
        tokens = F.normalize(feats['x_norm_patchtokens'].float(),dim=-1)
        mask = torch.as_tensor(np.stack(masks),device=device).reshape(len(batch),-1,1)
        fields = {'global':feats['x_norm_clstoken'].float(),'all-patches':tokens.mean(1),
                  'food-mean':(tokens*mask).sum(1)/mask.sum(1).clamp(min=.01),
                  'quantity':(tokens*mask).mean(1),'rotated':(tokens*torch.flip(mask,[1])).mean(1)}
        for key,v in fields.items():
            arrays[key].append(v.cpu().numpy())
        arrays['geometry'].append(np.array(geo))
    arrays = {k:np.concatenate(v).astype('f4') for k,v in arrays.items()}
    np.savez_compressed(cached,ids=ids,**arrays)
    atomic_json(receipt,{'sha256':sha256(cached),'source_sha256':sha256(__file__),'mask_code':sha256(segment.__file__),
                        'encoder':land.dino.HF_SHA,'hashes':digests})
    return {k:v.astype(float) for k,v in arrays.items()}


def suggest(features,fit,q,truth):
    kernels = {}
    for key,values in features.items():
        x = values[fit]
        center = x.mean(0)
        # Preserve the magnitude of the area-weighted descriptors, including a near-empty plate.
        x = x-center
        scale = np.square(x).sum(1).mean().clip(1.e-9)
        kernels[key] = (x@x.T/scale, (values[q]-center)@x.T/scale)
    forecasts = {}
    for panel,branches in PANELS.items():
        K = np.mean([kernels[b][0] for b in branches],axis=0)
        Q = np.mean([kernels[b][1] for b in branches],axis=0)
        for ridge in (.1,.5,2.):
            op = np.linalg.solve(K+ridge*np.eye(len(fit)),Q.T).T
            for form in ('raw','root'):
                target = truth if form=='raw' else np.sqrt(truth)
                pred = (target.mean()+op@(target-target.mean())).clip(0.)
                forecasts[f'{panel}/{form}/{ridge}'] = pred if form=='raw' else np.square(pred)
    return forecasts


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    previous = real.OUTPUT/'training-lock.json'
    reference = real.OUTPUT/'real-dish-kcal.csv'
    if sha256(previous)!=read_json(real.OUTPUT/'results.json')['lock'] or sha256(reference)!=read_json(real.OUTPUT/'results.json')['csv_sha256']:
        raise ValueError('Original date-isolated benchmark changed.')
    protocol = read_json(previous)
    paths,pools,_,_,_ = real.cohorts()
    ids = sorted(protocol['image_hashes'])
    digests = {k:sha256(paths[k]) for k in ids}
    if digests!=protocol['image_hashes']:
        raise ValueError('Expected RGBs changed.')
    features = extract(ids, paths, digests)
    positions = {k:i for i,k in enumerate(ids)}
    test_ids = protocol['eval_ids']
    test = np.array([positions[k] for k in test_ids])
    fit_ids = protocol['input_sets']['expanded']['train_ids']
    fit = np.array([positions[k] for k in fit_ids])
    dates = np.array([real.frame_date(k) for k in fit_ids])
    d = np.array([real.frame_date(k) for k in test_ids])
    if set(dates)&set(d):
        raise ValueError('Time overlap between training and evaluation.')
    items,excluded = real.food_records(set(fit_ids))
    assert not excluded
    truth = np.array([items[k][0] for k in fit_ids])
    oof = {}
    for day in np.unique(dates):
        a = dates!=day
        rows = np.flatnonzero(~a)
        pred = suggest(features,fit[a],fit[~a],truth[a])
        for key,v in pred.items():
            oof.setdefault(key,np.full(len(fit),np.nan))[rows] = v
    cross = {key:real.score(v,truth) for key,v in oof.items()}
    def select(keys):
        return min(keys,key=lambda k:cross[k]['mae_kcal'])
    choices = {name:select(k for k in oof if k.startswith(name+'/')) for name in PANELS}
    choices['selected'] = select(k for k in oof if not k.startswith('wrong-location/'))
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'training_mae':cross,'choices':choices,'source':sha256(__file__),'old_protocol':sha256(previous),
                'features':sha256(OUTPUT/'features.npz'),'training_dishes':len(fit),'train_dates':len(set(dates))})
    forecasts = suggest(features,fit,test,truth)
    labels,excluded = real.food_records(set(test_ids))
    assert not excluded
    y = np.array([labels[k][0] for k in test_ids])
    with reference.open(encoding='utf-8',newline='') as stream:
        old = {r['dish_id']:float(r['expanded_selected']) for r in csv.DictReader(stream)}
    p0 = np.array([old[k] for k in test_ids])
    use = {tag:forecasts[key] for tag,key in choices.items()}
    use['previous'] = p0
    use['equal-blend'] = .5*(p0+use['selected'])
    groups = {'all':np.ones(len(y),bool),'external':np.array([bool(pools[k].intersection(real.EXTERNAL)) for k in test_ids]),
              'small-kcal':y<=np.quantile(truth,.25),'large-kcal':y>=np.quantile(truth,.75)}
    results = {}
    for group,g in groups.items():
        methods = {}
        for method,p in use.items():
            change = abs(p[g]-y[g])-abs(p0[g]-y[g])
            methods[method] = {**real.score(p[g],y[g]),'change_kcal':float(change.mean()),
                               'paired_ci95_kcal':real.by_date_ci(change,d[g])}
        results[group] = {'dishes':int(g.sum()),'dates':len(set(d[g])),'methods':methods}
    dest = OUTPUT/'real-dish-kcal.csv'
    save_csv(dest,[{'dish_id':k,'date':d[i],'measured_kcal':float(y[i]),'food_fraction':float(features['geometry'][test[i],0]),
                    **{key:float(pred[i]) for key,pred in use.items()}} for i,k in enumerate(test_ids)])
    atomic_json(OUTPUT/'results.json',{'training_lock':sha256(lock),'photos':len(test_ids),'outcomes':results,
                'rows_sha256':sha256(dest),'train_energy_quartiles':np.quantile(truth,[.25,.75]).tolist(),
                'inputs':'single overhead RGB, no held classes, multiple images, depth or weights at inference'})
    print(choices['selected'],results['all']['methods']['selected'],flush=True)


if __name__=='__main__':
    run()
