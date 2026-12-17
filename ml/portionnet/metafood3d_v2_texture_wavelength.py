"""Measure surface wavelengths in pixels and as fractions of the food's width."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.linalg import cho_factor, cho_solve

from . import metafood3d_v2_triposr_readout as prior
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-texture-wavelength-v1')
TILE = 48
WINDOW = np.outer(np.hanning(TILE), np.hanning(TILE)).astype(np.float32)
RADIUS = np.hypot(np.fft.fftfreq(TILE)[:, None], np.fft.rfftfreq(TILE)[None])
BINS = np.digitize(RADIUS, (1/24, 1/15, 1/10, 1/7, 1/4.8, 1/3.25, 1/2.1))
YZ, XZ = np.mgrid[-1:1:complex(TILE), -1:1:complex(TILE)].astype(np.float32)
MODES = ('ordinary', 'pixels', 'relative', 'both', 'swapped')
ADJUSTMENTS = ('pixels', 'relative', 'both', 'relative-when-distinct', 'both-when-distinct')


def resized(source, length):
    return source.resize(tuple(max(1, round(d*length/max(source.size))) for d in source.size), Image.Resampling.LANCZOS)


def spectrum(crop):
    # Foreground is taken from the composited RGB itself, at both resolutions.
    x = np.asarray(crop, dtype=np.float32)
    mask = x > 2.
    pad = TILE // 2
    x = np.pad(x, pad)
    mask = np.pad(mask, pad)
    height, width = crop.height, crop.width
    grids = [np.rint(np.linspace(0, d-1, min(13, 1+d//10))).astype(int) for d in (height,width)]
    coords = [(y, z) for y in grids[0] for z in grids[1]]
    integral = np.pad(mask.cumsum(0).cumsum(1), ((1,0),(1,0)))
    density = np.array([integral[y+TILE,z+TILE]-integral[y,z+TILE]-integral[y+TILE,z]+integral[y,z] for y,z in coords])
    chosen = np.flatnonzero(density >= max(.95*TILE**2, density.max()-.05*TILE**2))
    if len(chosen) < 3:
        chosen = np.argsort(-density, kind='stable')[:3]
    if len(chosen) > 20:
        chosen = chosen[np.rint(np.linspace(0, len(chosen)-1, 20)).astype(int)]
    masks = np.array([mask[y:y+TILE,z:z+TILE] for y,z in (coords[i] for i in chosen)])
    patches = np.array([x[y:y+TILE,z:z+TILE] for y,z in (coords[i] for i in chosen)])
    w = WINDOW * masks
    # Remove uniform light and the local lighting slope before measuring grain size.
    positions = np.stack((np.ones_like(XZ), XZ, YZ), axis=-1).reshape(TILE**2,3)
    weighted = w.reshape(len(w),-1,1)*positions
    betas = np.linalg.solve(positions.T @ weighted + np.eye(3)*.001,
                            weighted.transpose(0,2,1) @ patches.reshape(len(w),-1,1))
    signal = w * (patches - (positions @ betas).reshape(patches.shape))
    power = np.abs(np.fft.rfft2(signal))**2
    power[...,1:-1] *= 2.
    bands = np.stack([power[:, BINS==i].sum(1) for i in range(1,7)],axis=-1)
    shares = (bands+1.)/(bands+1.).sum(1,keepdims=True)
    summaries = np.r_[np.median(np.log(shares), 0), np.quantile(np.log(shares),.75,axis=0)-np.quantile(np.log(shares),.25,axis=0),
                      np.log1p(np.median(bands.sum(1)/np.square(w).sum((1,2)).clip(1.)/TILE**2))]
    return summaries.astype(np.float32)


def features():
    data = Development.load(PREPARED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    meta = read_json(data.root/'dataset.json')
    with np.load(prior.ensemble.folder('gallery')/'training-oof.npz') as saved:
        np.testing.assert_array_equal(saved['ids'], data.train)
        rows = np.r_[(data.train[:,None]*VIEWS+saved['slots']).ravel(), (data.val[:,None]*VIEWS+np.arange(VIEWS)).ravel()]
    if len(np.unique(rows)) != len(rows):
        raise ValueError('Repeated input rows.')
    source = Path(meta['archive'])
    if (source.stat().st_size, source.stat().st_mtime_ns) != (meta['archive_size'], meta['archive_mtime_ns']):
        raise ValueError('Native archive no longer matches the manifest.')
    spec, zoom = [], []
    zoom_indices = set(range(0, len(data.train)*3, 12))
    with ZipFile(source) as archive, ThreadPoolExecutor(max_workers=4) as pool:
        def compute(pair):
            index, row = pair
            food, slot = divmod(int(row),VIEWS)
            member = data.objects[food]['views'][slot]
            if f'{archive.getinfo(member).CRC:08x}' != data.objects[food]['view_crc32'][slot]:
                raise ValueError('Original photo differs.')
            with Image.open(BytesIO(archive.read(member))) as raw:
                if raw.mode != 'RGBA':
                    raise ValueError('Expected original transparent RGBA food.')
                # Equivalent to displaying the source against a black background.
                gray = Image.new('L', raw.size, 0)
                gray.paste(raw.convert('L'), mask=raw.getchannel('A'))
            bbox = gray.point(lambda v: 255 if v>2 else 0).getbbox()
            crop = gray.crop(bbox)
            values = np.stack((spectrum(crop), spectrum(resized(crop,288))))
            if index not in zoom_indices:
                return values, None
            smaller = resized(crop, max(1, round(.7*max(crop.size))))
            return values, np.stack((spectrum(smaller), spectrum(resized(smaller,288))))
        for i,(f,z) in enumerate(pool.map(compute, enumerate(rows), buffersize=24)):
            spec.append(f)
            if z is not None:
                zoom.append(z)
            if (i+1)%400==0:
                print('Native RGB spectra',i+1,'/',len(rows),flush=True)
    result = OUTPUT/'spectra.npz'
    np.savez_compressed(result, rows=rows, spectra=np.stack(spec), zoom=np.stack(zoom), zoom_indices=sorted(zoom_indices))
    atomic_json(OUTPUT/'features.json',{'sha256':sha256(result),'dataset':data.fingerprint,
                                        'source_sha256':sha256(__file__), 'native_rows':len(rows),
                                        'historical_test_evaluations':0})


def inputs(data):
    file = OUTPUT/'spectra.npz'
    meta = read_json(OUTPUT/'features.json')
    if sha256(file)!=meta['sha256'] or meta['dataset']!=data.fingerprint:
        raise ValueError('Feature identity mismatch.')
    with np.load(file) as archive:
        rows = archive['rows']
        spec = archive['spectra']
        i = archive['zoom_indices']
        z = archive['zoom']
    rgb,outline,digest = prior.visible.visual.rgb_inputs(data)
    depth,depth_info = prior.visible.visual.checked_moge(prior.visible.DENSE,data,prior.visible.WEIGHT_SHA256)
    foods,slots = rows//VIEWS,rows%VIEWS
    np.testing.assert_array_equal(foods, np.r_[np.repeat(data.train,3),np.repeat(data.val,VIEWS)])
    # Relative change in the six energy-band shares after digital resizing.
    width = np.abs(np.exp(z[:,:,:6])-np.exp(spec[i,:,:6])).mean(axis=(0,2))
    return foods,(rgb[0][foods,slots],outline[foods,slots],depth[foods,slots],spec[:,0],spec[:,1]), {
        'spectra_sha256':meta['sha256'],'image_sha256':digest,'depth_sha256':depth_info['features_sha256'],
        'zoom_mean_absolute_band_share_change':width.tolist(),'zoom_training_photos':len(i)}


def estimate(data, food, blocks, fit_ids, query_ids):
    if np.intersect1d(fit_ids,query_ids).size or not np.isin(fit_ids,data.train).all():
        raise ValueError('Fitting requires disjoint specimen groups.')
    fit, query = [np.flatnonzero(np.isin(food,x)) for x in (fit_ids,query_ids)]
    appearance = prior.visible.kernel(blocks[0][fit], blocks[0][query])
    outline,depth,pixels,relative = [prior.standardized_kernel(x,fit,query) for x in blocks[1:]]
    base = tuple(a+.4*b+.42*c for a,b,c in zip(appearance,outline,depth,strict=True))
    order = prior.visible.shuffled_group_rows(data,food[fit])
    if not np.array_equal(data.classes[food[fit][order]],data.classes[food[fit]]):
        raise ValueError('Wrong-food controls must retain the class.')
    combined = tuple(.5*(p+r) for p,r in zip(pixels,relative,strict=True))
    swapped = (combined[0][np.ix_(order,order)],combined[1][:,order])
    y = np.log(data.targets[food[fit],0].astype(np.float64))
    result = {}
    for name, additive in zip(MODES, ((0.,0.),pixels,relative,combined,swapped), strict=True):
        train = (base[0]+.4*additive[0]).astype(np.float64)
        train.flat[::len(train)+1] += 1.35
        coeff = cho_solve(cho_factor(train,check_finite=False), y-y.mean(),check_finite=False)
        result[name] = np.exp((y.mean()+(base[1]+.4*additive[1])@coeff).clip(-3.,9.2))
    # One prominent wavelength and measurable contrast make a stronger candidate ruler.
    shares = np.exp(blocks[-1][:,:6])
    distinct = shares.max(1)/shares.sum(1).clip(1.e-6) * blocks[-1][:,-1].clip(0.)
    use = distinct[query] >= np.median(distinct[fit])
    for name in ('relative','both'):
        result[name+'-when-distinct'] = np.where(use,result[name],result['ordinary'])
    return query,result


def study(stage):
    data = Development.load(PREPARED)
    foods,features,proof = inputs(data)
    base, parent_proof = prior.training_base(data)
    contract = {'dataset':data.fingerprint,'inputs':proof,'parent':parent_proof,'source_sha256':sha256(__file__)}
    lock = OUTPUT/'training-lock.json'
    if stage=='train':
        truth = data.targets[foods[:len(base)],0]
        scores = {(mode,w):[] for mode in ADJUSTMENTS for w in (.125,.375,.75,1.)}
        matched = []
        for seed in prior.SEEDS:
            oof = {m:np.full(len(base),np.nan) for m in (*MODES,*ADJUSTMENTS)}
            folds = []
            for fit, query in data.folds(seed):
                h, result = estimate(data,foods,features,fit,query)
                folds.append(h)
                for name,pred in result.items():
                    oof[name][h] = pred
            if not all(np.isfinite(v).all() for v in oof.values()):
                raise ValueError('Incomplete held predictions.')
            matched.append({k:float(abs(v-truth).mean()) for k,v in oof.items()})
            for (name,weight), table in scores.items():
                pred = prior.visible.visual.transfer(base,oof['ordinary'],oof[name],weight)
                d = abs(pred-truth)-abs(base-truth)
                table.append({'folds':[float(d[h].mean()) for h in folds], 'large':float(d[truth>=np.quantile(truth,.75)].mean()),
                              'mean':float(d.mean()), 'seed':seed})
        trials = []
        for (name,w), table in scores.items():
            passed = all(row['mean']<0 and row['large']<=0 and sum(v<0 for v in row['folds'])>=4 for row in table)
            trials.append({'mode':name,'weight':w,'allowed':passed,'delta':float(np.mean([r['mean'] for r in table])), 'splits':table})
        trials.sort(key=lambda r:r['delta'])
        decisions = {'locked':next((r for r in trials if r['allowed']),None),'training-best':trials[0]}
        atomic_json(lock,{**contract,'matched':matched,'trials':trials,'decisions':decisions,'development_rows_scored':0})
        print('Training rule',decisions,flush=True)
        return
    lock_data = read_json(lock)
    if any(lock_data[k]!=v for k,v in contract.items()):
        raise ValueError('Training decisions or inputs changed.')
    original = prior.latest.OUTPUT/'locked-predictions.csv'
    if sha256(original)!=read_json(prior.latest.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Strong reference changed.')
    ref = open_ledger(original,data)
    h,values = estimate(data,foods,features,data.train,data.val)
    truth = data.targets[foods[h],0]
    readouts = {k:float(abs(v-truth).mean()) for k,v in values.items()}
    raw = {k:np.stack((v.reshape(ref.shape[:2]),ref[...,1]),axis=-1) for k,v in values.items()}
    intervals = {k:paired(data,raw['ordinary'],v)['volume_mae_ml'] for k,v in raw.items()}
    final = {}
    for key,rule in lock_data['decisions'].items():
        pred = ref.copy()
        if rule is not None:
            pred[...,0] = prior.visible.visual.transfer(ref[...,0],raw['ordinary'][...,0],raw[rule['mode']][...,0],rule['weight'])
        path = OUTPUT/(key+'-predictions.csv')
        save_predictions(path,data,pred,data.val)
        np.testing.assert_array_equal(pred,open_ledger(path,data))
        final[key] = {'metrics':metrics(data,pred,data.val),'paired':paired(data,ref,pred),'sha256':sha256(path)}
    atomic_json(OUTPUT/'results.json',{'lock_sha256':sha256(lock),'matched_volume_ml':readouts,
                                       'matched_vs_ordinary':intervals,'reference':metrics(data,ref,data.val),
                                       'fixed_development':final,'historical_test_evaluations':0})
    print(readouts, {k:(v['metrics']['selection_score'],v['paired']) for k,v in final.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('features','train','evaluate'))
    step = parser.parse_args().stage
    if step=='features':
        features()
    else:
        study(step)
