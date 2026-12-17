"""Test patch appearance integrated over projected food area for whole single-photo amounts."""

from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import metafood3d_v2_cell_food_features as cells
from . import metafood3d_v2_projected_scale as ruler
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = cells.OUTPUT.parent / 'portionnet-patch-amount-v1'
ARMS = ('global', 'all-patches', 'food-mean', 'photo-area', 'scan-area',
        'photo-wrong-location', 'photo-uniform-area', 'wrong-location', 'uniform-area', 'size-only')
SOURCES = ('photo-area','scan-area')
ROUTES = ('absolute','residual','added-area')
STEPS = (.125,.375,.75)


def bin_overlap(length):
    """Return exact intersections of image pixels with each of sixteen equal-width bins."""
    edges = np.linspace(0.,length,17)
    pixels = np.arange(length)
    return (np.minimum(edges[1:,None],pixels+1)-np.maximum(edges[:-1,None],pixels)).clip(0.)


def appearance(data):
    ids, slots, signed = cells.land.signed_rows(data)
    receipt = read_json(cells.OUTPUT/'features.json')
    patch_file = cells.OUTPUT/'cell-descriptors.npz'
    if receipt['signed_slots']!=signed or receipt['sha256']!=sha256(patch_file):
        raise ValueError('DINO patch features have different evidence or frames.')
    images,outline,digest = ruler.physical.visible.visual.rgb_inputs(data)
    global_rgb = images[1][ids,slots].astype(float)
    masks, raw = [],data.rgb_cache()
    for frame in data.view_indices[ids,slots]:
        foreground = raw[frame].max(axis=-1)>2
        y,x = np.where(foreground)
        box = foreground[y.min():y.max()+1,x.min():x.max()+1]
        coverage = bin_overlap(box.shape[0]) @ box @ bin_overlap(box.shape[1]).T
        masks.append(coverage.ravel()/foreground.size)
    weights = np.stack(masks)
    area = weights.sum(1)
    np.testing.assert_allclose(np.log(area),outline[ids,slots,0],atol=1.e-5)
    maps = {}
    with np.load(patch_file) as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['slots'],slots)
        # The compressed patch archive is loaded only once.
        tokens = z['tokens']
        for start in range(0,len(tokens),48):
            sl = slice(start,start+48)
            x = tokens[sl].astype(float)
            def pool(w):
                return np.einsum('np,npd->nd',w,x)
            for k,v in {'all':x.mean(1),'area':pool(weights[sl]),'wrong':pool(weights[sl,::-1])}.items():
                maps.setdefault(k,[]).append(v)
    maps = {k:np.concatenate(v) for k,v in maps.items()}
    maps['mean'] = maps['area']/area[:,None]
    calibration = ruler.physical.pose.load(data)
    np.testing.assert_array_equal(calibration['ids'],ids)
    np.testing.assert_array_equal(calibration['slots'],slots)
    native,_ = ruler.scans(data,data.train)
    log_px_per_native_area = (2*np.log(224.)+outline[data.train,:,1:3].sum(2)-native[:,:,:2].sum(2))
    return (ids,slots,global_rgb,maps,area,log_px_per_native_area,calibration),{
        'rgb':digest,'patches':sha256(patch_file),'geometry':sha256(data.root/'geometry.npz'),
        'inferred_pose':sha256(ruler.physical.pose.OUTPUT/'probabilities.npz'),
        'min_max_area_fraction': [float(area.min()),float(area.max())]}


def centered_kernel(fit, held):
    mean = fit.mean(0)
    a,b = fit-mean,held-mean
    var = np.square(a).sum(1).mean().clip(1.e-10)
    return a @ a.T/var, b @ a.T/var


def forecasts(data,bank,fit,held,reference,current,seed):
    ids,slots,rgb,local,area,log_scale,pose = bank
    tr = np.flatnonzero(np.isin(ids,fit))
    q = np.flatnonzero(np.isin(ids,held))
    if np.intersect1d(fit,held).size or not np.isin(fit,data.train).all():
        raise ValueError('Unexpected training support.')
    n = len(data.train)*3
    prob = pose['dev'] if seed is None else pose[str(seed)][q]
    if seed is None:
        np.testing.assert_array_equal(q,np.arange(n,len(ids)))
    # Calibrate only on scans of training foods. Training image slots are known;
    # the incoming photo is scaled with the distribution inferred from that image.
    scale = np.median(log_scale[np.searchsorted(data.train,fit)],axis=0)
    correction = np.ones(len(ids))
    correction[tr] = np.exp(scale.mean()-scale[slots[tr]])
    correction[q] = np.exp(scale.mean()-prob@scale)
    absolute_cell_area = np.column_stack((local['area'],area))
    wrong = np.column_stack((local['wrong'],area))
    uniform = np.column_stack((local['all']*area[:,None],area))
    arms = {'all-patches':local['all'],'food-mean':local['mean'],'photo-area':absolute_cell_area,
            'scan-area':absolute_cell_area*correction[:,None],
            'photo-wrong-location':wrong,'photo-uniform-area':uniform,
            'wrong-location':wrong*correction[:,None],'uniform-area':uniform*correction[:,None],
            'size-only':(area*correction)[:,None]}
    global_gram = centered_kernel(rgb[tr],rgb[q])
    truth = data.targets[ids[tr]].astype(float)
    base = reference.reshape(-1,2)[tr]
    targets = np.column_stack((np.sqrt(truth),np.log(truth/base)))
    center = targets.mean(0)
    outputs = {}
    for arm in ARMS:
        if arm=='global':
            gram,cross = global_gram
        else:
            x = arms[arm]
            local_gram = centered_kernel(x[tr],x[q])
            gram,cross = ((a+b)*.5 for a,b in zip(global_gram,local_gram,strict=True))
        gram = gram.copy()
        gram.flat[::len(gram)+1] += .8
        beta = cho_solve(cho_factor(gram,check_finite=False), targets-center,check_finite=False)
        answer = center+cross@beta
        outputs[arm] = (np.square(answer[:,:2].clip(.3)),current*np.exp(answer[:,2:].clip(-1.2,1.2)))
    return q,outputs


def revise(parent,pred,arm,route,step):
    direct,residual = pred[arm]
    other = pred['food-mean'][0] if route=='added-area' else parent
    delta = np.log((residual if route=='residual' else direct)/other)
    return parent*np.exp(step*delta.clip(-.5,.5))


def run():
    data = Development.load(PREPARED)
    bank,evidence = appearance(data)
    ids=bank[0]
    ref,proof = ruler.physical.parent.training_reference(data)
    flat = ref.reshape(-1,2)
    truth = data.targets[ids[:len(flat)]]
    trials = {k:[] for k in product(SOURCES,ROUTES,STEPS,(0,1))}
    raw_scores = []
    for seed in (7,53):
        oof = {arm:(np.full_like(flat,np.nan),np.full_like(flat,np.nan)) for arm in ARMS}
        groups = []
        for fit,held in data.folds(seed):
            rows = np.flatnonzero(np.isin(ids[:len(flat)],held))
            q, estimates = forecasts(data,bank,fit,held,ref,flat[rows],seed)
            np.testing.assert_array_equal(rows,q)
            groups.append(rows)
            for arm,(a,b) in estimates.items():
                oof[arm][0][rows] = a
                oof[arm][1][rows] = b
        raw_scores.append({k:np.abs(v[0]-truth).mean(0).tolist() for k,v in oof.items()})
        for (arm,route,step,t),runs in trials.items():
            p = revise(flat,oof,arm,route,step)[:,t]
            change = np.abs(p-truth[:,t])-np.abs(flat[:,t]-truth[:,t])
            high = truth[:,t]>=np.quantile(data.targets[data.train,t],.75)
            runs.append({'mean':float(change.mean()),'folds':[float(change[q].mean()) for q in groups],
                         'high':float(change[high].mean()),'drop_best':float(np.sort(change.reshape(-1,3).mean(1))[1:].mean())})
    records = []
    for (arm,route,step,target),runs in trials.items():
        ok = all(s['mean']<0 and s['drop_best']<0 and s['high']<=0 and sum(v<0 for v in s['folds'])>=4 for s in runs)
        records.append({'arm':arm,'route':route,'step':step,'target':target,'runs':runs,'eligible':ok,
                        'mean':float(np.mean([s['mean'] for s in runs]))})
    rules = {mode:[min((v for v in records if v['target']==t and (v['eligible'] or mode=='nonzero')),
                        key=lambda s:s['mean'],default=None) for t in (0,1)] for mode in ('locked','nonzero')}
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source':sha256(__file__),'evidence':evidence,'reference':proof,
                      'standalone_cv_mae':raw_scores,'trials':records,'selection':rules,'held_labels_for_selection':0})
    file = ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(file)!=read_json(file.with_name('results.json'))['results']['locked']['ledger_sha256']:
        raise ValueError('Reference ledger changed.')
    anchor = open_ledger(file,data)
    base = anchor.reshape(-1,2)
    _, candidates = forecasts(data,bank,data.train,data.val,ref,base,None)
    results = {}
    for tag,ruleset in (rules|{'wrong-location':rules['nonzero'],'uniform-area':rules['nonzero']}).items():
        current = base.copy()
        for t,r in enumerate(ruleset):
            if r is not None:
                arm = r['arm']
                if tag in ('wrong-location','uniform-area'):
                    arm = ('photo-' if arm=='photo-area' else '')+tag
                current[:,t] = revise(base,candidates,arm,r['route'],r['step'])[:,t]
        p = current.reshape(anchor.shape)
        ledger = OUTPUT/(tag+'-predictions.csv')
        save_predictions(ledger,data,p,data.val)
        np.testing.assert_array_equal(open_ledger(ledger,data),p)
        change = np.abs(p-data.targets[data.val,None,:])-np.abs(anchor-data.targets[data.val,None,:])
        results[tag] = {'metrics':metrics(data,p,data.val),'paired':paired(data,anchor,p),
                        'high_error_change':[float(change[data.targets[data.val,t]>=np.quantile(data.targets[data.train,t],.75),:,t].mean()) for t in (0,1)],
                        'ledger':sha256(ledger)}
    standalone = {}
    mean = candidates['food-mean'][0].reshape(anchor.shape)
    losses = {}
    gold = data.targets[data.val,None,:]
    for arm in ARMS:
        absolute = candidates[arm][0].reshape(anchor.shape)
        losses[arm] = np.abs(absolute-gold).mean(1)
        delta = losses[arm]-np.abs(mean-gold).mean(1)
        standalone[arm] = {'metrics':metrics(data,absolute,data.val),'paired_vs_normalized':paired(data,mean,absolute),
                           'foods_improved_vs_mean':np.sum(delta< -1.e-7,axis=0).tolist(),
                           'mae_change_after_dropping_largest_gain':np.sort(delta,axis=0)[1:].mean(0).tolist()}
    labels = np.array([data.objects[i]['object_id'] for i in data.val])
    stored = OUTPUT/'standalone-by-photo.npz'
    np.savez_compressed(stored,object_ids=labels,views=np.arange(VIEWS),targets=gold,
                        **{k:v[0].reshape(anchor.shape) for k,v in candidates.items()})
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'reference':metrics(data,anchor,data.val),
                'reference_ledger':sha256(file),'standalone':standalone,'standalone_archive':sha256(stored),
                'updates':results,'historical_test_evaluations':0})
    print([(k,v['metrics']['selection_score']) for k,v in results.items()], flush=True)


if __name__=='__main__':
    run()
