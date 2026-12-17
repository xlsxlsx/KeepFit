"""Measure a single food against the same coarse coin using one automatic SAM region."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from . import ecustfd_external_coin_size as old
from . import ecustfd_whole_object_masks as objects
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUT = Path('research/portionnet/ecustfd-food-outline-ruler-v1')
ext, ruler, parts = old.external, old.ruler, objects.study
ARMS = ('coarse', 'mask-box', 'mask-area', 'mask-axes')


def measurement(mask, width_height):
    """Lengths are in pixels. Project cell extents onto the fitted principal axes."""
    grid = objects.GRID
    iy, ix = np.nonzero(mask.reshape(grid, grid))
    step = np.asarray(width_height)/grid
    coords = (np.column_stack((ix, iy))+.5)*step
    extent = np.sort(np.ptp(coords, axis=0)+step)
    area = len(coords)*step.prod()
    centered = coords-coords.mean(0)
    _, directions = np.linalg.eigh(centered.T@centered)
    projection = centered@directions
    inside = np.quantile(projection, [.02,.98], axis=0)
    axes = np.sort(inside[1]-inside[0]+step@abs(directions))
    return [extent[0]**2*extent[1], area**1.5, axes[0]**2*axes[1]]


def evaluate(rows, x, samples, sizes, banks, statistics, masks, fit, test):
    order = np.r_[fit,test]
    fi = np.arange(len(fit))
    qi = np.arange(len(fit),len(order))
    detector = parts.fit_detector(statistics, rows, fit)
    rule, _ = objects.train_rule(rows, fit, x, statistics, masks)
    coarse = ruler.vision.detect(banks, fit, order)
    features = np.tile(old.shared.physical_measure(coarse,sizes[order]), (1,len(ARMS)))
    counts = []
    for j,i in enumerate(order):
        h = parts.score_map(x[i],detector)
        found = objects.choose(objects.candidates(masks[i],h,detector[0]),rule)
        counts.append(len(found))
        if len(found)==1:
            proxies = np.array(measurement(found[0][1],sizes[i]))
            diameter = ((coarse[j,1,2:]-coarse[j,1,:2])*sizes[i]).max()
            features[j,1:] = np.log(proxies*(25/diameter)**3/1000)
    results = [{'id':rows[i]['id'],'photo':rows[i]['path'],'regions':counts[j],
                'true_ml':samples[i,0],'true_g':samples[i,1]} for j,i in zip(qi,test)]
    for a,arm in enumerate(ARMS):
        p = np.exp(ruler.data.dataset.regress(features[:,a:a+1],fi,qi,np.log(samples[fit]),.6)
                   .clip(np.log(1.),np.log(3000.)))
        for j,r in enumerate(results):
            r[arm+'_ml'],r[arm+'_g'] = p[j]
    return results


def summary(rows):
    ids=np.array([r['id'] for r in rows])
    groups=sorted(set(ids))
    y=np.array([[r['true_ml'],r['true_g']] for r in rows])
    output={}
    draws=np.random.default_rng(51824).integers(len(groups),size=(20000,len(groups)))
    for arm in ARMS:
        pred=np.array([[r[arm+'_ml'],r[arm+'_g']] for r in rows])
        e=abs(pred-y)/y*100
        by_id=np.stack([e[ids==g].mean(0) for g in groups])
        if arm=='coarse':
            baseline=by_id
        d=baseline-by_id
        output[arm]={'mape_ml_g':by_id.mean(0).tolist(),'per_specimen':dict(zip(groups,by_id.tolist())),
                     'gain_ci95':np.quantile(d[draws].mean(1),[.025,.975],axis=0).T.tolist(),
                     'within20':(e<=20).sum(0).tolist()}
    return {'methods':output,'objects':len(groups),'photos':len(rows),'regions':dict(Counter(r['regions'] for r in rows))}


def run():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    known,held,pixels,_=ruler.data.load(fold_pool=True)
    paths,raw,boxes,sz=old.arrays(ruler.mixture.OUTPUT/'features')
    assert paths==[r['path'] for r in known+held]
    masks=ext.crop.mask_bank(objects.OUTPUT,known+held,pixels)[:len(known)]
    trusted=set(read_json(old.OUT/'protocol.json')['eligible_train'])
    train=[i for i,r in enumerate(known) if r['id'] in trusted]
    old_held=[i for i,r in enumerate(known) if r['id'] not in trusted]
    order=train+old_held
    rows=[known[i] for i in order]
    nr=len(train)
    fit=np.arange(nr)
    old_test=np.arange(nr,len(rows))
    train_raw=raw[train]
    local, gram, signal = ruler.vision.landmarks(train_raw, boxes[train])
    pos=local[0,:,-6:]
    statistics=parts.training_stats(parts.unit(train_raw),boxes[train])
    assert len(trusted)==94 and len({rows[i]['id'] for i in old_test})==40
    shapes=sz[order]
    masks=[masks[i] for i in order]
    patches=raw[order]
    amounts=np.array([[r['volume_ml'],r['mass_g']] for r in rows])
    lock=OUT/'protocol.json'
    atomic_json(lock,{'source':sha256(__file__),'train':sorted(trusted),'arms':ARMS,
        'control':'coarse food and coarse coin boxes; same volume readout, trained for each arm',
        'mask_source':sha256(objects.OUTPUT/'rgb-proposals.json'),'rule':'exactly one accepted SAM region uses mask. No region or multiple regions use original box proxy.',
        'descriptors':'axis aligned box; mask area to power 1.5; principal-axis 2-98 percentile spans plus projected one-cell width',
        'select':'minimum overall out-of-fold volume MAPE across the 94 specimens, starting with original in a tie',
        'camera':'no pose input, same rough automatic coin in all arms'})
    def banks(z):
        return np.concatenate([z,np.broadcast_to(pos,(len(z),*pos.shape))],axis=2),gram,signal
    native=banks(patches)
    x=parts.unit(patches)
    oof=[]
    for tr,va in ruler.folds(rows,fit):
        assert not {rows[i]['id'] for i in tr}&{rows[i]['id'] for i in va}
        oof.extend(evaluate(rows,x,amounts,shapes,native,statistics,masks,tr,va))
    train_stats=summary(oof)
    selected=min(ARMS,key=lambda m:train_stats['methods'][m]['mape_ml_g'][0])
    save_csv(OUT/'training-oof.csv',oof)
    atomic_json(OUT/'training-lock.json',{'protocol':sha256(lock),'training-oof':sha256(OUT/'training-oof.csv'),
                                         'selected':selected,'training':train_stats})
    print('Selected',selected, {k:v['mape_ml_g'][0] for k,v in train_stats['methods'].items()},flush=True)
    tested=evaluate(rows,x,amounts,shapes,native,statistics,masks,fit,old_test)
    fresh,p,s,dim=old.arrays(ext.OUT/'features')
    records=[r for r in read_json(ext.OUT/'protocol.json')['specimens'] if not r['training_collisions']]
    assert not ({r['id'] for r in records}&{r['id'] for r in known})
    indices=[fresh.index('original/'+r['path']) for r in records]
    cache=read_json(ext.OUT/'rgb-proposals.json')
    assert cache['plan']['names']==fresh
    for i,r in zip(indices,records,strict=True):
        decoded=cv2.imdecode(np.frombuffer((ext.IMAGES/r['path']).read_bytes(),'u1'),cv2.IMREAD_COLOR)
        success,encoded=cv2.imencode('.png',decoded,[cv2.IMWRITE_PNG_COMPRESSION,1])
        assert success and ext.release.git_hash(encoded.tobytes())==cache['plan']['blobs'][i]
    new_masks=[objects.unpack(cache['masks'][j]) for j in indices]
    all_p=np.concatenate([patches,p[indices]])
    new_test=np.arange(len(rows),len(rows)+len(records))
    fresh_rows=evaluate(rows+records,parts.unit(all_p),
            np.concatenate([amounts,[[r['volume_ml'],r['mass_g']] for r in records]]),
            np.concatenate([shapes,dim[indices]]),banks(all_p),statistics,masks+new_masks,fit,new_test)
    previous={r['id']:r for r in old.read_csv(old.OUT/'predictions.csv')}
    scores={}
    for name, subset in [('old40',tested),('new11',fresh_rows)]:
        target=OUT/(name+'-predictions.csv')
        save_csv(target,subset)
        scores[name]={**summary(subset),'ledger':sha256(target)}
    ref_file=OUT.parent/'ecustfd-coin-edge-refinement-v1'/'old-held.csv'
    control={r['photo']:float(r['raw_ml']) for r in old.read_csv(ref_file)}
    for r in tested:
        np.testing.assert_allclose(r['coarse_ml'],control[r['photo']],atol=.001,rtol=0)
    for r in fresh_rows:
        np.testing.assert_allclose(r['coarse_ml'],float(previous[r['id']]['all-type-ruler_ml']),atol=.001,rtol=0)
    atomic_json(OUT/'results.json',{'lock':sha256(OUT/'training-lock.json'),'selected':selected,'scores':scores})
    for cohort,s in scores.items():
        print(cohort,s['regions'],{k:(v['mape_ml_g'],v['gain_ci95'][0]) for k,v in s['methods'].items()},flush=True)


if __name__=='__main__':
    run()
