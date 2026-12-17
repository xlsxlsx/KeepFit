"""Transport frozen coin geometry from the 94-item gallery to genuinely unseen single foods."""

from collections import Counter
import csv
from pathlib import Path

import numpy as np

from . import ecustfd_two_food_ruler as ruler
from . import ecustfd_unseen_food_ruler as shared
from . import ecustfd_unseen_single_cards as external
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUT = Path('research/portionnet/ecustfd-external-coin-size-v1')
ARMS = ('parent','outline','same-type-ruler','all-type-ruler','similar-shape','annotated-same-type','annotated-all-type','annotated-similar-shape')


def arrays(folder):
    file = folder/'patches.npz'
    assert sha256(file) == read_json(folder/'features.json')['sha256']
    with np.load(file) as z:
        return z['paths'].tolist(), z['patches'].astype('f4'), z['boxes'], z['sizes']


def read_csv(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def review(rows, cohort):
    selected = [r for r in rows if cohort=='all-clean' or (r['class_in_old_gallery'] == (cohort=='familiar'))]
    y = np.array([[r['true_ml'], r['true_g']] for r in selected])
    result = {}
    for arm in ARMS:
        p = np.array([[r[arm+'_ml'],r[arm+'_g']] for r in selected])
        err = np.abs(p-y)
        result[arm] = {'mape_ml_g':(100*err/y).mean(0).tolist(),'mae_ml_g':err.mean(0).tolist(),
                       'within20':(err/y<=.2).sum(0).tolist()}
    return {'n':len(y),'scores':result}


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    parent_dir = external.OUT
    parent_score = read_json(parent_dir/'results.json')
    assert parent_score['ledger'] == sha256(parent_dir/'predictions.csv')
    assert parent_score['protocol'] == sha256(parent_dir/'protocol.json')
    old_ruler = read_json(ruler.OUTPUT/'results.json')
    frozen = old_ruler['setups']['global-exclusion']['selection'][0]
    weight = {k:np.array(v) for k,v in frozen['choices'].items()}
    old = ruler.mixture.OUTPUT
    train, held, _, _ = ruler.data.load(fold_pool=True)
    source = read_json(old/'results.json')['setups']['global-exclusion']['protocols'][0]
    oldids = set(source['fit_ids'])
    assert len(oldids) == frozen['training_objects'] == 94
    fit = np.array([i for i,r in enumerate(train) if r['id'] in oldids])
    assert oldids == set(read_json(external.orth.single.OUT/'results.json')['training_ids'])
    atomic_json(OUT/'protocol.json',{
        'source':sha256(__file__),'parent':parent_score['ledger'],'frozen_ruler':sha256(ruler.OUTPUT/'results.json'),
        'common_regression':sha256(shared.__file__),'eligible_train':sorted(oldids),
        'global':'previous log(short axis squared times long axis) regression on all 94 training foods; no food-name input',
        'class_rule':'previous class-specific two-axis correction and locked coefficients applied to automatically predicted class',
        'geometric_control':'per predicted training class, median log ratio of ml or g to the coin-normalized short-axis squared times long-axis proxy; exponent of one, unclipped',
        'scoring':'all collision-free original photos; pre-existing class assignment used for subgroup scores only; no fitting or model choice on new foods'})
    paths, patches, boxes, sizes = arrays(old/'features')
    assert paths == [r['path'] for r in train+held]
    fresh_paths, fresh_patches, _, fresh_sizes = arrays(parent_dir/'features')
    parent = [r for r in read_csv(parent_dir/'predictions.csv') if r['condition']=='original' and r['clean']=='True']
    assert len(parent)==11 and len({r['id'] for r in parent})==11
    ix = [fresh_paths.index(r['path']) for r in parent]
    assert not (oldids & {r['id'] for r in parent})
    pixels, gram, signal = ruler.vision.landmarks(patches[fit], boxes[fit])
    loc = np.broadcast_to(pixels[0,:,-6:], (len(ix),pixels.shape[1],6))
    bank = (np.concatenate([pixels,np.concatenate([fresh_patches[ix],loc],axis=2)]), gram, signal)
    f, q = np.arange(len(fit)), np.arange(len(fit),len(fit)+len(ix))
    auto = ruler.vision.detect(bank,f,np.r_[f,q])
    pixelsizes = np.concatenate([sizes[fit],fresh_sizes[ix]])
    train_rows = [train[i] for i in fit]
    classes = np.array([r['label'] for r in train_rows])
    amounts = np.array([[r['volume_ml'],r['mass_g']] for r in train_rows])
    centers = {k:ruler.centers(train,fit,k) for k in ruler.CHANNELS}
    names = [r['raw_labels'] for r in parent]
    assert all('|' not in n and n in set(classes) for n in names)

    def forecast(measured, manual=False):
        z = shared.physical_measure(measured,pixelsizes)
        common = np.exp(ruler.data.dataset.regress(z,f,q,np.log(amounts),.6).clip(np.log(1),np.log(3000)))
        dx = np.log(amounts) - z[f]
        ids = np.array([r['id'] for r in train_rows])
        ratios = {name:np.median([dx[ids==i].mean(0) for i in set(ids[classes==name])],axis=0)
                  for name in set(classes)}
        shape = np.exp(z[q] + np.stack([ratios[n] for n in names]))
        control = []
        for j,k in enumerate(q):
            mode = 'measured-coin' if manual else 'detected-coin'
            food, coin = measured[k]*np.tile(pixelsizes[k],2)
            med, delta = ruler.response(centers[mode],names[j],food,pixelsizes[k],coin,mode)
            control.append(med*np.exp(weight[mode]*delta))
        return common,np.array(control),shape

    # All four deployable methods finish before the held photo annotations are opened.
    common, category, shape = forecast(auto)
    outline = []
    for name,k in zip(names,q,strict=True):
        food,coin=auto[k]*np.tile(pixelsizes[k],2)
        med,delta=ruler.response(centers['outline'],name,food,pixelsizes[k],coin,'outline')
        outline.append(med*np.exp(weight['outline']*delta))
    predicted={'parent':np.array([[float(r['four_ml']),float(r['four_g'])] for r in parent]),
               'outline':np.array(outline),'same-type-ruler':category,'all-type-ruler':common,'similar-shape':shape}
    protocol = read_json(parent_dir/'protocol.json')
    choices = {r['id']:r for r in protocol['specimens']}
    release=external.release
    _, members = release.author_release(release.AUDIT)
    true_boxes=[]
    for row,k in zip(parent,q,strict=True):
        src=choices[row['id']]
        blob=(external.IMAGES/src['xml']).read_bytes()
        assert release.git_hash(blob)==members[src['xml']]['sha']
        w,h,items=release.boxes(blob)
        np.testing.assert_array_equal(pixelsizes[k],[w,h])
        food=[b for b in items if b['name'] not in release.COINS]
        coin=[b for b in items if b['name'] in release.COINS]
        assert len(food)==len(coin)==1 and food[0]['name']==row['label']
        true_boxes.append(np.array([food[0]['bbox_xyxy'],coin[0]['bbox_xyxy']])/np.tile([w,h],2))
    true_boxes=np.stack(true_boxes)
    gc,gs,gm=forecast(np.concatenate([boxes[fit],true_boxes]),True)
    predicted.update({'annotated-same-type':gs,'annotated-all-type':gc,'annotated-similar-shape':gm})
    overlap=ruler.vision.iou(auto[q],true_boxes)
    rows=[]
    for j,row in enumerate(parent):
        src=choices[row['id']]
        assert not src['training_collisions']
        evidence=[r for r in train_rows if r['label']==src['label']]
        assert not any(r['volume_ml']==src['volume_ml'] or r['mass_g']==src['mass_g'] for r in evidence)
        dims=np.tile(pixelsizes[q[j]],2)
        r={'id':src['id'],'photo':src['path'],'true_name':src['label'],'class_in_old_gallery':bool(evidence),
           'predicted_class':names[j],'true_ml':src['volume_ml'],'true_g':src['mass_g'],
           'auto_coin_diameter_px':ruler.diameter(auto[q[j],1]*dims),'true_coin_diameter_px':ruler.diameter(true_boxes[j,1]*dims),
           'food_iou':overlap[j,0],'coin_iou':overlap[j,1]}
        for arm, preds in predicted.items():
            r[arm+'_ml'],r[arm+'_g']=preds[j]
        rows.append(r)
    file=OUT/'predictions.csv'
    save_csv(file,rows)
    metrics={g:review(rows,g) for g in ('all-clean','familiar','unfamiliar')}
    base=np.array(metrics['all-clean']['scores']['parent']['mape_ml_g'])
    np.testing.assert_allclose(base,parent_score['scores']['no-collision/original']['four']['mape_ml_g'])
    y=np.array([r['true_ml'] for r in rows])
    p=np.array([r['parent_ml'] for r in rows])
    draws=np.random.default_rng(51245).integers(len(y),size=(30000,len(y)))
    effects={}
    for arm in ARMS[1:]:
        v=np.array([r[arm+'_ml'] for r in rows])
        gain=100*(abs(p-y)-abs(v-y))/y
        effects[arm]={'gain_pp':float(gain.mean()),'paired_ci95_pp':np.quantile(gain[draws].mean(1),[.025,.975]).tolist(),
                      'wins_ties_losses':[(gain>1e-7).sum().item(),(abs(gain)<=1e-7).sum().item(),(gain< -1e-7).sum().item()]}
    atomic_json(OUT/'results.json',{'protocol':sha256(OUT/'protocol.json'),'ledger':sha256(file),'metrics':metrics,
                'effects':effects,'detected_iou50_food_coin':(overlap>=.5).sum(0).tolist(),
                'training_by_class':dict(Counter({r['id']:r['label'] for r in train_rows}.values())),
                'old_weights':frozen['choices']})
    print({k:{a:round(score['mape_ml_g'][0],2) for a,score in v['scores'].items()} for k,v in metrics.items()})
    for r in rows:
        print(r['id'],r['true_ml'],*[round(r[a+'_ml'],1) for a in ARMS])


if __name__=='__main__':
    run()
