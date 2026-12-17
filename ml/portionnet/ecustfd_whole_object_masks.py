"""Localize intact foods before assigning names or estimating amounts on real mixed dishes."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from . import ecustfd_mixed_inputs as source
from . import ecustfd_two_food_sum as study
from . import nutrition5k_sam2_foreground as sam
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv

OUTPUT = study.OUTPUT.parent/'ecustfd-whole-object-masks-v1'
GRID = study.GRID
RULES = ((.52,.62),(.62,.65),(.72,.70),(.80,.78))


def propose(image, predictor):
    h,w = image.shape[:2]
    predictor.set_image(image)
    positions = (np.arange(6)+.5)/6
    points = np.float32([[min(w-1,int(x*w)),min(h-1,int(y*h))] for y in positions for x in positions])
    unique = {}
    for pts in np.array_split(points, 3):
        masks, scores, _ = predictor.predict(pts[:,None,:],np.ones((len(pts),1),np.int32),multimask_output=True)
        for raw,quality in zip(masks.reshape(-1,h,w),scores.ravel()):
            if quality<.68:
                continue
            mask = cv2.resize(raw.astype('f4'),(GRID,GRID),interpolation=cv2.INTER_AREA).ravel()>.5
            if not 5<=mask.sum()<=.70*GRID**2:
                continue
            key = np.packbits(mask).tobytes().hex()
            unique[key] = max(float(quality),unique.get(key,0))
    return unique


def unpack(record):
    return [(np.unpackbits(np.frombuffer(bytes.fromhex(k),'u1'),count=GRID**2).astype(bool),v)
            for k,v in record.items()]


def bank(rows, pixels):
    path = OUTPUT/'rgb-proposals.json'
    names = [r['path'] for r in rows]
    checkpoint = sam.ASSETS/'sam2.1_hiera_tiny.pt'
    digest = sha256(checkpoint)
    assert read_json(sam.ASSETS/'sources.json')['checkpoint_sha256']==digest
    plan = {'names':names,'blobs':[source.release.git_hash(pixels[n]) for n in names],
            'checkpoint':digest,'grid':6,'quality':.68,'token_area':[5,.7],'mask_side':GRID}
    if path.is_file():
        data=read_json(path)
        assert data['plan']==plan
        return [unpack(d) for d in data['masks']]
    _,predictor = sam.dependencies()
    proposals=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i,name in enumerate(names):
            image = cv2.imdecode(np.frombuffer(pixels[name],'u1'),cv2.IMREAD_COLOR)[:,:,::-1].copy()
            proposals.append(propose(image,predictor))
            if (i+1)%40==0:
                print('SAM intact-object proposals',i+1,'/',len(names),flush=True)
    atomic_json(path,{'plan':plan,'masks':proposals})
    return [unpack(d) for d in proposals]


def candidates(proposals,score,names):
    foreground = score[:,2:].max(1)>score[:,:2].max(1)
    out=[]
    for mask,quality in proposals:
        purity=float(foreground[mask].mean())
        name=names[2+score[mask,2:].mean(0).argmax()]
        # Larger complete masks should be considered before small patches inside the same food.
        rank=quality*purity*np.sqrt(mask.sum())
        out.append((rank,purity,quality,mask,name))
    return sorted(out,key=lambda item:-item[0])


def choose(proposals,rule):
    minimum,overlap=rule
    keep=[]
    for rank,purity,quality,mask,name in proposals:
        if purity<minimum:
            continue
        if any((mask & accepted).sum()>overlap*min(mask.sum(),accepted.sum()) for _,accepted in keep):
            continue
        keep.append((name,mask))
    return keep


def eligible(rows,ids):
    return [i for i,r in enumerate(rows) if r['id'] in ids]


def train_rule(rows,fit,x,stats,masks):
    ids=sorted({rows[i]['id'] for i in fit})
    loss=[[] for _ in RULES]
    for part in np.array_split(np.random.default_rng(871).permutation(ids),3):
        held=set(part)
        tr=[i for i in fit if rows[i]['id'] not in held]
        model=study.fit_detector(stats,rows,tr)
        for i in fit:
            if rows[i]['id'] not in held or rows[i]['label'] not in model[0]:
                continue
            score=study.score_map(x[i],model)
            options=candidates(masks[i],score,model[0])
            for j,rule in enumerate(RULES):
                guesses=choose(options,rule)
                hits=any(n==rows[i]['label'] for n,_ in guesses)
                loss[j].append(1-2*int(hits)/(len(guesses)+1))
    errors=[float(np.mean(a)) for a in loss]
    return RULES[int(np.argmin(errors))],errors


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rows,held,pixels,_=source.load(fold_pool=True)
    n=len(rows)
    masks=bank(rows+held,pixels)
    feat=study.OUTPUT/'features'
    assert sha256(feat/'patches.npz')==read_json(feat/'features.json')['sha256']
    with np.load(feat/'patches.npz') as cache:
        np.testing.assert_array_equal(cache['paths'],[r['path'] for r in rows+held])
        x=study.unit(cache['patches'].astype('f4'))
        boxes=cache['boxes']
    stats=study.training_stats(x[:n],boxes[:n])
    previous=read_json(study.OUTPUT/'results.json')['setups']
    results={}
    for setup,meta in previous.items():
        records=[]
        locks=[]
        for fold in meta['protocols']:
            fit=eligible(rows,set(fold['fit_ids']))
            rule,loss=train_rule(rows,fit,x,stats,masks)
            model=study.fit_detector(stats,rows,fit)
            medians=model[-1]
            locks.append({'scenes':fold['scenes'],'selection_loss':loss,'rule':rule})
            for j,row in enumerate(held):
                if row['id'] not in fold['scenes']:
                    continue
                score=study.score_map(x[n+j],model)
                options=candidates(masks[n+j],score,model[0])
                found=choose(options,rule)
                fallback=not found
                if fallback:
                    label=study.regions(score,model[0],fold['rule'])[0][1]
                    labels=[label]
                else:
                    labels=[a for a,_ in found]
                expected=[o['label'] for o in row['items']]
                values=sum(medians[c] for c in labels)
                truth=np.array([[o['volume_ml'],o['mass_g']] for o in row['items']]).sum(0)
                records.append({'id':row['id'],'photo':row['path'],'view':row['angle'],'expected':'|'.join(expected),
                       'both_known':all(c in medians for c in expected),'detected':'|'.join(labels),
                       'correct_list':Counter(labels)==Counter(expected),'fallback':fallback,'count':len(labels),
                       'actual_ml':truth[0],'actual_g':truth[1],'intact-sum_ml':values[0],'intact-sum_g':values[1]})
        dest=OUTPUT/(setup+'-predictions.csv')
        save_csv(dest,records)
        summary=study.summarize(records,['intact-sum'])['intact-sum']
        results[setup]={'locks':locks,'ledger':sha256(dest),'count_correct':sum(r['count']==2 for r in records),
                   'both_named':sum(r['correct_list'] for r in records),'fallbacks':sum(r['fallback'] for r in records),
                   'result':summary}
        print(setup,summary['all'],results[setup]['count_correct'],results[setup]['both_named'],flush=True)
        atomic_json(OUTPUT/'results.json',{'source':sha256(__file__),'parent':sha256(study.OUTPUT/'results.json'),
                     'mask_cache':sha256(OUTPUT/'rgb-proposals.json'),'setups':results})


if __name__=='__main__':
    run()
