"""Recognize each previously detected whole food after re-encoding its native RGB crop."""

import csv
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from . import ecustfd_mixed_inputs as source
from . import ecustfd_mixed_recaptures as repeat
from . import ecustfd_two_food_sum as parts
from . import ecustfd_whole_object_masks as objects
from . import metafood3d_v2_landmark_pairs as encoder
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUTPUT=parts.OUTPUT.parent/'ecustfd-intact-crop-recognition-v1'
GRID=parts.GRID
ARMS=['baseline','masked','context','crop-blend','guarded']


def packed(i,mask):
    return f'{i}:{np.packbits(mask).tobytes().hex()}'


def load_features(folder,rows):
    path=folder/'features'/'patches.npz'
    assert sha256(path)==read_json(path.with_name('features.json'))['sha256']
    with np.load(path) as cache:
        np.testing.assert_array_equal(cache['paths'],[r['path'] for r in rows])
        return parts.unit(cache['patches'].astype('f4')),cache['boxes']


def mask_bank(folder,rows,pixels):
    data=read_json(folder/'rgb-proposals.json')
    np.testing.assert_array_equal(data['plan']['names'],[r['path'] for r in rows])
    assert data['plan']['blobs']==[source.release.git_hash(pixels[r['path']]) for r in rows]
    return [objects.unpack(d) for d in data['masks']]


def training_mask(box,bank):
    inside=(abs(parts.radii(box)).max(1)<=1)
    def coverage(record):
        mask,quality=record
        ys,xs=np.where(mask.reshape(GRID,GRID))
        enclosing=np.zeros((GRID,GRID),bool)
        enclosing[ys.min():ys.max()+1,xs.min():xs.max()+1]=True
        m=enclosing.ravel()
        overlap=(m&inside).sum()/max(1,(m|inside).sum())
        return overlap,quality
    if bank:
        best=max(bank,key=coverage)
        if coverage(best)[0]>=.35:
            return best[0]
    return inside if inside.any() else parts.core(box)


def prepare():
    train,first,pixels,_=source.load(fold_pool=True)
    again,more,_=repeat.extra(first)
    pixels.update(more)
    rows=train+first+again
    n=len(train)
    a,boxes=load_features(parts.OUTPUT,train+first)
    b,_=load_features(repeat.OUTPUT,again)
    x=np.concatenate([a,b])
    stats=parts.training_stats(x[:n],boxes[:n])
    bank=mask_bank(objects.OUTPUT,train+first,pixels)+mask_bank(repeat.OUTPUT,again,pixels)
    training=[training_mask(boxes[i,0],bank[i]) for i in range(n)]
    keys={packed(i,mask):(i,mask) for i,mask in enumerate(training)}
    setups={}
    base=read_json(parts.OUTPUT/'results.json')['setups']
    for setup,parent in read_json(objects.OUTPUT/'results.json')['setups'].items():
        expected={}
        for directory in [objects.OUTPUT,repeat.OUTPUT]:
            with (directory/(setup+'-predictions.csv')).open(encoding='utf8',newline='') as f:
                expected.update({r['photo']:r for r in csv.DictReader(f)})
        folds=[]
        for fold,rule in zip(base[setup]['protocols'],parent['locks'],strict=True):
            fit=objects.eligible(train,set(fold['fit_ids']))
            full=parts.fit_detector(stats,train,fit)
            slots=[]
            for j in range(n,len(rows)):
                row=rows[j]
                if row['id'] not in fold['scenes']:
                    continue
                score=parts.score_map(x[j],full)
                found=objects.choose(objects.candidates(bank[j],score,full[0]),rule['rule'])
                if not found:
                    # Keep the original fallback label unchanged: no segmented food is available for re-encoding.
                    label=parts.regions(score,full[0],fold['rule'])[0][1]
                    items=[(label,None)]
                else:
                    items=[]
                    for label,mask in found:
                        k=packed(j,mask)
                        keys[k]=(j,mask)
                        items.append((label,k))
                old=expected[row['path']]
                old_labels=old.get('detected',old.get('intact_labels'))
                assert '|'.join(c for c,_ in items)==old_labels
                np.testing.assert_allclose(sum(full[-1][c] for c,_ in items),[float(old['intact-sum_ml']),float(old['intact-sum_g'])])
                slots.append((j,items))
            folds.append((fit,slots,full))
        setups[setup]=folds
    return rows,n,len(first),pixels,x,stats,training,keys,setups


def crop(image,mask,context):
    h,w=image.shape[:2]
    cover=cv2.resize(mask.reshape(GRID,GRID).astype('u1'),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
    ys,xs=np.where(cover)
    left,right,top,bottom=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    side=max(2,int(np.ceil(max(right-left,bottom-top)*(1.25 if context else 1.12))))
    cx=(left+right)//2
    cy=(top+bottom)//2
    x0,y0=cx-side//2,cy-side//2
    a,b=max(0,x0),max(0,y0)
    c,d=min(w,x0+side),min(h,y0+side)
    canvas=np.full((side,side,3),128,'u1')
    foreground=cover[b:d,a:c]
    region=canvas[b-y0:d-y0,a-x0:c-x0]
    if context:
        region[:]=image[b:d,a:c]
    else:
        region[foreground]=image[b:d,a:c][foreground]
    weight=np.zeros((side,side),'f4')
    weight[b-y0:d-y0,a-x0:c-x0]=foreground
    return cv2.resize(canvas,(224,224),interpolation=cv2.INTER_AREA),cv2.resize(weight,(16,16),interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def encode(keys,rows,pixels):
    file=OUTPUT/'crop-features.npz'
    meta=OUTPUT/'crop-features.json'
    names=list(keys)
    if file.is_file() and meta.is_file() and read_json(meta)['source']==sha256(__file__):
        assert sha256(file)==read_json(meta)['sha256']
        with np.load(file) as z:
            np.testing.assert_array_equal(z['keys'],names)
            return z['features'].astype('f4')
    sys.path.append(str(Path('.cache/official-moge2/deps').resolve()))
    assert sha256(encoder.weights.CHECKPOINT)==encoder.dino.HF_SHA
    net=encoder.dino.load_model(encoder.weights.CHECKPOINT,encoder.weights.SOURCE,torch.device('cuda'),torch.bfloat16)
    mu=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    out=[]
    for start in range(0,len(keys),10):
        images,weights=[],[]
        for key in names[start:start+10]:
            j,mask=keys[key]
            image=cv2.imdecode(np.frombuffer(pixels[rows[j]['path']],'u1'),cv2.IMREAD_COLOR)[:,:,::-1]
            for context in (False,True):
                frame,weight=crop(image,mask,context)
                images.append(frame)
                weights.append(weight.ravel())
        x=torch.as_tensor(np.stack(images),device='cuda').permute(0,3,1,2)
        h=net.forward_features(((x.float()/255-mu)/sd).bfloat16())
        w=torch.from_numpy(np.stack(weights)).to('cuda')
        patches=(h['x_norm_patchtokens'].float()*w[:,:,None]).sum(1)/w.sum(1,keepdim=True).clamp_min(1.e-6)
        blocks=[torch.nn.functional.normalize(rep.float(),dim=1) for rep in (h['x_norm_clstoken'],patches)]
        out.append((torch.cat(blocks,dim=1)/np.sqrt(2)).cpu().numpy().reshape(-1,2,2048))
    features=np.concatenate(out).astype('f2')
    np.savez_compressed(file,keys=names,features=features)
    atomic_json(meta,{'source':sha256(__file__),'sha256':sha256(file),'encoder':encoder.dino.HF_SHA})
    return features.astype('f4')


def vote(all_sim,rows,fit,queries):
    ids=sorted({rows[i]['id'] for i in fit})
    labels={r['id']:r['label'] for r in (rows[i] for i in fit)}
    # Give each physical object one vote, even if both its top and side photographs are present.
    similarities=all_sim[queries]
    by_object=np.stack([similarities[:,:,[i for i in fit if rows[i]['id']==key]].max(2) for key in ids],axis=2)
    cats=sorted(set(labels.values()))
    scores=np.stack([np.sort(by_object[:,:,[j for j,k in enumerate(ids) if labels[k]==c]],axis=2)[:,:,-2:].mean(2)
                     for c in cats],axis=2)
    return np.array(cats),scores


def named(cats,scores,old):
    blend=scores.mean(1)
    baseline=np.array(old)
    confidence=np.sort(blend,axis=1)
    confident=confidence[:,-1]-confidence[:,-2]>=.035
    best=cats[blend.argmax(1)]
    return {'baseline':baseline,'masked':cats[scores[:,0].argmax(1)],'context':cats[scores[:,1].argmax(1)],
            'crop-blend':best,'guarded':np.where(confident,best,baseline)}


def select(sim,rows,fit,training,x,stats):
    ids=sorted({rows[i]['id'] for i in fit})
    errors={a:{} for a in ARMS}
    for val in np.array_split(np.random.default_rng(423).permutation(ids),4):
        held=set(val)
        f=[i for i in fit if rows[i]['id'] not in held]
        q=[i for i in fit if rows[i]['id'] in held]
        model=parts.fit_detector(stats,rows,f)
        old=[model[0][2+parts.score_map(x[i],model)[training[i],2:].mean(0).argmax()] for i in q]
        cats,v=vote(sim,rows,f,q)
        for name,labels in named(cats,v,old).items():
            for i,label in zip(q,labels,strict=True):
                errors[name].setdefault(rows[i]['id'],[]).append(label!=rows[i]['label'])
    losses={a:float(np.mean([np.mean(z) for z in v.values()])) for a,v in errors.items()}
    # Predefined tie break: prefer the blend that sees both backgrounds, then a guarded change, then the old head.
    order=['crop-blend','guarded','baseline','masked','context']
    choice=min(order,key=lambda a:losses[a])
    return choice,losses


def run():
    from .ecustfd_crop_score import summarize
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rows,n,first,pixels,x,stats,training,keys,setups=prepare()
    print('Frozen segment keys',len(keys),flush=True)
    features=encode(keys,rows,pixels)
    sim=np.stack([features[:,mode]@features[:n,mode].T for mode in (0,1)],axis=1)
    index={k:j for j,k in enumerate(keys)}
    assert [index[packed(i,m)] for i,m in enumerate(training)]==list(range(n))
    locks={}
    for setup,folds in setups.items():
        locks[setup]=[]
        for fit,slots,_ in folds:
            choice,loss=select(sim,rows,fit,training,x,stats)
            locks[setup].append({'choice':choice,'loss':loss,'ids':sorted({rows[i]['id'] for i in fit}),
                                 'scenes':sorted({rows[j]['id'] for j,_ in slots})})
    lock=OUTPUT/'selection-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'crop_embeddings':sha256(OUTPUT/'crop-features.npz'),
        'parent_masks':sha256(objects.OUTPUT/'results.json'),'new_views':sha256(repeat.OUTPUT/'results.json'),
        'selection':'4 folds of training physical objects, equal weight per object, selected on crop label error',
        'segmentation_and_portion_priors':'unchanged from locked baseline','choices':locks})
    results={}
    for setup,folds in setups.items():
        records=[]
        for (fit,slots,model),locked in zip(folds,locks[setup],strict=True):
            for j,items in slots:
                row=rows[j]
                old=[c for c,_ in items]
                by_arm={a:list(old) for a in ARMS}
                valid=[t for t,(_,k) in enumerate(items) if k is not None]
                if valid:
                    q=[index[items[t][1]] for t in valid]
                    cats,v=vote(sim,rows,fit,q)
                    for arm,labels in named(cats,v,[old[t] for t in valid]).items():
                        for t,label in zip(valid,labels,strict=True):
                            by_arm[arm][t]=str(label)
                by_arm['selected']=by_arm[locked['choice']]
                expected=[v['label'] for v in row['items']]
                y=np.sum([[v['volume_ml'],v['mass_g']] for v in row['items']],axis=0)
                out={'id':row['id'],'photo':row['path'],'cohort':'first' if j<n+first else 'repeat','view':row['angle'],
                      'expected':'|'.join(expected),'both_known':all(k in model[-1] for k in expected),
                      'actual_ml':y[0],'actual_g':y[1]}
                for arm,labels in by_arm.items():
                    assert len(labels)==len(old)
                    estimate=sum(model[-1][k] for k in labels)
                    out.update({arm+'_labels':'|'.join(labels),arm+'_ml':estimate[0],arm+'_g':estimate[1]})
                records.append(out)
        file=OUTPUT/(setup+'-predictions.csv')
        save_csv(file,records)
        results[setup]={'ledger':sha256(file),'summary':summarize(records,ARMS+['selected'])}
        atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'setups':results})
        print(setup,Counter(v['choice'] for v in locks[setup]),flush=True)


if __name__=='__main__':
    run()
