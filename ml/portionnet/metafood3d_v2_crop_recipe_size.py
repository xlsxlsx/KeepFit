"""Choose a recipe from scale-removed crops and an amount from the view-matched native footprint."""

import numpy as np
from pathlib import Path
import sys

from PIL import Image
import torch

from . import metafood3d_v2_landmark_pairs as land
from . import metafood3d_v2_count_same_recipe as count
from .common import atomic_json,read_json,sha256

model=count.model
large=count.large
OUT=large.OUTPUT.parent/'portionnet-crop-recipe-size-v1'
HEADS=('full','black','gray','ensemble')
SIZES=('median','average-angle','matched-angle','wrong-angle')
STEPS=(.125,.375)


@torch.inference_mode()
def gray_features(data,ids,slots):
    file=OUT/'gray-crops.npz'
    if file.is_file():
        assert sha256(file)==read_json(OUT/'features.json')['sha256']
        with np.load(file) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['slots'],slots)
            return z['cls'].astype('f4')
    sys.path.append(str(Path('.cache/official-moge2/deps').resolve()))
    assert sha256(land.weights.CHECKPOINT)==land.dino.HF_SHA
    net=land.dino.load_model(land.weights.CHECKPOINT,land.weights.SOURCE,torch.device('cuda'),torch.bfloat16)
    rgb=data.rgb_cache()
    means=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    out=[]
    for start in range(0,len(ids),24):
        samples=[]
        for i,j in zip(ids[start:start+24],slots[start:start+24]):
            im=np.array(rgb[data.view_indices[i,j]])
            mask=im.max(-1)>2
            yy,xx=np.nonzero(mask)
            length=int(np.ceil(1.08*max(np.ptp(xx)+1,np.ptp(yy)+1)))
            x=int((xx.max()+xx.min()+1-length)//2)
            y=int((yy.max()+yy.min()+1-length)//2)
            im[~mask]=127
            canvas=Image.new('RGB',(length,length),(127,127,127))
            canvas.paste(Image.fromarray(im),(-x,-y))
            samples.append(np.asarray(canvas.resize((224,224),Image.Resampling.BILINEAR)))
        t=torch.from_numpy(np.stack(samples)).to('cuda').permute(0,3,1,2).float()/255
        state=net.forward_features(((t-means)/sd).bfloat16())
        out.append(torch.nn.functional.normalize(state['x_norm_clstoken'].float(),dim=-1).half().cpu().numpy())
        if start%600==0: print('Gray RGB crops',start,len(ids),flush=True)
    cls=np.concatenate(out)
    np.savez_compressed(file,ids=ids,slots=slots,cls=cls)
    atomic_json(OUT/'features.json',{'sha256':sha256(file),'encoder':land.dino.HF_SHA,'rgb_sha256':read_json(data.root/'dataset.json')['cache_sha256']['rgb.npy'],
                   'source':sha256(__file__),'train_photos':int(len(data.train)*3),'development_photos':int(len(data.val)*20),'test_images_read':0})
    return cls.astype('f4')


def feature_bank(data,bank):
    ids,slots=bank['ids'],bank['slots']
    visual=model.gallery.gallery.prior.prior.ruler.physical.visible.visual
    dino,outline,_=visual.rgb_inputs(data)
    gray=gray_features(data,ids,slots)
    n=len(data.train)*3
    values={k:visual.unit(v.astype('f4')) for k,v in [('full',dino[1][ids,slots]),('black',dino[0][ids,slots]),('gray',gray)]}
    scores={k:(val@val[:n].T).reshape(len(ids),-1,3) for k,val in values.items()}
    scores['ensemble']=(scores['gray']+scores['black'])/2
    return {k:(v.max(2),v.argmax(2)) for k,v in scores.items()},outline[ids,slots,0].astype(float)


def predict(data,bank,features,area,fit,held,head,base):
    cols=np.searchsorted(data.train,fit)
    fcodes=bank['fit_codes'][cols]
    scores,angles=features[head]
    _,_,pred,conf,q=model.gallery.nearest(data,bank,scores,fit,held,'none')
    scaled=area[:len(data.train)*3].reshape(-1,3)[cols]
    y=data.targets[fit].astype(float)
    raw={k:base.copy() for k in SIZES}
    used=np.zeros(len(q),bool)
    for code in np.unique(pred):
        donor=np.flatnonzero(fcodes==code)
        rows=np.flatnonzero((pred==code)&(conf>=.65))
        if not len(rows) or len(donor)<2:
            continue
        used[rows]=True
        raw['median'][rows]=np.median(y[donor],axis=0)
        best=angles[np.ix_(q[rows],cols[donor])]
        distance=area[q[rows],None]
        for k,observed in [('average-angle',np.median(scaled[donor],axis=1)[None,:]),
                    ('matched-angle',scaled[donor[None,:],best]),
                    ('wrong-angle',scaled[donor[None,:],(best+1)%3])]:
            # Smaller apparent-size gaps give more weight. Saturate to prevent unstable extrapolation.
            gap=np.abs(observed-distance).clip(0.,3.)
            weight=np.exp(-gap/.22)
            weight/=weight.sum(axis=1,keepdims=True)
            for t in range(2):
                order=np.argsort(y[donor,t],kind='stable')
                pos=(np.cumsum(weight[:,order],axis=1)<.5).sum(axis=1).clip(0,len(order)-1)
                raw[k][rows,t]=y[donor[order[pos]],t]
    return q,pred,conf,used,raw


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    data=model.Development.load(model.PREPARED)
    bank=model.gallery.gallery.inputs(data)
    feat,area=feature_bank(data,bank)
    historical=model.gallery.image_scores(data,bank)['three-views']
    appearance,_=model.representations(data)
    _,codes,_=model.gallery.gallery.prior.prior.workbook(data,data.train)
    parent_rule=tuple(read_json(large.OUTPUT/'confirmation.json')['chosen_after_confirmation'])
    parent=bank['ref'].reshape(-1,2)
    ids=bank['ids'][:len(parent)]
    specs=[(head,k,t,s) for head in HEADS for k in SIZES for t in (0,1) for s in STEPS]
    def cv(seed):
        diffs={k:np.zeros(len(ids)) for k in specs}
        hits={h:[] for h in HEADS}
        folds=[]
        for fit,held in data.folds(seed):
            loc=np.flatnonzero(np.isin(ids,held))
            old=parent[loc].copy()
            moves,r=large.merge.proposals(data,bank,historical,appearance,codes,fit,held,old)
            np.testing.assert_array_equal(r,loc)
            old[:,0]*=np.exp(large.candidates(moves,old,bank['ref'][np.searchsorted(data.train,fit)])[parent_rule])
            truth=data.targets[ids[loc]]
            for head in HEADS:
                rows,pred,_,_,raw=predict(data,bank,feat,area,fit,held,head,old)
                np.testing.assert_array_equal(rows,loc)
                hits[head].extend((pred==bank['fit_codes'][np.searchsorted(data.train,ids[loc])]).tolist())
                for k,amount in raw.items():
                    delta=np.log(amount/old).clip(-.55,.55)
                    for t in (0,1):
                        for s in STEPS:
                            diffs[head,k,t,s][loc]=abs(old[:,t]*np.exp(s*delta[:,t])-truth[:,t])-abs(old[:,t]-truth[:,t])
            folds.append(loc)
        rows={}
        for key,d in diffs.items():
            t=key[2]
            y=data.targets[ids,t]
            rows[key]={'mean':float(d.mean()),'wins':sum(int(d[f].mean()<0) for f in folds),
                          'high':float(d[y>=np.quantile(y,.75)].mean()),'drop_best':float(np.sort(d.reshape(-1,3).mean(1))[1:].mean())}
        print('OOF',seed,{h:np.mean(v) for h,v in hits.items()},flush=True)
        return rows,{h:float(np.mean(v)) for h,v in hits.items()}
    first,second=cv(7),cv(53)
    allowed=('black','gray','ensemble')
    identity=max(allowed,key=lambda h:first[1][h]+second[1][h])
    def passes(v):
        return v['mean']<0 and v['high']<=0 and v['wins']>=4 and v['drop_best']<0
    def pick(t,require=True):
        keys=[k for k in specs if k[:3]==(identity,'matched-angle',t)]
        valid=[k for k in keys if not require or all(passes(c[0][k]) for c in (first,second))]
        return min(valid,key=lambda k:first[0][k]['mean']+second[0][k]['mean'],default=None)
    forced=[pick(t,False) for t in (0,1)]
    locked=[pick(t) for t in (0,1)]
    file=OUT/'training-lock.json'
    atomic_json(file,{'source':sha256(__file__),'features':sha256(OUT/'features.json'),'parent_rule':parent_rule,
             'choice':identity,'forced':forced,'chosen':locked,'recognition':[first[1],second[1]],
             'trials':[{'spec':k,'scores':[first[0][k],second[0][k]]} for k in specs]})
    third,hit=cv(139)
    verified=[k if k and passes(third[k]) else None for k in locked]
    predfile=large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(predfile)==read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    anchor=model.open_ledger(predfile,data)
    p=anchor.reshape(-1,2)
    held_ids=np.repeat(data.val,20)
    true=data.targets[held_ids]
    _,realcodes,_=model.gallery.gallery.prior.prior.workbook(data,data.val)
    realcodes=np.repeat(realcodes,20).astype(str)
    out,diagnostics={},{}
    for h in HEADS:
        q,winner,conf,used,raw=predict(data,bank,feat,area,data.train,data.val,h,p)
        known=winner>=0
        names=np.array(['']*len(q),dtype='<U40')
        names[known]=bank['codes'][winner[known]]
        right=names==realcodes
        correct=used & right
        diagnostics[h]={'exact':float(right.mean()),'eligible':int(used.sum()),'accurate_eligible':int(correct.sum()),
             'size_mae_correctly_recognized':{k:abs(val[correct]-true[correct]).mean(0).tolist() for k,val in raw.items()}}
        for name in SIZES:
            for state in (['forced','confirmed'] if h==identity and name=='matched-angle' else ['forced']):
                pred=p.copy()
                for t,key in enumerate(verified if state=='confirmed' else forced):
                    if key:
                        pred[:,t]*=np.exp(key[3]*np.log(raw[name][:,t]/p[:,t]).clip(-.55,.55))
                vals=pred.reshape(anchor.shape)
                error=abs(vals-data.targets[data.val,None])-abs(anchor-data.targets[data.val,None])
                key=f'{h}/{name}/{state}'
                out[key]={'metrics':model.metrics(data,vals,data.val),'paired':model.paired(data,anchor,vals),
                     'large_change':[float(error[data.targets[data.val,t]>=np.quantile(data.targets[data.train,t],.75),:,t].mean()) for t in (0,1)]}
                if h==identity and name=='matched-angle':
                    ledger=OUT/(state+'-predictions.csv')
                    model.save_predictions(ledger,data,vals,data.val)
                    np.testing.assert_array_equal(vals,model.open_ledger(ledger,data))
                    out[key]['ledger']=sha256(ledger)
    atomic_json(OUT/'results.json',{'lock':sha256(file),'recognition_confirm':hit,'verified':verified,
        'confirmation':[None if not k else third[k] for k in locked],'source':sha256(predfile),
        'parent':model.metrics(data,anchor,data.val),'accuracy':diagnostics,'outcomes':out,'held_test_objects':0})
    print(identity,diagnostics,verified,{k:v['metrics']['selection_score'] for k,v in out.items()},flush=True)


if __name__=='__main__':
    run()
