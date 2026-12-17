"""Test whether brightness changes across a food contain thickness information beyond shape and monocular depth."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import distance_transform_edt

from . import metafood3d_v2_large_recipe_volume as parent
from . import metafood3d_v2_projected_scale as ruler
from .common import atomic_json,read_json,sha256


model = parent.model
OUTPUT = parent.OUTPUT.parent/'portionnet-surface-shading-v1'


def profile(image):
    # Exclude antialiased pixels next to the black background before measuring edge brightness.
    rgb = image[::2,::2].astype(float)
    mask = rgb.max(-1)>6
    dist = distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    yy,xx = np.nonzero(dist>1.5)
    if len(xx)<15:
        return np.zeros((2,10))
    color = rgb[yy,xx]+3.
    chrom = color/color.sum(1,keepdims=True)
    # log intensity minus a chromaticity-specific mean reduces surface color differences.
    bins = np.minimum((chrom[:,:2]*12).astype(int),11)
    group = bins[:,0]*12+bins[:,1]
    br = np.log(color@np.array([.213,.715,.072]))
    counts = np.bincount(group,minlength=144)
    typical = (np.bincount(group,weights=br,minlength=144)+4*br.mean())/(counts+4)
    br = np.clip(br-typical[group],-1.5,1.5)
    def norm(v):
        return (v-v.mean())/max(v.std(),.03)
    x,y = norm(xx),norm(yy)
    radial = dist[yy,xx]
    radial = radial/max(1.,np.quantile(radial,.95))
    # Smooth spatial basis: broad directional lighting, radial curvature and edge-to-center contrast.
    fields = np.stack([norm(t) for t in (x,y,x*y,x*x,y*y,radial,radial*radial,
                         np.minimum(radial,.33),radial*x,radial*y)],axis=0)
    null = br.copy()
    rng = np.random.default_rng(281)
    for j in np.unique(group):
        indices = np.flatnonzero(group==j)
        null[indices] = rng.permutation(br[indices])
    return np.stack([fields@v/len(v) for v in (br,null)])


def extract(data,ids,slots):
    file=OUTPUT/'profiles.npz'
    receipt=OUTPUT/'feature-source.json'
    if file.exists() and receipt.exists():
        r=read_json(receipt)
        if r['source']==sha256(__file__) and r['file']==sha256(file) and r['dataset']==data.fingerprint:
            with np.load(file) as f:
                np.testing.assert_array_equal(f['ids'],ids)
                np.testing.assert_array_equal(f['slots'],slots)
                return f['profiles']
    rgb=data.rgb_cache()
    def prepare(i):
        return profile(rgb[data.view_indices[ids[i],slots[i]]])
    with ThreadPoolExecutor(max_workers=4) as pool:
        values=np.stack(list(pool.map(prepare,range(len(ids)),buffersize=12)))
    np.savez_compressed(file,profiles=values,ids=ids,slots=slots)
    atomic_json(receipt,{'file':sha256(file),'source':sha256(__file__),'dataset':data.fingerprint,
                         'inputs':'one RGB, no per-object or cross-view pooling','training_photos':len(data.train)*3,
                         'development_photos':len(data.val)*20})
    return values


def similarities(features,fit,query,standardize):
    a,b=features[fit].astype(float),features[query].astype(float)
    center=a.mean(0)
    scale=a.std(0).clip(.03) if standardize else 1.
    a,b=(a-center)/scale,(b-center)/scale
    factor=(a*a).sum(1).mean().clip(.001)
    k,q=a@a.T/factor,b@a.T/factor
    d=k.diagonal()
    train_squared=np.maximum(0,d[:,None]+d[None,:]-2*k)
    test_squared=np.maximum(0,(b*b).sum(1)[:,None]/factor+d[None,:]-2*q)
    return .35*k+np.exp(-.65*train_squared),.35*q+np.exp(-.65*test_squared)


def forecast(assets,fit,held):
    ids,base_blocks,shading,targets=assets
    f,q=[np.flatnonzero(np.isin(ids,items)) for items in (fit,held)]
    components=[similarities(v,f,q,n!=0) for n,v in enumerate(base_blocks)]
    base=[sum(weight*block[j] for weight,block in zip((.55,.20,.25),components,strict=True)) for j in range(2)]
    v=targets[f]
    mu=v.mean(0)
    def predict(k,c):
        g=k.copy()
        g.flat[::len(g)+1]+=.35
        return mu+c@cho_solve(cho_factor(g,check_finite=False),v-mu,check_finite=False)
    out={'base':predict(*base)}
    for s,n in enumerate(('registered','shuffled')):
        k,c=similarities(shading[:,s],f,q,True)
        out[n]=predict(base[0]+.25*k,base[1]+.25*c)
    return q,out


def run():
    data=model.Development.load(model.PREPARED)
    bank=model.gallery.gallery.inputs(data)
    ids,slots=bank['ids'],bank['slots']
    OUTPUT.mkdir(parents=True,exist_ok=True)
    shade=extract(data,ids,slots)
    rgb,outline,rgb_digest=ruler.physical.visible.visual.rgb_inputs(data)
    depth,depth_proof=ruler.physical.visible.visual.checked_moge(ruler.physical.visible.DENSE,data,ruler.physical.visible.WEIGHT_SHA256)
    native,_=ruler.scans(data,data.train)
    nt=bank['ref'].shape[0]*bank['ref'].shape[1]
    fpos=np.searchsorted(data.train,ids[:nt])
    known=native[fpos,slots[:nt]]
    log_depth=known[:,2]
    relative=log_depth-known[:,:2].mean(1)
    training_volume=np.log(data.targets[ids[:nt],0].astype(float))
    targets=np.full((len(ids),3),np.nan)
    targets[:nt]=np.column_stack((training_volume,relative,log_depth))
    assets=ids,[rgb[0][ids,slots],outline[ids,slots],depth[ids,slots]],shade,targets
    sim=model.gallery.image_scores(data,bank)['three-views']
    appearance,_=model.representations(data)
    _,raw,_=model.gallery.gallery.prior.prior.workbook(data,data.train)
    rules=read_json(parent.OUTPUT/'confirmation.json')['chosen_after_confirmation']
    modes=('volume','relative-thickness','native-thickness')
    def validate(seed):
        moves,diags,sections={},[],[]
        observed=data.targets[ids[:nt],0]
        baseline=bank['ref'].reshape(-1,2).copy()
        for fit,held in data.folds(seed):
            idx=np.flatnonzero(np.isin(ids[:nt],held))
            bounds,h=parent.merge.proposals(data,bank,sim,appearance,np.asarray(raw).astype(str),fit,held,baseline[idx])
            np.testing.assert_array_equal(idx,h)
            if rules:
                prev=parent.candidates(bounds,baseline[idx],bank['ref'][np.searchsorted(data.train,fit)])
                baseline[idx,0]*=np.exp(prev[tuple(rules)])
            h,est=forecast(assets,fit,held)
            np.testing.assert_array_equal(idx,h)
            diags.append([np.mean(abs(est[n][:,2]-log_depth[h])) for n in ('base','registered','shuffled')])
            sections.append(h)
            for t,mode in enumerate(modes):
                moves.setdefault(mode,np.full(nt,np.nan))[h]=(est['registered'][:,t]-est['base'][:,t]).clip(-.5,.5)
        result={}
        for mode,scale in product(modes,(.125,.5,1.)):
            e=abs(baseline[:,0]*np.exp(scale*moves[mode])-observed)-abs(baseline[:,0]-observed)
            result[mode,scale]={'mean':float(e.mean()),'upper':float(e[observed>=np.quantile(observed,.75)].mean()),
                'wins':int(sum(e[idx].mean()<0 for idx in sections)),'drop_best':float(np.sort(e.reshape(-1,3).mean(1))[1:].mean())}
        return result,diags
    cv=[validate(s) for s in (7,53)]
    def ok(r):
        return r['mean']<0 and r['upper']<=0 and r['wins']>=4 and r['drop_best']<0
    specs=list(cv[0][0])
    loss=lambda k:np.mean([r[k]['mean'] for r,_ in cv])
    forced=min(specs,key=loss)
    selected=min((k for k in specs if all(ok(r[k]) for r,_ in cv)),key=loss,default=None)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'code':sha256(__file__),'shading':sha256(OUTPUT/'profiles.npz'),'rgb':rgb_digest,
        'depth':depth_proof['features_sha256'],'large_volume_rule':sha256(parent.OUTPUT/'confirmation.json'),
        'selected':selected,'nonzero':forced,'confirmation_seed':139,
        'trials':[{'rule':k,'runs':[r[k] for r,_ in cv]} for k in specs],'log_depth_errors':[d for _,d in cv]})
    check,diagnostic=validate(139)
    if selected and not ok(check[selected]):
        selected=None
    anchor=model.open_ledger(parent.OUTPUT/'confirmed-predictions.csv',data)
    assert sha256(parent.OUTPUT/'confirmed-predictions.csv')==read_json(parent.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    h,est=forecast(assets,data.train,data.val)
    out={}
    for tag,rule,n in [('locked',selected,'registered'),('nonzero',forced,'registered'),('shuffled',forced,'shuffled')]:
        p=anchor.copy()
        if rule:
            mode,scale=rule
            t=modes.index(mode)
            delta=(est[n][:,t]-est['base'][:,t]).clip(-.5,.5)
            p[:,:,0]*=np.exp(scale*delta.reshape(len(data.val),-1))
        path=OUTPUT/(tag+'-predictions.csv')
        model.save_predictions(path,data,p,data.val)
        np.testing.assert_array_equal(p,model.open_ledger(path,data))
        np.testing.assert_array_equal(p[:,:,1],anchor[:,:,1])
        out[tag]={'score':model.metrics(data,p,data.val),'change':model.paired(data,anchor,p),'prediction_hash':sha256(path)}
    physical,_=ruler.scans(data,data.val)
    true=physical.reshape(-1,3)[:,2]
    np.testing.assert_array_equal(ids[h],data.val.repeat(model.VIEWS))
    np.testing.assert_array_equal(slots[h],np.tile(np.arange(model.VIEWS),len(data.val)))
    physical_summary={}
    ref_error=abs(np.exp(est['base'][:,2]-true)-1).reshape(-1,model.VIEWS)*100
    for n,p in est.items():
        rel=abs(np.exp(p[:,2]-true)-1).reshape(-1,model.VIEWS)*100
        delta=(rel-ref_error).mean(1)
        draw=np.random.default_rng(5316).integers(len(delta),size=(12000,len(delta)))
        physical_summary[n]={'median_relative_error_pct':float(np.median(rel)),'mean_relative_error_pct':float(rel.mean()),
            'improved_foods':int((delta<0).sum()),'paired_mean_ci95_pp':np.quantile(delta[draw].mean(1),[.025,.975]).tolist()}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'selected_after_confirmation':selected,'third_seed_nonzero':check[forced],
                'third_seed_depth':diagnostic,'result':out,'depth_in_scan_units':physical_summary,'historical_test_evaluations':0})
    print(selected,forced,{k:v['score']['selection_score'] for k,v in out.items()},physical_summary,flush=True)


if __name__=='__main__':
    run()
