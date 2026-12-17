"""Let a class's own held-out history decide when its typical portion warrants changing a single RGB estimate."""

from itertools import product
import numpy as np

from . import metafood3d_v2_large_recipe_volume as large
from .common import atomic_json,read_json,sha256


model = large.model
OUTPUT = large.OUTPUT.parent/'portionnet-reliable-food-portions-v1'
SCOPES=('food-class','recipe')
RULES=('typical','proven-typical','persistent-bias','reliable-bias')


def learn_groups(labels, amounts, parent):
    unique, inv = np.unique(labels,return_inverse=True)
    typical = np.zeros((len(unique),2))
    shift = np.zeros_like(typical)
    typical_ok = np.zeros_like(typical,dtype=bool)
    bias_ok = np.zeros_like(typical,dtype=bool)
    counts = np.bincount(inv)
    for g in range(len(unique)):
        on = np.flatnonzero(inv==g)
        true,base = amounts[on],parent[on]
        typical[g] = np.median(true,axis=0)
        differences = np.log(true)-np.log(base).mean(1)
        shift[g] = np.median(differences,axis=0)*len(on)/(len(on)+3)
        if len(on)<3:
            continue
        typical_loss, bias_loss = [], []
        for j in range(len(on)):
            others = np.arange(len(on))!=j
            initial = abs(base[j]-true[j])
            ref = np.median(true[others],axis=0)
            factor = np.exp(np.median(differences[others],axis=0)*others.sum()/(others.sum()+3))
            typical_loss.append((abs(.75*base[j]+.25*ref-true[j])-initial).mean(0))
            bias_loss.append((abs(base[j]*factor**.25-true[j])-initial).mean(0))
        for losses, gate in ((typical_loss,typical_ok),(bias_loss,bias_ok)):
            loss = np.asarray(losses)
            # Check each history without letting its most helpful food decide the outcome.
            gate[g] = (loss.mean(0)<0)&(np.sort(loss,axis=0)[1:].mean(0)<0)&((loss<0).mean(0)>=.5)
    return unique,typical,shift,typical_ok,bias_ok,counts


def changes(data,bank,sim,fit,held,base):
    f = np.searchsorted(data.train,fit)
    near,w,_,_,q = model.gallery.nearest(data,bank,sim,fit,held,'none')
    values = {}
    estimates = {}
    for scope,labels in [('food-class',data.classes[data.train]),('recipe',bank['fit_codes'])]:
        classes,typical,shift,typical_ok,bias_ok,counts = learn_groups(labels[f],data.targets[fit],bank['ref'][f])
        scores = np.zeros((len(q),len(classes)))
        np.add.at(scores,(np.arange(len(q))[:,None],np.searchsorted(classes,labels[near])),w)
        idx = scores.argmax(1)
        confidence = scores[np.arange(len(q)),idx]
        eligible = (counts[idx]>=3)&(confidence>=.65)
        target = typical[idx]
        typical_move = np.log(target/base).clip(-.75,.75)
        moves = {'typical':typical_move,'proven-typical':typical_move*typical_ok[idx],
                 'persistent-bias':shift[idx],'reliable-bias':shift[idx]*bias_ok[idx]}
        for name,move in moves.items():
            values[scope,name] = np.where(eligible[:,None],move.clip(-.55,.55),0.)
        estimates[scope]=(target,classes[idx],confidence,eligible)
    return values,estimates,q


def run():
    data = model.Development.load(model.PREPARED)
    bank = model.gallery.gallery.inputs(data)
    sim = model.gallery.image_scores(data,bank)['three-views']
    appearance,_ = model.representations(data)
    _,codes,_ = model.gallery.gallery.prior.prior.workbook(data,data.train)
    previous = read_json(large.OUTPUT/'confirmation.json')['chosen_after_confirmation']
    ref = bank['ref'].reshape(-1,2)
    ids = bank['ids'][:len(ref)]
    y = data.targets[ids]
    def cv(seed):
        folds,store = [],{}
        parent = ref.copy()
        for f,h in data.folds(seed):
            loc = np.flatnonzero(np.isin(ids,h))
            moves,rows = large.merge.proposals(data,bank,sim,appearance,codes,f,h,ref[loc])
            np.testing.assert_array_equal(loc,rows)
            base = large.candidates(moves,ref[loc],bank['ref'][np.searchsorted(data.train,f)])
            parent[loc,0] *= np.exp(base[tuple(previous)])
            proposed,_,idx = changes(data,bank,sim,f,h,parent[loc])
            np.testing.assert_array_equal(loc,idx)
            for k,v in proposed.items():
                store.setdefault(k,np.full_like(ref,np.nan))[loc]=v
            folds.append(loc)
        risks = {}
        for k,v in store.items():
            for t,level in product((0,1),(.125,.375,.75)):
                delta = abs(parent[:,t]*np.exp(level*v[:,t])-y[:,t])-abs(parent[:,t]-y[:,t])
                runs = delta.reshape(-1,3).mean(1)
                high = y[:,t]>=np.quantile(y[:,t],.75)
                risks[(*k,t,level)]={'mean':float(delta.mean()),'high':float(delta[high].mean()),
                    'drop_best':float(np.sort(runs)[1:].mean()),'fold_wins':int(sum(delta[q].mean()<0 for q in folds))}
        return risks
    runs = [cv(7),cv(53)]
    def safe(r):
        return r['mean']<0 and r['high']<=0 and r['drop_best']<0 and r['fold_wins']>=4
    locked,best = [],[]
    for t in (0,1):
        options = [k for k in runs[0] if k[2]==t]
        loss = lambda k:np.mean([r[k]['mean'] for r in runs])
        best.append(min(options,key=loss))
        locked.append(min((k for k in options if all(safe(r[k]) for r in runs)),key=loss,default=None))
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'inputs':bank['proof'],'parent':sha256(large.OUTPUT/'confirmation.json'),
            'locked':locked,'best':best,'confirmation_seed':139,'trials':[{'option':k,'results':[r[k] for r in runs]} for k in runs[0]]})
    third=cv(139)
    verified=[k if k and safe(third[k]) else None for k in locked]
    confirmation=OUTPUT/'confirmation.json'
    atomic_json(confirmation,{'train_lock':sha256(lock),'kept':verified,'confirmation':[{'option':k,'score':third[k]}
                                                    for k in set(filter(None,locked+best))]})
    source=large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(source)==read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    anchor=model.open_ledger(source,data)
    base=anchor.reshape(-1,2)
    moves,pred,rows=changes(data,bank,sim,data.train,data.val,base)
    outcomes={}
    for name,spec in [('confirmed',verified),('two-seeds',locked),('best-nonzero',best),
                    ('typical-unchecked',[('food-class','typical',t,.375) for t in (0,1)])]:
        p=base.copy()
        for t,k in enumerate(spec):
            if k:
                p[:,t]*=np.exp(k[3]*moves[k[:2]][:,t])
        p=p.reshape(anchor.shape)
        file=OUTPUT/(name+'-predictions.csv')
        model.save_predictions(file,data,p,data.val)
        np.testing.assert_array_equal(p,model.open_ledger(file,data))
        outcomes[name]={'metrics':model.metrics(data,p,data.val),'paired':model.paired(data,anchor,p),'sha256':sha256(file),
              'edits':(abs(p-anchor)>1.e-8).sum((0,1)).tolist()}
    diagnostics={}
    for name,(value,winner,confidence,eligible) in pred.items():
        diagnostics[name]={'standalone_typical':model.metrics(data,value.reshape(anchor.shape),data.val),
                           'high_confidence_supported_photos':int(eligible.sum())}
        if name=='food-class':
            expected=data.classes[bank['ids'][rows]]
            diagnostics[name]['classification_accuracy']=float(np.mean(winner==expected))
    # Provide the class median if the correct class were known in advance, with a global fallback for absent training classes.
    labels,t,_,_,_,_=learn_groups(data.classes[data.train],data.targets[data.train],bank['ref'])
    lookup=dict(zip(labels,t))
    known=np.stack([lookup.get(v,np.median(data.targets[data.train],axis=0)) for v in data.classes[data.val]])
    diagnostics['known-class-diagnostic']=model.metrics(data,np.repeat(known[:,None],model.VIEWS,axis=1),data.val)
    atomic_json(OUTPUT/'results.json',{'confirmation':sha256(confirmation),'reference':model.metrics(data,anchor,data.val),
           'outcomes':outcomes,'typical_only':diagnostics,'historical_test_evaluations':0})
    print(verified,best,{k:v['metrics']['selection_score'] for k,v in outcomes.items()},diagnostics,flush=True)


if __name__=='__main__':
    run()
