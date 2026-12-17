"""Hold out whole food types and compare single-photo amount priors with marker-based physical estimates."""

from collections import Counter
import csv
import numpy as np
from . import ecustfd_semantic_ruler as known
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


OUTPUT=known.OUTPUT.parent/'ecustfd-unseen-food-ruler-v1'
METHODS=('recognize-nearest','whole-rgb','auto-physical','rgb-and-physical')


def physical_measure(boxes,sizes):
    food=(boxes[:,0,2:]-boxes[:,0,:2])*sizes
    coin=(boxes[:,1,2:]-boxes[:,1,:2])*sizes
    axes=np.sort(25*food/coin.max(1)[:,None],axis=1)
    return (np.log(axes[:,0]**2*axes[:,1])-np.log(1000.))[:,None]


def forecast(x,features,boxes,sizes,groups,y,train,held):
    train,held=[(6*np.asarray(s)[:,None]+np.arange(6)).ravel() for s in (train,held)]
    photos=np.r_[train,held]
    fi=np.arange(len(train))
    qi=np.arange(len(train),len(photos))
    detected=known.detect(features,train,photos)
    answers={}
    pred_classes=known.recognizer(x,train,held,groups)
    medians={c:np.median(y[train][groups[train]==c],axis=0) for c in np.unique(groups[train])}
    answers['recognize-nearest']=np.stack([medians[c] for c in pred_classes])
    answers['whole-rgb']=known.dataset.regress(x,train,held,np.sqrt(y[train]),2.7).clip(0.)**2
    for k,box in [('auto-physical',detected),('manual-physical',boxes[photos])]:
        size=physical_measure(box,sizes[photos])
        # A smooth affine fit to log(V) against log(short_axis^2 * long_axis), with independent mass readout.
        # Center log-targets before fitting; the common slope is shared across all training categories.
        prediction=known.dataset.regress(size,fi,qi,np.log(y[train]),.6)
        answers[k]=np.exp(prediction.clip(np.log(1),np.log(3000)))
    answers['rgb-and-physical']=np.sqrt(answers['whole-rgb']*answers['auto-physical'])
    return answers,pred_classes


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rows,source,_=known.dataset.package()
    patches,boxes,sizes=known.encode(rows,source)
    bank=known.landmarks(patches,boxes)
    del patches,source
    ids=np.arange(len(rows)//6)
    classes=np.asarray([r['label'] for r in rows])
    y=np.array([[r['volume_ml'],r['mass_g']] for r in rows])
    with np.load(known.dataset.OUTPUT/'rgb-features.npz') as a:
        np.testing.assert_array_equal(a['names'],[r['path'] for r in rows])
        x=a['visual'].astype(float)
    groups=classes[::6]
    choices,forecasts,predicted_class={}, {k:np.zeros_like(y) for k in (*METHODS,'manual-physical','selected')}, np.empty_like(classes)
    categories=sorted(set(groups))
    # Cache fits shared by two inner leave-type-out passes. Each training fit excludes both evaluation categories.
    nested={}
    for i,a in enumerate(categories):
        for b in categories[i+1:]:
            train=ids[(groups!=a)&(groups!=b)]
            held=ids[(groups==a)|(groups==b)]
            p,_=forecast(x,bank,boxes,sizes,classes,y,train,held)
            ph=(6*held[:,None]+np.arange(6)).ravel()
            for outer,test in [(a,b),(b,a)]:
                q=classes[ph]==test
                nested[outer,test]={k:abs(p[k][q]-y[ph[q]]).mean(0)/y[6*train].mean(0) for k in METHODS}
    for a in categories:
        train,held=ids[groups!=a],ids[groups==a]
        choices[a]=[min(METHODS,key=lambda k:np.mean([nested[a,c][k][j] for c in categories if c!=a])) for j in (0,1)]
        p,c=forecast(x,bank,boxes,sizes,classes,y,train,held)
        q=(6*held[:,None]+np.arange(6)).ravel()
        for k,v in p.items():
            forecasts[k][q]=v
        forecasts['selected'][q]=np.column_stack([p[k][:,j] for j,k in enumerate(choices[a])])
        predicted_class[q]=c
    assert (predicted_class!=classes).all()
    target=OUTPUT/'held-category-predictions.csv'
    save_csv(target,[{'food':r['id'],'image':r['path'],'true_type':r['label'],'nearest_type':str(predicted_class[i]),
             'actual_ml':y[i,0],'actual_g':y[i,1],**{k+'_'+u:v[i,j] for k,v in forecasts.items() for j,u in enumerate(('ml','g'))}} for i,r in enumerate(rows)])
    results={}
    for k,p in forecasts.items():
        d=abs(p-y)
        results[k]={'mae_ml_g':d.mean(0).tolist(),'wape_pct':(100*d.sum(0)/y.sum(0)).tolist(),'mape_pct':(100*d/y).mean(0).tolist(),
            'within_twenty_photos':int((d[:,0]/y[:,0]<=.2).sum()),'by_class':{a:d[classes==a].mean(0).tolist() for a in categories}}
    atomic_json(OUTPUT/'results.json',{'source':sha256(__file__),'known_class_reference':sha256(known.OUTPUT/'results.json'),
        'prediction_sha256':sha256(target),'selection':choices,'specimens':len(ids),'photos':len(rows),'results':results})
    print({k:v['mae_ml_g'] for k,v in results.items()},choices,flush=True)


if __name__=='__main__':
    run()
