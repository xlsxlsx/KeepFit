"""Learn rendering-direction probabilities solely from a single photo's silhouette and monocular depth."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from . import metafood3d_v2_landmark_pairs as land
from . import metafood3d_v2_virtual_scale_readout as visible
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED,VIEWS


OUTPUT=land.OUTPUT.parent/'portionnet-single-pose-probability-v1'
SEEDS=(7,53)
POSE=land.OUTPUT.parent/'portionnet-camera-pose-audit-v1'/'results.json'


def run():
    data=Development.load(PREPARED)
    ids,slots,signature=land.signed_rows(data)
    depth,stamp=visible.visual.checked_moge(visible.DENSE,data,visible.WEIGHT_SHA256)
    path=visible.visual.FOREGROUND
    with np.load(path) as z:
        if z['fingerprint'].item()!=data.fingerprint:
            raise ValueError('Image outlines do not match the current data.')
        outline=z['features']
    x=np.concatenate((outline,depth),axis=-1).astype(np.float32)
    features=x[ids,slots]
    def classify(fit,query):
        if np.isin(ids[query],fit).any():
            raise ValueError('Held food used for fitting.')
        classifier=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=4,max_features=.8,n_jobs=4,random_state=17)
        classifier.fit(x[fit].reshape(-1,x.shape[-1]),np.tile(np.arange(VIEWS),len(fit)))
        return classifier.predict_proba(features[query])
    training=np.flatnonzero(np.isin(ids,data.train))
    out={}
    for seed in SEEDS:
        p=np.full((len(training),VIEWS),np.nan)
        for f,h in data.folds(seed):
            query=np.flatnonzero(np.isin(ids,h))
            p[query]=classify(f,query)
        np.testing.assert_allclose(p.sum(1),1.)
        out[str(seed)]=p
        print('Grouped camera inference',seed,flush=True)
    held=np.flatnonzero(np.isin(ids,data.val))
    out['dev']=classify(data.train,held)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    archive=OUTPUT/'probabilities.npz'
    np.savez_compressed(archive,ids=ids,slots=slots,**out)
    atomic_json(OUTPUT/'features.json',{'dataset':data.fingerprint,'sha256':sha256(archive),
                'source_sha256':sha256(__file__),'outline_sha256':sha256(path),'geometry_sha256':stamp['features_sha256'],
                'training_slots':signature,'fold_seeds':list(SEEDS),'query_input':'original one-RGB shape and inferred range',
                'training_labels':'20 original rendering slots','historical_test_rows':0})


def load(data):
    path=OUTPUT/'probabilities.npz'
    meta=read_json(OUTPUT/'features.json')
    if data.fingerprint!=meta['dataset'] or sha256(path)!=meta['sha256']:
        raise ValueError('Pose probabilities differ from original.')
    with np.load(path) as z:
        return dict(z)


if __name__=='__main__':
    run()
