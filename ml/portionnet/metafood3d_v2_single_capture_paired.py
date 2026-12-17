"""Check whether fixed-angle guidance survives within-food comparison in training."""

from itertools import product

import numpy as np

from . import metafood3d_v2_single_capture_angle as capture
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = capture.OUTPUT.parent / 'portionnet-single-capture-paired-v1'


def circular_features(slots, harmonics):
    cycles = 2.*np.pi/VIEWS*slots[...,None]*np.arange(1,harmonics+1)
    return np.concatenate((np.cos(cycles),np.sin(cycles)),axis=-1)


def fit_angle(loss, slots, degree):
    Fourier = circular_features(slots,degree)
    Fourier = Fourier-Fourier.mean(1,keepdims=True)
    relative_loss = loss-loss.mean(1,keepdims=True)
    x, y = Fourier.reshape(-1,Fourier.shape[-1]), relative_loss.ravel()
    weights = np.linalg.solve(x.T@x + np.diag(np.tile(np.arange(1,degree+1)**2,2))*5.,x.T@y)
    return circular_features(np.arange(VIEWS),degree)@weights


def select(data, loss, slots):
    rng = np.random.default_rng(28)
    draws = rng.integers(0,len(loss),size=(350,len(loss)))
    fivefold = [np.searchsorted(data.train,f) for f,_ in data.folds(7)]
    records = {}
    for degree, width in product((1,2,3),(0,1,2)):
        raw = fit_angle(loss,slots,degree)
        smooth = lambda z: np.stack([z[capture.window(i,width)].mean() for i in range(VIEWS)])
        original = smooth(raw)
        repeat = np.stack([smooth(fit_angle(loss[id],slots[id],degree)) for id in draws])
        means = np.stack([smooth(fit_angle(loss[id],slots[id],degree)) for id in fivefold])
        selected = int(original.argmin())
        records[f'{degree}-{width}'] = {'center':selected, 'width':width, 'estimated_curve':original.tolist(),
                   'random_food_resample_mode':int(np.bincount(repeat.argmin(1)).argmax()),
                   'fold_centers':means.argmin(1).tolist(),
                   'distance_from_center_slots_median':float(np.median(
                       np.minimum(abs(repeat.argmin(1)-selected),VIEWS-abs(repeat.argmin(1)-selected))))}
    return records


def run():
    data = Development.load(PREPARED)
    train, _, info = capture.combined.training(data)
    with np.load(capture.combined.folder('gallery')/'training-oof.npz') as rows:
        slots = rows['slots']
    normal = data.targets[data.train].astype(np.float64).mean(0)
    tr_loss = 100.*(abs(train-data.targets[data.train,None])/normal).mean(-1)
    choices = select(data,tr_loss,slots)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock, {'source_sha256':sha256(__file__),'dataset':data.fingerprint,
                       'inputs':info,'choice':choices,'development_data_used':0})
    ledger = capture.current.OUTPUT/'locked-predictions.csv'
    if sha256(ledger) != read_json(capture.current.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Wrong original photo reference.')
    development = open_ledger(ledger,data)
    dev_err = 100.*(abs(development-data.targets[data.val,None])/normal).mean(-1)
    table = {}
    for key, item in choices.items():
        center, width = item['center'], item['width']
        table[key] = {'center':center,'neighborhood':float(dev_err[:,capture.window(center,width)].mean()),
                      'exact':float(dev_err[:,center].mean())}
    atomic_json(OUTPUT/'results.json', {'selection_sha256':sha256(lock),'uniform':float(dev_err.mean()),
                                      'guided_results':table,'historical_test_evaluations':0})
    print('Within-food capture guidance',table,flush=True)


if __name__ == '__main__':
    run()
