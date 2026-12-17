"""Assess sequence-angle guidance without using a second exposure at prediction time."""

from itertools import product

import numpy as np

from . import metafood3d_v2_single_caption_addon as current
from . import metafood3d_v2_single_joint_retest as combined
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = combined.ROOT / 'portionnet-single-capture-angle-v1'


def average_slots(loss, frames, nearby):
    hit = np.isin(frames, nearby)
    specimen_total = (loss*hit).sum(1)
    count = hit.sum(1)
    return float((specimen_total[count>0]/count[count>0]).mean())


def window(start, radius):
    return (start+np.arange(-radius,radius+1))%VIEWS


def run():
    data = Development.load(PREPARED)
    base, _sources, provenance = combined.training(data)
    path = combined.folder('gallery')/'training-oof.npz'
    with np.load(path) as artifact:
        slots = artifact['slots']
    norm = data.targets[data.train].astype(np.float64).mean(0)
    loss = 100.*(abs(base-data.targets[data.train,None])/norm).mean(-1)
    folds = tuple(data.folds(7))
    ranges = (1, 2, 3)
    choices = {}
    for radius in ranges:
        pool = []
        for start in range(VIEWS):
            neighborhood = window(start,radius)
            fold_loss = [average_slots(loss[p],slots[p],neighborhood)
                         for _,h in folds for p in (np.searchsorted(data.train,h),)]
            pool.append({'center':start, 'radius':radius, 'score':float(np.mean(fold_loss)), 'fold':fold_loss,
                         'represented_training_foods':int(np.isin(slots,neighborhood).any(1).sum())})
        choices[str(radius)] = sorted(pool,key=lambda v:v['score'])
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock, {'dataset':data.fingerprint,'sha256':sha256(__file__),'fold_inputs':provenance,
                       'training_prediction': 'original protected single-photo reference', 'choices':choices})
    path = current.OUTPUT/'locked-predictions.csv'
    digest = read_json(current.OUTPUT/'results.json')['results']['locked']['ledger_sha256']
    if sha256(path) != digest:
        raise ValueError('Wrong single-photo predictions.')
    pred = open_ledger(path,data)
    residual = abs(pred-data.targets[data.val,None])
    photo_error = 100.*(residual/norm).mean(-1)
    generator = np.random.default_rng(17)
    rows = generator.integers(0,len(data.val),size=(10000,len(data.val)))
    sample = {}
    for radius in ranges:
        center = choices[str(radius)][0]['center']
        locations = {'exact':np.array([center]), 'within-window':window(center,radius),
                     'with-one-slot-error':window(center,1), 'with-two-slots-error':window(center,2)}
        for name, at in locations.items():
            selected = photo_error[:,at].mean(1)
            change = selected-photo_error.mean(1)
            sample[f'{radius}-{name}'] = {'development_score':float(selected.mean()),
                'mae_ml_kcal':residual[:,at,:].mean((0,1)).tolist(),'slots':at.tolist(),
                'change_pp':float(change.mean()), 'ci95_pp':np.quantile(change[rows].mean(1),(.025,.975)).tolist()}
    fallback = []
    for slot, region in product(range(VIEWS), (1,2)):
        block = photo_error[:,window(slot,region)].mean(1)
        fallback.append({'center':slot,'window_radius':region,'score':float(block.mean())})
    uniform = {'score':float(photo_error.mean()), 'mae_ml_kcal':residual.mean((0,1)).tolist()}
    selected = {'one_photo_uniform':uniform,'one_photo_guided':sample,
                'all_hypothetical_slots':fallback,'best_single_slot_exploratory':float(photo_error.mean(0).min()),
                'dataset':data.fingerprint,'lock_sha256':sha256(lock),'historical_test_evaluations':0}
    atomic_json(OUTPUT/'results.json',selected)
    print('Guided one-photo score',[(k,v['development_score']) for k,v in sample.items()],flush=True)


if __name__ == '__main__':
    run()
