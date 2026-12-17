"""Can a single crop tell whether a photo taken from above lies near 28 degrees?"""

import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from scipy.ndimage import gaussian_filter

from .common import atomic_json, sha256
from .metafood3d_v2_camera_pose_audit import OUT, PREPARED


def features(rgb):
    pixels = rgb[::3, ::3].astype(np.float32)
    yy, xx = np.nonzero(pixels.max(-1) > 3)
    color = pixels[yy,xx] / 255.
    xy = np.column_stack((xx, yy)).astype(float)
    xy -= xy.mean(0)
    vals, vec = np.linalg.eigh(xy.T @ xy / len(xy))
    length = np.sqrt(max(vals[-1], 1.e-4))
    uv = (xy @ vec) / length
    gray = color.mean(1)
    standardized = (gray-gray.mean()) / max(.03,gray.std())
    # These magnitudes survive a camera roll and a linear change in overall exposure.
    invariant = [np.sqrt(max(vals[0], 0))/length]
    for a, b in ((2,0),(0,2),(1,0),(0,1),(2,1),(1,2),(3,0),(0,3),(4,0),(0,4),(2,2)):
        moment = uv[:,0]**a * uv[:,1]**b
        invariant.extend((abs(moment.mean()), abs((moment * standardized).mean())))
    radius = np.linalg.norm(uv, axis=1)
    for lo, hi in zip((0,.5,1,1.5),(.5,1,1.5,np.inf)):
        region = (radius >= lo) & (radius < hi)
        invariant.extend([region.mean(), standardized[region].mean() if region.any() else 0])
    absolute = [len(xy)/pixels.shape[0]**2, length/pixels.shape[0], *color.mean(0),
                *color.std(0), *np.quantile(gray, (.1,.25,.5,.75,.9))]
    centers = (xy / length).clip(-2.49, 2.49)
    cell = np.floor(centers[:, 0]+2.5).astype(int) + 5*np.floor(centers[:, 1]+2.5).astype(int)
    counts = np.bincount(cell,minlength=25)
    absolute.extend(counts/len(xy))
    absolute.extend(np.bincount(cell,weights=gray,minlength=25)/counts.clip(1))
    return np.r_[invariant,absolute], len(invariant)


def train_eval(train, held, target, near, rng):
    base = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=5, max_features=.8, random_state=263, n_jobs=2)
    x = train.reshape(-1, train.shape[-1])
    y = np.broadcast_to(target, train.shape[:2])
    score = {}
    for name, truth in (('aligned',y),('shuffled within food',np.stack([rng.permutation(row) for row in y]))):
        base.fit(x,truth.ravel())
        prediction = base.predict(held.reshape(-1, held.shape[-1])).reshape(held.shape[:2])
        guessed = abs(prediction-28.)
        loss = abs(prediction-target)
        paired = (loss - abs(np.median(target)-target)).mean(1)
        bootstrap = np.random.default_rng(71).integers(0,len(held),(10000,len(held)))
        # AUC within a food compares angles of that food and avoids a between-food selection effect.
        score[name] = {'angle_mae_deg':float(loss.mean()),
                       'mae_vs_constant_ci95_deg':np.quantile(paired[bootstrap].mean(1),(.025,.975)).tolist(),
                       'within_food_AUC_near_28_deg':float(np.mean([roc_auc_score(near, -v) for v in guessed])),
                       'all_photo_AUC_near_28_deg':float(roc_auc_score(np.broadcast_to(near,guessed.shape).ravel(),-guessed.ravel()))}
    return score


def run():
    result = OUT/'results.json'
    poses = json.loads(result.read_text())
    deg = np.asarray(poses['above_source_XY_plane_deg'])
    slots = np.flatnonzero(deg > 0)
    target = deg[slots]
    near = abs(target - 28) < 10
    rows = json.loads((PREPARED/'dataset.json').read_text())['objects']
    rgb = np.load(PREPARED/'rgb.npy', mmap_mode='r')
    arrays = {}
    for split in ('train','val'):
        batch = []
        for row in rows:
            if row['split'] != split:
                continue
            feats = [features(rgb[row['first_view']+s]) for s in slots]
            batch.append([f for f, _ in feats])
        arrays[split] = np.asarray(batch)
    cut = feats[0][1]
    trials = {}
    for start, name in ((cut,'roll_and_exposure_invariant'),(arrays['train'].shape[-1],'full_render_features')):
        trials[name] = train_eval(arrays['train'][...,:start],arrays['val'][...,:start],target,near,np.random.default_rng(263))
    record = {'pose_sha256':sha256(result),'source_sha256':sha256(__file__), 'train_foods':len(arrays['train']),
              'held_foods':len(arrays['val']), 'assumed_above_slots':slots.tolist(),
              'near_28_slots':slots[near].tolist(), 'constant_median_deg':float(np.median(target)),
              'constant_mae_deg':float(abs(target-np.median(target)).mean()), 'trials':trials,
              'historical_test_evaluations':0}
    atomic_json(OUT/'rgb-angle-check.json',record)
    print(record,flush=True)


if __name__ == '__main__':
    run()
