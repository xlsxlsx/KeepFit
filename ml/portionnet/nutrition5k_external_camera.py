"""Score the unchanged cafeteria RGB model on complete NutritionVerse photographs."""

import csv
import io
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile, is_zipfile

import numpy as np
from PIL import Image, ImageOps
import torch

from . import nutrition5k_real_recipe_camera as recipe
from . import prepare_nutritionverse_real_probe as external
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


study = recipe.study
OUTPUT = recipe.OUTPUT.parent / 'real-external-camera-v1'
BRANCHES = ('global', 'quantity', 'geometry')


def read_rgb(row, destination):
    archive = external.RAW / 'images' / row['file']
    if is_zipfile(archive):
        with ZipFile(archive) as raw:
            members = raw.infolist()
            assert len(members) == 1 and PurePosixPath(members[0].filename).name == row['filename']
            payload = raw.read(members[0])
    else:
        payload = archive.read_bytes()
    assert len(payload) == row['release_bytes']
    with Image.open(io.BytesIO(payload)) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        assert rgb.size == tuple(row['size'])
        rgb.save(destination, compress_level=1)
    return sha256(archive)


def training_features(ids):
    bank = {}
    for folder in (study.plate.OUTPUT, study.coverage.unseen.OUTPUT, study.coverage.OUTPUT, study.full.OUTPUT):
        assert sha256(folder/'features.npz') == read_json(folder/'feature-source.json')['sha256']
        with np.load(folder/'features.npz') as archive:
            for i, name in enumerate(archive['ids'].tolist()):
                if name in ids:
                    bank[name] = {b:archive[b][i].astype(float) for b in BRANCHES}
    assert sha256(recipe.OUTPUT/'food-features.npz') == read_json(recipe.OUTPUT/'features.json')['file']
    with np.load(recipe.OUTPUT/'food-features.npz') as archive:
        for i, name in enumerate(archive['ids'].tolist()):
            if name in ids:
                first = archive['recipe'][i].astype(float)
                bank[name].update({'recipe':first,'mirror-average':(first+archive['flipped'][i].astype(float))/2})
    return {b:np.stack([bank[k][b] for k in ids]) for b in (*BRANCHES, 'recipe', 'mirror-average')}


def score(truth, forecast):
    err = forecast-truth
    absolute = np.abs(err)
    return {'mae_kcal':float(absolute.mean()),'wape_pct':float(absolute.sum()/truth.sum()*100),
            'mape_pct':float((absolute/truth).mean()*100),'signed_bias_kcal':float(err.mean()),
            'within_20_percent':int(np.sum(absolute <= .2*truth))}


def label_audit(rows, selected, truth, estimates):
    annotations = external.original_annotation()
    categories = {a['id']:a['name'] for a in annotations['categories']}
    images = {a['id']:a for a in annotations['images']}
    exact_names,exact_instances = [],[]
    comparisons = []
    for r in rows:
        v = selected[str(r['dish_id'])]
        assert images[r['image_id']]['file_name'] == r['filename']
        listed = Counter(a for n,a in v.items() if n.startswith('food_item_type_') and a)
        marked = Counter(categories[a['category_id']] for a in annotations['annotations']
                         if a['image_id']==r['image_id'] and a.get('segmentation') and not a['iscrowd'])
        exact_names.append(listed.keys()==marked.keys())
        exact_instances.append(listed==marked)
        comparisons.append({'dish':r['dish_id'],'metadata':dict(listed),'manual_image_regions':dict(marked)})
    stable = np.array([r['dish_id']!=169 for r in rows])
    summaries = {}
    for name,mask in [('same_food_names',np.array(exact_names)),('same_names_and_counts',np.array(exact_instances)),
                      ('remove_suspect_169',stable),('same_names_and_counts_remove_169',stable&exact_instances)]:
        summaries[name] = {'n':int(mask.sum()),**score(truth[mask],estimates[mask])}
    return {'annotation_hash':sha256(external.RAW/'annotations.coco.json'),'subgroups':summaries,'comparison':comparisons}


def run():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    rows = read_json(external.OUTPUT/'preflight.json')['samples']
    eval_ids = [str(r['dish_id']) for r in rows]
    assert len(set(eval_ids)) == len(eval_ids) == 17
    plan = read_json(study.full.OUTPUT/'training-pool.json')
    train = sorted(plan['old_training']+plan['new_ids'])
    assert len(train) == len(set(train)) == 905
    cfg = read_json(study.coverage.OUTPUT/'selection.json')
    control = cfg['before'][0]
    trial_ids = [control,*eval_ids]
    original = recipe.OUTPUT
    recipe_lock = read_json(original/'training-lock.json')
    readout_lock = recipe.kernels.OUTPUT/'training-lock.json'
    assert recipe_lock['old_readout'] == sha256(readout_lock)
    records,failed = study.real.food_records(set(train))
    assert not failed
    actual = study.mass.targets(train,records)
    external_dir = OUTPUT/'external-features'
    external_dir.mkdir(exist_ok=True)
    hashes = {}
    x = training_features(train)
    with TemporaryDirectory(dir=OUTPUT) as scratch:
        paths = {control:next(study.real.ROOT.glob('nutrition5k*/imagery/'+control+'/rgb.png'))}
        hashes[control] = sha256(paths[control])
        for key,row in zip(eval_ids, rows, strict=True):
            paths[key] = Path(scratch)/(key+'.png')
            hashes[key] = read_rgb(row, paths[key])
        lock = OUTPUT/'protocol.json'
        atomic_json(lock, {'implementation':sha256(__file__), 'training_pool':sha256(study.full.OUTPUT/'training-pool.json'),
            'trained_recipe_lock':sha256(original/'training-lock.json'), 'readout_lock':sha256(readout_lock),
            'single_image_dish_ids':eval_ids,'reference_control':control,'sources':hashes,
            'inputs':'orientation-corrected whole RGB, original frozen automatic food/plate procedures'})
        with patch.object(study.plate, 'OUTPUT', external_dir), patch.object(recipe, 'OUTPUT', external_dir):
            fresh = study.plate.extract(trial_ids, paths, hashes)
            first,second = recipe.image_features(trial_ids, paths, hashes)
    fresh.update({'recipe':first,'mirror-average':(first+second)/2})
    for b in x:
        x[b] = np.concatenate((x[b],fresh[b]),axis=0)
    preds = recipe.infer(x, np.arange(len(train)),np.arange(len(train),len(train)+len(trial_ids)),
                         actual,read_json(readout_lock)['choices'])
    g,d,p = [preds[tuple(recipe_lock['choices'][h])] for h in recipe.kernels.HEADS]
    kcal = study.mass.edit(p,g,d,d,cfg['blend'])
    with (original/'single-photo-kcal.csv').open(encoding='utf-8',newline='') as source:
        reference = next(float(r['locked']) for r in csv.DictReader(source) if r['dish']==control)
    # Independent GPU batches can cause small rounding changes in bfloat16 encoders.
    if abs(kcal[0]-reference)>1.0:
        raise ValueError(f'Existing same-camera control differed by {kcal[0]-reference:.3f} kcal.')
    ledger = OUTPUT/'predictions.csv'
    save_csv(ledger,[{'dish_id':k,'predicted_kcal':float(kcal[i+1]),'image':r['file'],
                      'estimated_grams':float(g[i+1]),'estimated_kcal_g':float(d[i+1])}
                     for i,(k,r) in enumerate(zip(eval_ids,rows,strict=True))])
    # Join outcome labels only once the predictions have been recorded.
    raw_csv = external.RAW/'nutritionverse_dish_metadata3.csv'
    with raw_csv.open(encoding='utf-8-sig',newline='') as source:
        selected = {v['dish_id']:v for v in csv.DictReader(source) if v['dish_id'] in eval_ids}
    targets, scored_rows = [], []
    for i,k in enumerate(eval_ids):
        v = selected[k]
        y = float(v['total_calories'])
        summed = sum(float(a) for name,a in v.items() if name.startswith('calories(kCal)_') and a and a.strip())
        assert np.isclose(summed,y) and y > 0
        targets.append(y)
        scored_rows.append({'dish_id':k,'ingredients':', '.join(a for n,a in v.items() if n.startswith('food_item_type_') and a),
            'true_kcal':y,'component_sum_kcal':summed,'predicted_kcal':float(kcal[i+1]),
            'absolute_error_kcal':float(abs(kcal[i+1]-y))})
    truth = np.asarray(targets)
    p = kcal[1:]
    means = {'training_mean':float(actual[:,2].mean()),'training_median':float(np.median(actual[:,2]))}
    options = {'model':p,**{n:np.full(len(p),v) for n,v in means.items()}}
    scores = {n:score(truth,vals) for n,vals in options.items()}
    sampled = np.random.default_rng(5081).integers(len(p),size=(15000,len(p)))
    boot = (100*abs(p-truth)[sampled].sum(1)/truth[sampled].sum(1))
    lower,upper = np.min(actual[:,2]),np.max(actual[:,2])
    in_range = (truth>=lower)&(truth<=upper)
    by_range = {}
    usual = truth<=np.quantile(actual[:,2],.95)
    for name,mask in [('within_training_range',in_range),('outside_training_range',~in_range),
                      ('at_or_below_training_p95',usual),('above_training_p95',~usual)]:
        if mask.any():
            by_range[name] = {'dishes':int(mask.sum()),**score(truth[mask],p[mask])}
    atomic_json(OUTPUT/'results.json',{'protocol':sha256(lock),'predictions':sha256(ledger),'raw_truth':sha256(raw_csv),
                'dishes':len(p),'train':len(train),'training_constant_kcal':means,'scores':scores,
                'control':{'id':control,'frozen_kcal':reference,'repeated_kcal':float(kcal[0])},
                'object_bootstrap_wape_ci95_pct':np.quantile(boot,[.025,.975]).tolist(),
                'training_kcal_range':[float(lower),float(upper)],'by_true_range':by_range,
                'training_upper_quartile':float(np.quantile(actual[:,2],.75)),
                'training_p95':float(np.quantile(actual[:,2],.95)),
                'model_better_than_median_count':int((abs(p-truth)<abs(means['training_median']-truth)).sum()),
                'annotation_audit':label_audit(rows,selected,truth,p),'rows':scored_rows})
    print(scores,flush=True)


if __name__=='__main__':
    run()
