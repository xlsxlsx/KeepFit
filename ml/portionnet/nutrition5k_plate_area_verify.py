"""Reconstruct the locked RGB calorie readout and audit paired dish-level outcomes."""

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'research/portionnet/real-plate-area-energy-v1'
PREVIOUS = RUN.parent/'real-total-by-food-v1'
PILOT = ROOT/'data/raw/nutrition5k-pilot'
PANELS = {'global': ('global',), 'food-mean': ('food-mean',), 'quantity': ('quantity','geometry'),
          'plate-plus-food': ('global','food-mean'), 'plate-plus-quantity': ('global','quantity','geometry'),
          'wrong-location': ('global','rotated','geometry'), 'whole-grid': ('global','all-patches'),
          'area-only': ('geometry',)}
CONTROLS = ('previous','global','whole-grid','plate-plus-food','wrong-location','area-only')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_file(path):
    return json.loads(path.read_text(encoding='utf-8'))


def predictions(path):
    with path.open(encoding='utf-8',newline='') as stream:
        rows = list(csv.DictReader(stream))
    records = {row['dish_id']:row for row in rows}
    assert len(records)==len(rows)
    return records


def day(key):
    return datetime.fromtimestamp(int(key.removeprefix('dish_')),timezone.utc).date().isoformat()


def metadata(wanted):
    records = {}
    for source in ('dish_metadata_cafe1.csv','dish_metadata_cafe2.csv'):
        with (PILOT/source).open(encoding='utf-8',newline='') as stream:
            for row in csv.reader(stream):
                if row[0] not in wanted:
                    continue
                assert row[0] not in records
                composition = [{'ingredient':row[i+1], 'g':float(row[i+2]), 'kcal':float(row[i+3])}
                               for i in range(6,len(row),7)]
                records[row[0]] = (float(row[1]),float(row[2]),composition)
                assert abs(sum(v['kcal'] for v in composition)-float(row[1]))<.01
    assert set(records)==wanted
    return records


def independent_fit(arrays,fit,held,truth,panel_names):
    # Concatenating rescaled feature blocks is equivalent to averaging their linear kernels.
    query_result = {}
    for panel in panel_names:
        train_parts, held_parts = [], []
        for branch in PANELS[panel]:
            raw = arrays[branch][fit].astype(float)
            center = raw.mean(0)
            raw -= center
            scale = max(1e-9, np.linalg.norm(raw)**2/len(raw))
            scale = np.sqrt(scale*len(PANELS[panel]))
            train_parts.append(raw/scale)
            held_parts.append((arrays[branch][held].astype(float)-center)/scale)
        x = np.column_stack(train_parts)
        z = np.column_stack(held_parts)
        k = x@x.T
        cross = z@x.T
        targets = np.column_stack((truth, np.sqrt(truth)))
        intercept = targets.mean(0)
        for ridge in (.1,.5,2.):
            coef = np.linalg.solve(k+ridge*np.eye(len(k)),targets-intercept)
            raw,root = np.maximum(intercept+cross@coef,0.).T
            query_result[panel+'/raw/'+str(ridge)] = raw
            query_result[panel+'/root/'+str(ridge)] = root**2
    return query_result


def compare(y,p,control,ids,dates):
    base = abs(control-y)
    loss = abs(p-y)
    gain = base-loss
    days, labels = np.unique(dates,return_inverse=True)
    totals = np.bincount(labels,weights=gain)
    counts = np.bincount(labels)
    draw = np.random.default_rng(91843).integers(len(days),size=(30000,len(days)))
    dist = totals[draw].sum(1)/counts[draw].sum(1)
    best = int(gain.argmax())
    date_best = int(np.argmax(totals))
    without = np.arange(len(y))!=best
    return {'control_mae_kcal':float(base.mean()), 'selected_mae_kcal':float(loss.mean()),
            'mae_gain_kcal':float(gain.mean()),'ci95_gain_kcal':np.quantile(dist,[.025,.975]).tolist(),
            'improved_tied_worse_dishes':[int((gain>1e-9).sum()),int((abs(gain)<=1e-9).sum()),int((gain< -1e-9).sum())],
            'gain_after_removing_largest_gain_dish':float(gain[without].mean()), 'largest_gain_dish':str(ids[best]),
            'gain_after_removing_date_with_most_total_gain':float(gain[labels!=date_best].mean())}


def run():
    lock = json_file(RUN/'training-lock.json')
    old_lock = json_file(PREVIOUS/'training-lock.json')
    scores = json_file(RUN/'results.json')
    prior_scores = json_file(PREVIOUS/'results.json')
    assert lock['old_protocol']==digest(PREVIOUS/'training-lock.json')==prior_scores['lock']
    assert scores['training_lock']==digest(RUN/'training-lock.json')
    assert digest(RUN/'features.npz')==lock['features']
    assert digest(RUN/'real-dish-kcal.csv')==scores['rows_sha256']
    assert digest(PREVIOUS/'real-dish-kcal.csv')==prior_scores['csv_sha256']
    assert lock['source']==digest(ROOT/'ml/portionnet/nutrition5k_plate_area_energy.py')
    receipt = json_file(RUN/'feature-source.json')
    assert receipt['mask_code']==digest(ROOT/'ml/portionnet/nutrition5k_auto_foreground.py')
    assert receipt['hashes']==old_lock['image_hashes']
    old = predictions(PREVIOUS/'real-dish-kcal.csv')
    kept = predictions(RUN/'real-dish-kcal.csv')
    held = old_lock['eval_ids']
    train = old_lock['input_sets']['expanded']['train_ids']
    assert len(held)==len(set(held))==100 and len(train)==len(set(train))==143
    assert set(old)==set(kept)==set(held) and not set(train)&set(held)
    train_days = np.array([day(k) for k in train])
    held_days = np.array([day(k) for k in held])
    assert not set(train_days)&set(held_days)
    test_ids = set((PILOT/'depth_test_ids.txt').read_text().split())|set((PILOT/'rgb_test_ids.txt').read_text().split())
    full = set(train)|set(held)
    assert full<=set((PILOT/'rgb_train_ids.txt').read_text().split()) and not full&test_ids
    raw_hashes = {}
    for folder in sorted((ROOT/'data/raw').glob('nutrition5k-*')):
        for f in folder.glob('imagery/*/rgb.png'):
            k = f.parent.name
            if k in full:
                value = digest(f)
                assert value==receipt['hashes'][k]
                raw_hashes[k] = value
    assert set(raw_hashes)==full
    assert not {raw_hashes[k] for k in held}&{raw_hashes[k] for k in train}
    labels = metadata(full)
    y_train = np.array([labels[k][0] for k in train])
    y = np.array([labels[k][0] for k in held])
    order = np.array(held)
    p = np.array([float(kept[k]['selected']) for k in held])
    assert all(kept[k]['date']==old[k]['date']==day(k) for k in held)
    assert all(float(kept[k]['measured_kcal'])==float(old[k]['measured_kcal'])==labels[k][0] for k in held)
    assert all(float(kept[k]['previous'])==float(old[k]['expanded_selected']) for k in held)
    with np.load(RUN/'features.npz',allow_pickle=False) as f:
        ordered = f['ids'].tolist()
        assert len(ordered)==len(set(ordered)) and set(ordered)==full
        arrays = {k:f[k] for v in PANELS.values() for k in v}
    index = {k:i for i,k in enumerate(ordered)}
    tr = np.array([index[k] for k in train])
    validation = np.array([index[k] for k in held])
    oof = {}
    for date in np.unique(train_days):
        h = train_days==date
        pred = independent_fit(arrays,tr[~h],tr[h],y_train[~h],PANELS)
        for candidate,v in pred.items():
            oof.setdefault(candidate,np.full(len(tr),np.nan))[h] = v
    crop_mae = {k:float(abs(v-y_train).mean()) for k,v in oof.items()}
    tuning_diff = max(abs(lock['training_mae'][k]['mae_kcal']-v) for k,v in crop_mae.items())
    assert tuning_diff<1e-8 and set(crop_mae)==set(lock['training_mae'])
    choice = min((k for k in crop_mae if not k.startswith('wrong-location')),key=crop_mae.get)
    assert lock['choices']['selected']==choice
    replica = independent_fit(arrays,tr,validation,y_train,PANELS)
    worst = max(float(np.max(abs(replica[r]-[float(kept[k][m]) for k in held]))) for m,r in lock['choices'].items())
    assert worst<1e-8
    sources = np.array([old[k]['pools'] for k in held])
    conditions = {'all':np.ones(len(held),bool),'external-70':sources!='nutrition5k-pilot',
                  **{s:sources==s for s in sorted(set(sources))}}
    pairs = {}
    for scope,g in conditions.items():
        controls = {}
        for method in CONTROLS:
            baseline = np.array([float(kept[k][method]) for k in held])
            controls[method] = compare(y[g],p[g],baseline[g],order[g],held_days[g])
        pairs[scope] = {'dishes':int(g.sum()),'dates':len(set(held_days[g])),'controls':controls}
    loss = abs(p-y)
    hardest = []
    for i in np.argsort(-loss)[:5]:
        k = held[i]
        total,grams,parts = labels[k]
        hardest.append({'dish_id':k,'date':day(k),'source':old[k]['pools'],'kcal':total,'total_g':grams,
                        'pred_kcal':p[i],'abs_error_kcal':loss[i], 'prior_kcal':float(kept[k]['previous']),
                        'top_true_ingredients_by_energy':sorted(parts,key=lambda s:-s['kcal'])[:4]})
    answer = {'code_sha256':digest(Path(__file__)),'cohort':{'train_dishes':len(train),'train_dates':len(set(train_days)),
              'eval_dishes':len(held),'eval_dates':len(set(held_days)),'shared_ids_dates_pixels':[0,0,0],
              'official_tests_evaluated':0,'source_cohort_counts':dict(Counter(sources))},
              'source_inputs_checked':['one overhead rgb.png per dish','frozen per-image DINOv2 tokens',
                   'per-photo automatically estimated plate and food masks','training calorie labels only for head fitting'],
              'reconstructed_trained_selection':choice,'training_mae_of_winner_kcal':crop_mae[choice],
              'candidate_predictions_validated':len(crop_mae),'max_training_mae_discrepancy_kcal':tuning_diff,
              'max_output_discrepancy_kcal':worst,'sampling':'paired resampling of dates, preserve dishes per day; 30000 draws, seed 91843',
              'comparisons':pairs,'highest_absolute_errors':hardest}
    (RUN/'verification.json').write_text(json.dumps(answer,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('All food-level controls',pairs['all']['controls'])
    print('Sources',[(s,v['controls']['previous']['mae_gain_kcal']) for s,v in pairs.items()])
    print('Examples',hardest[:2])


if __name__=='__main__':
    run()
