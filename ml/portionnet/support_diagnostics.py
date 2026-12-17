"""Training-only label support and frozen-feature-neighbor diagnostics."""
import csv
import json
from pathlib import Path
import numpy as np
from .common import atomic_json,sha256
from .compare_subset import save_csv
from .stability_study import log

PARENT=Path('models/portionnet/runs/mfp3d-stability-study-v1')
ROOT=Path('models/portionnet/diagnostics/development-support-v1')


def interval_support(train_values,value):
    values=np.asarray(train_values,dtype=float)
    if not len(values) or not np.isfinite(values).all() or not np.isfinite(value):raise ValueError('Invalid support values')
    lo,hi=float(values.min()),float(values.max())
    return {'min':lo,'max':hi,'median':float(np.median(values)),
        'above_max':bool(value>hi),'below_min':bool(value<lo),'in_range':bool(lo<=value<=hi)}


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    log('开始第四阶段：只用三个开发划分的既有预测和训练标签，核查同类份量覆盖、能量/体积比及冻结特征近邻；不新增优化步骤，不评估历史测试实物。')
    features=np.load(PARENT/'development-rgb-features.npy',allow_pickle=False)
    normalized=[]
    for values in (features[:,:768],features[:,768:]):
        normalized.append(values/np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12))
    embedding=np.concatenate(normalized,axis=1)/np.sqrt(2)
    all_rows=[];summaries=[]
    for split_seed in (42,73,101):
        data=json.loads((PARENT/f'dataset-split{split_seed}.json').read_text())
        rows=data['rows'];assert len(rows)==399 and all(r['source']=='train' for r in rows)
        train=[i for i,r in enumerate(rows) if r['split']=='train'];val=[i for i,r in enumerate(rows) if r['split']=='val']
        prediction={}
        for seed in (7,13,2023):
            path=PARENT/f'split{split_seed}-lower_cls-seed{seed}'/'val-predictions.csv'
            with path.open(encoding='utf-8',newline='') as f:
                for r in csv.DictReader(f):prediction.setdefault(r['object_id'],[]).append(r)
        thresholds=np.quantile([rows[i]['targets'] for i in train],.75,axis=0)
        local=[]
        for idx in val:
            row=rows[idx];same=[i for i in train if rows[i]['class_name']==row['class_name']];assert len(same)>=2
            amounts=np.array([rows[i]['targets'] for i in same]);true_volume,true_energy=row['targets']
            support_v=interval_support(amounts[:,0],true_volume);support_e=interval_support(amounts[:,1],true_energy)
            similarities=embedding[train]@embedding[idx];neighbors=np.argsort(-similarities,kind='stable')[:5]
            neighbor_ids=[train[i] for i in neighbors];nearest=rows[neighbor_ids[0]]
            ps=prediction[row['object_id']];assert len(ps)==3
            pred_v=np.mean([float(p['volume_ml']) for p in ps]);pred_e=np.mean([float(p['energy_kcal']) for p in ps])
            density_median=float(np.median(amounts[:,1]/amounts[:,0]));density_true=true_energy/true_volume
            result={'split_seed':split_seed,'object_id':row['object_id'],'class_name':row['class_name'],
                'same_class_train_count':len(same),'true_volume_ml':true_volume,'true_energy_kcal':true_energy,
                'pred_volume_ml_mean3':float(pred_v),'pred_energy_kcal_mean3':float(pred_e),
                'volume_abs_error':float(abs(pred_v-true_volume)),'energy_abs_error':float(abs(pred_e-true_energy)),
                'volume_mean_individual_abs_error':float(np.mean([abs(float(p['volume_ml'])-true_volume) for p in ps])),
                'energy_mean_individual_abs_error':float(np.mean([abs(float(p['energy_kcal'])-true_energy) for p in ps])),
                'volume_Q4':bool(true_volume>=thresholds[0]),'energy_Q4':bool(true_energy>=thresholds[1]),
                **{'same_class_volume_'+k:v for k,v in support_v.items()},**{'same_class_energy_'+k:v for k,v in support_e.items()},
                'energy_per_volume_true':density_true,'energy_per_volume_train_class_median':density_median,
                'energy_per_volume_ratio':density_true/density_median if density_median>0 else None,
                'nearest_object_id':nearest['object_id'],'nearest_class_name':nearest['class_name'],
                'nearest_cosine':float(similarities[neighbors[0]]),'nearest_class_match':nearest['class_name']==row['class_name'],
                'top5_contains_class':any(rows[i]['class_name']==row['class_name'] for i in neighbor_ids),
                'oracle_class_median_energy_abs_error':abs(float(np.median(amounts[:,1]))-true_energy),
                'oracle_true_volume_class_density_energy_abs_error':abs(true_volume*density_median-true_energy)}
            local.append(result);all_rows.append(result)
        high=[r for r in local if r['energy_Q4']]
        total_error=sum(r['energy_mean_individual_abs_error'] for r in local)
        top10=sorted(local,key=lambda r:r['energy_mean_individual_abs_error'],reverse=True)[:10]
        summaries.append({'split_seed':split_seed,'validation_objects':len(val),
            'class_train_count_median':float(np.median([r['same_class_train_count'] for r in local])),
            'class_train_count_at_most_3':sum(r['same_class_train_count']<=3 for r in local),
            'energy_Q4_n':len(high),'energy_Q4_above_class_train_max':sum(r['same_class_energy_above_max'] for r in high),
            'energy_Q4_below_class_train_min':sum(r['same_class_energy_below_min'] for r in high),
            'energy_Q4_nearest_class_accuracy':float(np.mean([r['nearest_class_match'] for r in high])),
            'nearest_class_accuracy':float(np.mean([r['nearest_class_match'] for r in local])),
            'top5_class_recall':float(np.mean([r['top5_contains_class'] for r in local])),
            'top10_error_share':sum(r['energy_mean_individual_abs_error'] for r in top10)/total_error,
            'energy_Q4_error_share':sum(r['energy_mean_individual_abs_error'] for r in high)/total_error,
            'energy_MAE_individual3':total_error/len(val),
            'oracle_class_median_energy_MAE':float(np.mean([r['oracle_class_median_energy_abs_error'] for r in local])),
            'oracle_true_volume_class_density_energy_MAE':float(np.mean([r['oracle_true_volume_class_density_energy_abs_error'] for r in local])),
            'energy_Q4_density_ratio_median':float(np.median([r['energy_per_volume_ratio'] for r in high if r['energy_per_volume_ratio'] is not None]))})
        # Verify error aggregation against previously audited per-model summaries.
        reference=[json.loads((PARENT/f'split{split_seed}-lower_cls-seed{s}'/'summary.json').read_text()) for s in (7,13,2023)]
        np.testing.assert_allclose(summaries[-1]['energy_MAE_individual3'],np.mean([r['val']['energy_mae_kcal'] for r in reference]),atol=1e-5,rtol=0)
    save_csv(ROOT/'object-support.csv',all_rows);save_csv(ROOT/'split-summary.csv',summaries)
    atomic_json(ROOT/'summary.json',{'splits':summaries,'test_evaluations':0,'optimizer_steps':0,
        'source_hashes':{'diagnostic':sha256(Path(__file__)),'features':sha256(PARENT/'development-rgb-features.npy')}})
    atomic_json(ROOT/'verification.json',{'status':'passed','objects_per_split':83,'author_test_objects':0,
        'neighbors_only_from_each_training_split':True,'per_model_energy_MAE_reconciles':True})


if __name__ == '__main__':
    run()
