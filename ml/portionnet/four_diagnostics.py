"""Validation diagnostics only: portion bins, outliers, task gradients and BN.

No optimizer steps, no test predictions/metrics, no persistent model changes.
"""
import argparse
import itertools
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import ViT_B_16_Weights,ResNet18_Weights

from .common import atomic_json,sha256
from .compare_frozen_students import load_backbones,state_hash
from .compare_subset import save_csv
from .dataset import MergedBatchSampler
from .frozen_distillation import regression_distillation
from .generalization_controls import SmallHeadNet
from .subset_experiment import load_arrays,evaluate
from .subset_model import SubsetNet

SOURCES={'rgb':('mfp3d-frozen-student50-metrics-v2','rgb',SubsetNet),
         'small_head':('mfp3d-generalization-controls-v1','small_head',SmallHeadNet),
         'scale_kd':('mfp3d-frozen-student50-v1','scale_teacher',SubsetNet)}


def error_metrics(predictions):
    result={'count':len(predictions)}
    for target in ('volume_ml','energy_kcal'):
        e=np.asarray([r[target]-r['true_'+target] for r in predictions])
        result[target]={'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt((e*e).mean())),
                        'bias':float(e.mean()),'underprediction_fraction':float((e<0).mean())}
    return result


def task_gradient_diagnostics(model,features,data,train_ids,kd_targets,restore,seed):
    parameters=[p for name,p in model.named_parameters() if name.startswith(
        ('rgb.','adapter.','attention.','rgb_norm.','geo_norm.','fusion.')) and p.requires_grad]
    labels=torch.tensor([r['label'] for r in data['rows']],device=features.device)
    targets=torch.tensor([r['targets'] for r in data['rows']],device=features.device)
    local_map={i:j for j,i in enumerate(train_ids)}
    rows=[]
    for probe,local in enumerate(list(MergedBatchSampler(len(train_ids),16,420))[:8]):
        restore();model.train()
        batch=[train_ids[i] for i in local]
        logits,logs,_,_=model.predict_features(features[batch])
        truth=torch.log1p(targets[batch])
        vol=F.l1_loss(logs[:,0],truth[:,0])+F.huber_loss(logs[:,0],truth[:,0],delta=.5)
        energy=F.l1_loss(logs[:,1],truth[:,1])+F.huber_loss(logs[:,1],truth[:,1],delta=.5)
        losses={'classification':F.cross_entropy(logits,labels[batch],label_smoothing=.05),
                'volume':.05*vol,'energy':.05*energy,
                'kd':.1*regression_distillation(logs,kd_targets[[local_map[i] for i in batch]])}
        gradients={}
        for name,loss in losses.items():
            g=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
            gradients[name]=torch.cat([(torch.zeros_like(p) if v is None else v).reshape(-1) for p,v in zip(parameters,g)])
        gradients['regression']=gradients['volume']+gradients['energy']
        record={'probe':probe,'n':len(batch),'object_ids':[data['rows'][i]['object_id'] for i in batch],
                'weighted_losses':{k:float(v.detach()) for k,v in losses.items()},
                'gradient_norms':{k:float(v.norm()) for k,v in gradients.items()},'cosines':{}}
        for a,b in [('classification','volume'),('classification','energy'),('volume','energy'),
                    ('classification','regression'),('kd','regression'),('kd','classification')]:
            ga,gb=gradients[a],gradients[b];den=ga.norm()*gb.norm()
            record['cosines'][a+'__'+b]=float(torch.dot(ga,gb)/den) if den>0 else None
        rows.append(record)
        del gradients,losses,logits,logs
    restore();model.eval()
    return {'mode':'train-mode forward at existing selected weights, state restored for each probe',
            'shared_parameter_count':sum(p.numel() for p in parameters),'probes':rows,
            'note':'KD gradient is counterfactual for RGB/small_head; actually trained only in scale_kd. No optimizer step.'}


def bn_diagnostics(model,features,data,train_ids,restore):
    restore();model.eval()
    baseline,_=evaluate(model,features,None,data,'val',features.device)
    order=[];handles=[]
    for name,module in model.named_modules():
        if isinstance(module,torch.nn.BatchNorm1d):
            handles.append(module.register_forward_pre_hook(lambda m,x,n=name:order.append(n)))
    with torch.no_grad():model.predict_features(features[train_ids[:16]])
    for h in handles:h.remove()
    order=list(dict.fromkeys(order));modules=dict(model.named_modules())
    changes=[]
    # Sequentially estimate exact clean-training moments, so each downstream BN
    # observes the recalibrated upstream eval path. No validation input used.
    with torch.no_grad():
        for name in order:
            module=modules[name];captured=[]
            handle=module.register_forward_pre_hook(lambda m,x:captured.append(x[0].detach()))
            model.predict_features(features[train_ids]);handle.remove()
            x=captured[0]
            mean=x.mean(0);variance=x.var(0,unbiased=True)
            changes.append({'layer':name,'num_features':module.num_features,
                'mean_shift_rms_std_units':float(((module.running_mean-mean)/(variance+module.eps).sqrt()).square().mean().sqrt()),
                'mean_abs_log_variance_ratio':float(((module.running_var+module.eps)/(variance+module.eps)).log().abs().mean())})
            module.running_mean.copy_(mean);module.running_var.copy_(variance)
    precise,_=evaluate(model,features,None,data,'val',features.device)
    restore();sweeps=[]
    for calibration_seed in (1,2,3):
        restore();model.eval()
        for name in order:modules[name].train()
        with torch.no_grad():
            for sweep in range(2):
                for local in MergedBatchSampler(len(train_ids),16,calibration_seed+100*sweep):
                    model.predict_features(features[[train_ids[i] for i in local]])
        metrics,_=evaluate(model,features,None,data,'val',features.device)
        sweeps.append({'train_order_seed':calibration_seed,'val':metrics})
    restore();model.eval()
    val_ids=[i for i,r in enumerate(data['rows']) if r['split']=='val']
    with torch.no_grad():
        together=torch.expm1(model.predict_features(features[val_ids])[1])
        split=torch.cat([torch.expm1(model.predict_features(features[val_ids[i:i+16]])[1]) for i in range(0,len(val_ids),16)])
        error=(together-split).abs()
    restore();model.eval()
    return {'baseline':baseline,'precise_train_only':precise,'bn_layers':changes,'ema_train_only_order_sensitivity':sweeps,
            'eval_batch_max_abs_difference':error.amax(0).cpu().tolist(),
            'eval_batch_max_relative_difference':(error/(1+together.abs())).amax(0).cpu().tolist(),
            'note':'All recalibration methods predeclared and reported; no calibration is saved or selected by validation.'}


def outlier_review(raw,data,predictions,train_ids,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lookup={r['object_id']:r for r in data['rows']}
    mean=np.mean([data['rows'][i]['targets'] for i in train_ids],0)
    grouped={}
    for seed,preds in predictions.items():
        for p in preds:grouped.setdefault(p['object_id'],[]).append(p)
    ranked=[]
    for obj,values in grouped.items():
        pv=float(np.mean([r['volume_ml'] for r in values]));pe=float(np.mean([r['energy_kcal'] for r in values]))
        row=lookup[obj]
        ranked.append({'object_id':obj,'class_name':row['class_name'],'source':row['source'],'index':row['index'],
            'volume_label_ml':row['targets'][0],'energy_label_kcal':row['targets'][1],
            'mean_pred_volume_ml':pv,'mean_pred_energy_kcal':pe,
            'normalized_error_score':abs(pv-row['targets'][0])/mean[0]+abs(pe-row['targets'][1])/mean[1]})
    ranked.sort(key=lambda r:r['normalized_error_score'],reverse=True);ranked=ranked[:20]
    handles={s:h5py.File(raw/f'{s}.h5','r') for s in ('train','test')}
    try:
        for rank,r in enumerate(ranked):
            f=handles[r['source']];i=r['index'];points=f['data'][i]
            for name in ('weight','protein','fat','carb'):
                value=float(f[name][i]);r[name]=value if np.isfinite(value) else None
            path=f['image_path'][i].decode();r['stored_image_path']=path
            r['path_identity_matches']=('/'.join(Path(path).as_posix().split('/')[-4:-2])==r['object_id'])
            r['finite_geometry']=bool(np.isfinite(points).all() and (np.ptp(points,axis=0)>0).all())
            r['rank']=rank+1
        for page in range(4):
            fig=plt.figure(figsize=(11,16))
            for position,r in enumerate(ranked[page*5:page*5+5]):
                f=handles[r['source']];a=f['image'][r['index']].transpose(1,2,0);p=f['data'][r['index']]
                ax=fig.add_subplot(5,2,position*2+1);ax.imshow(np.clip(a,0,1));ax.axis('off')
                ax.set_title(f"#{r['rank']} {r['object_id']}\nlabel V={r['volume_label_ml']:.1f} mL E={r['energy_label_kcal']:.1f} kcal\nmean prediction V={r['mean_pred_volume_ml']:.1f} E={r['mean_pred_energy_kcal']:.1f}",fontsize=9)
                ax=fig.add_subplot(5,2,position*2+2,projection='3d');ax.scatter(p[:,0],p[:,1],p[:,2],c=p[:,2],s=2,cmap='viridis')
                ax.set_box_aspect(np.ptp(p,axis=0));ax.set_title(f"Native XYZ (unit unverified); weight={r['weight']} g",fontsize=9)
                ax.tick_params(labelsize=6)
            fig.suptitle('Top validation errors: RGB and paired pointcloud | small-head 3-seed mean')
            fig.tight_layout(rect=(0,0,1,.97));fig.savefig(root/f'outliers-page-{page+1}.png',dpi=140);plt.close(fig)
    finally:
        for f in handles.values():f.close()
    save_csv(root/'outlier-cases.csv',ranked)
    return ranked


def run(args):
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=json.loads(Path('models/portionnet/runs/mfp3d-generalization-controls-v1/dataset.json').read_text())
    assert data['sources']=={s:sha256(args.raw/f'{s}.h5') for s in ('train','test')}
    train_ids=[i for i,r in enumerate(data['rows']) if r['split']=='train']
    weights={'vit':ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
             'resnet':ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    carrier=SubsetNet(len(data['labels']));load_backbones(carrier,weights);carrier.to(device)
    _,features,_,_=load_arrays(args.raw,data,carrier,device,16,return_scale=True);del carrier
    thresholds={name:np.quantile([data['rows'][i]['targets'][j] for i in train_ids],[.25,.5,.75]).tolist()
                for j,name in enumerate(('volume_ml','energy_kcal'))}
    atomic_json(root/'portion-thresholds.json',{'fit_split':'train','thresholds':thresholds})
    atomic_json(root/'protocol.json',{'date':'2026-11-13','models':list(SOURCES),'seeds':[7,13,2023],
        'optimizer_steps':0,'no_test_predictions':True,'portion_bins':'training-target quartiles, validation measurements',
        'gradient_probes':'8 fixed train batches of 16, actual weighted losses, restore state each batch',
        'bn_methods':'original; sequential precise train-only moments; original EMA replay two passes, 3 training orders',
        'outlier_selection':'top 20 combined normalized validation errors of small-head three-seed mean',
        'source_hashes':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}})
    bin_records=[];grad_records=[];bn_records=[];sources=[];working_predictions={}
    for name,(run_name,arm,constructor) in SOURCES.items():
        for seed in (7,13,2023):
            print('DIAGNOSE',name,seed,flush=True)
            path=Path('models/portionnet/runs')/run_name/f'{arm}-seed{seed}'/'best.pt'
            checkpoint=torch.load(path,map_location=device,weights_only=False)
            assert checkpoint['data_fingerprint']==data['fingerprint']
            frozen=checkpoint['model_without_frozen_backbones']
            model=constructor(len(data['labels']));load_backbones(model,weights);model.to(device)
            def restore():
                missing,extra=model.load_state_dict(frozen,strict=False)
                assert not extra and all(k.startswith(('vit.','resnet.')) for k in missing)
                model.zero_grad(set_to_none=True)
            restore();before=state_hash({k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))})
            baseline,preds=evaluate(model,features,None,data,'val',device)
            if name=='small_head':working_predictions[seed]=preds
            for bin_target,cuts in thresholds.items():
                for q in range(4):
                    members=[p for p in preds if int(np.searchsorted(cuts,p['true_'+bin_target],side='right'))==q]
                    if members:bin_records.append({'model':name,'seed':seed,'bin_target':bin_target,'quartile':q+1,**error_metrics(members)})
            kd_file=Path(f'models/portionnet/runs/mfp3d-frozen-student50-v1/teacher-cache-seed{seed}/shape_and_scale-train-log-targets.npy')
            provenance=json.loads((kd_file.parent/'teacher-provenance.json').read_text())['shape_and_scale']
            kd=torch.from_numpy(np.load(kd_file,allow_pickle=False)).to(device)
            assert state_hash({'log_predictions':kd})==provenance['targets_sha256']
            grad_records.append({'model':name,'seed':seed,**task_gradient_diagnostics(model,features,data,train_ids,kd,restore,seed)})
            bn_records.append({'model':name,'seed':seed,**bn_diagnostics(model,features,data,train_ids,restore)})
            restore()
            assert before==state_hash({k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))})
            sources.append({'model':name,'seed':seed,'checkpoint':str(path),'sha256':sha256(path),'state_restored':True})
            del model,checkpoint,frozen,kd
    atomic_json(root/'portion-bins.json',bin_records)
    atomic_json(root/'task-gradients.json',grad_records)
    atomic_json(root/'bn-diagnostics.json',bn_records)
    outliers=outlier_review(args.raw,data,working_predictions,train_ids,root)
    atomic_json(root/'source-checkpoints.json',sources)
    atomic_json(root/'summary.json',{'status':'computations_completed_visual_review_pending','models':len(sources),
        'validation_outliers':len(outliers),'optimizer_steps':0,'all_model_states_restored':True,'test_predictions':0})
    print('FOUR DIAGNOSTIC COMPUTATIONS COMPLETE',root,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw/metafood3d-mfp3d'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()))
    os.environ.setdefault('MPLCONFIGDIR',str(Path('.cache/matplotlib').resolve()));run(a)
