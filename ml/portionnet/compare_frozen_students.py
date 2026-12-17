"""Compare RGB students with fixed shape/scale teacher regression targets."""
import argparse
import hashlib
import json
import os
import platform
import statistics
from pathlib import Path

import numpy as np
import torch
from torchvision.models import ViT_B_16_Weights,ResNet18_Weights

from .common import atomic_json,atomic_checkpoint,fingerprint,random_state,seed_everything,sha256
from .compare_subset import save_csv,METRICS
from .dataset import MergedBatchSampler
from .frozen_distillation import regression_distillation
from .epoch_metrics import evaluate_epoch
from .scale_teacher import ScaleTeacher
from .subset_experiment import prepare,load_arrays,evaluate
from .subset_model import SubsetNet,objective

ARMS={'rgb':None,'shape_teacher':'shape_only','scale_teacher':'shape_and_scale'}


def state_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode()+v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_backbones(model,weights):
    model.vit.load_state_dict({k:v for k,v in weights['vit'].items() if not k.startswith('heads.')})
    model.resnet.load_state_dict({k:v for k,v in weights['resnet'].items() if not k.startswith('fc.')})


def teacher_cache(seed,teacher_root,data,features,train_ids,points,native,weights,device,folder):
    caches={};provenance={}
    for kind in ('shape_only','shape_and_scale'):
        path=teacher_root/f'{kind}-seed{seed}'/'best.pt'
        checkpoint=torch.load(path,map_location=device,weights_only=False)
        assert checkpoint['data_fingerprint']==data['fingerprint']
        assert checkpoint['arm']==kind and checkpoint['seed']==seed
        model=ScaleTeacher(len(data['labels']));load_backbones(model,weights);model.to(device)
        missing,extra=model.load_state_dict(checkpoint['model_without_frozen_backbones'],strict=False)
        assert not extra and all(k.startswith(('vit.','resnet.')) for k in missing)
        model.requires_grad_(False).eval()
        before=state_hash({k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))})
        scale=(native.log()-checkpoint['scale_mean_log'])/checkpoint['scale_std_log']
        if kind=='shape_only':scale=torch.zeros_like(scale)
        values=[]
        with torch.no_grad():
            for start in range(0,len(train_ids),16):
                batch=train_ids[start:start+16]
                assert all(data['rows'][i]['split']=='train' for i in batch)
                values.append(model.teacher_features(features[batch],points[batch],scale[batch])[1].cpu())
        assert before==state_hash({k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))})
        cached=torch.cat(values).to(device)
        assert cached.shape==(len(train_ids),2) and torch.isfinite(cached).all()
        caches[kind]=cached
        provenance[kind]={'checkpoint':str(path.resolve()),'sha256':sha256(path),'selected_teacher_epoch':checkpoint['epoch'],
            'teacher_state_unchanged':True,'frozen_eval':True,'count':len(train_ids),'split':'train',
            'targets_sha256':state_hash({'log_predictions':cached})}
        np.save(folder/f'{kind}-train-log-targets.npy',cached.cpu().numpy(),allow_pickle=False)
        del model,checkpoint
    atomic_json(folder/'teacher-provenance.json',provenance)
    return caches


def run(args):
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=prepare(args.raw,42)
    assert data==json.loads((args.teacher_root/'dataset.json').read_text())
    atomic_json(root/'dataset.json',data)
    config={'epochs':50,'seeds':[7,13,2023],'arms':ARMS,'batch_size':16,'lr':.001,'weight_decay':.01,
        'ground_truth_task_loss':'CE smoothing=.05 + .1*(log1p L1+Huber delta .5)',
        'distillation_weight':.1,'distillation_loss':'log1p volume+energy L1+Huber delta .5',
        'teacher_classification_distillation':False,'feature_distillation':False,
        'teacher_policy':'fixed corresponding-seed best.pt; no retraining; only training objects produce KD targets',
        'student_policy':'100% RGB-only task path; no real points or dimensions ever supplied to student',
        'selection':'RGB val normalized volume MAE+energy MAE; no test tuning',
        'frozen_pretrained_rgb':True,'augmentation':False,'data_fingerprint':data['fingerprint'],
        'epoch_metrics':'train/val full-split eval-mode RGB accuracy, CE, per-target log losses, MAE/RMSE/bias; no per-epoch test',
        'source_hashes':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}}
    atomic_json(root/'config.json',config)
    atomic_json(root/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,
        'device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None})
    weights={'vit':ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
             'resnet':ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    carrier=SubsetNet(len(data['labels']));load_backbones(carrier,weights);carrier.to(device)
    _,features,points,native=load_arrays(args.raw,data,carrier,device,16,return_scale=True)
    del carrier
    train_ids=[i for i,r in enumerate(data['rows']) if r['split']=='train']
    targets=torch.tensor([r['targets'] for r in data['rows']],device=device)
    labels=torch.tensor([r['label'] for r in data['rows']],device=device)
    means=targets[train_ids].mean(0).cpu().numpy()
    atomic_json(root/'teacher-target-index.json',{'indices':train_ids,'object_ids':[data['rows'][i]['object_id'] for i in train_ids],
                'split':'train','count':316})
    records=[];paired={}
    for seed in (7,13,2023):
        cache_folder=root/f'teacher-cache-seed{seed}';cache_folder.mkdir()
        caches=teacher_cache(seed,args.teacher_root,data,features,train_ids,points,native,weights,device,cache_folder)
        for arm,kind in ARMS.items():
            print(f'START seed={seed} arm={arm}',flush=True)
            folder=root/f'{arm}-seed{seed}';folder.mkdir()
            seed_everything(seed)
            model=SubsetNet(len(data['labels']));load_backbones(model,weights)
            initial_hash=state_hash({k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))})
            model.to(device)
            # Make any accidental real-point student path fail immediately.
            def reject_points(*unused):raise AssertionError('Student must not consume real pointcloud')
            hook=model.points.register_forward_pre_hook(reject_points)
            optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.01)
            history=[];best=float('inf');orders=[];updates=0;adapter_gradient=False
            for epoch in range(50):
                model.train();task_losses=[];kd_losses=[];order=[]
                for local in MergedBatchSampler(len(train_ids),16,seed+epoch):
                    batch=[train_ids[i] for i in local];order.extend(batch)
                    optimizer.zero_grad(set_to_none=True)
                    outputs=model.predict_features(features[batch])
                    task=objective(outputs,labels[batch],targets[batch],0)
                    kd=regression_distillation(outputs[1],caches[kind][local]) if kind else task.new_zeros(())
                    loss=task+.1*kd
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                    loss.backward()
                    if not adapter_gradient:
                        adapter_gradient=any(p.grad is not None and p.grad.abs().sum()>0 for p in model.adapter.parameters())
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                    optimizer.step();updates+=1
                    task_losses.append(float(task.detach()));kd_losses.append(float(kd.detach()))
                assert len(order)==len(set(order))==len(train_ids);orders.append(order)
                val,_=evaluate(model,features,None,data,'val',device)
                train_epoch=evaluate_epoch(model,features,data,'train')
                val_epoch=evaluate_epoch(model,features,data,'val')
                for key in ('count','known_class_count','top1_known_classes','volume_mae_ml','energy_mae_kcal'):
                    assert val_epoch[key]==val[key],f'Legacy validation metric changed: {key}'
                score=val['volume_mae_ml']/means[0]+val['energy_mae_kcal']/means[1]
                history.append({'epoch':epoch+1,'task_loss':float(np.mean(task_losses)),
                    'kd_loss':float(np.mean(kd_losses)),'val_rgb_only':val,'selection_score':float(score),
                    'train_eval':train_epoch,'val_eval':val_epoch})
                atomic_json(folder/'history.json',history)
                flat_rows=[{'epoch':r['epoch'],'optimization_task_loss_batch_mean':r['task_loss'],
                    'optimization_kd_loss_batch_mean':r['kd_loss'],'selection_score':r['selection_score'],
                    **{f'{split}_{key}':value for split in ('train_eval','val_eval') for key,value in r[split].items()}}
                    for r in history]
                save_csv(folder/'epoch-metrics.csv',flat_rows)
                state={'model_without_frozen_backbones':{k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))},
                    'optimizer':optimizer.state_dict(),'random_state':random_state(),'epoch':epoch+1,
                    'config':config,'arm':arm,'seed':seed,'data_fingerprint':data['fingerprint']}
                atomic_checkpoint(folder/'last.pt',state)
                if score<best:best=float(score);atomic_checkpoint(folder/'best.pt',state)
                if (epoch+1)%10==0:print(json.dumps({'seed':seed,'arm':arm,'epoch':epoch+1,'best_val_score':best}),flush=True)
            assert updates==1000 and adapter_gradient
            selected=torch.load(folder/'best.pt',map_location=device,weights_only=False)
            missing,extra=model.load_state_dict(selected['model_without_frozen_backbones'],strict=False)
            assert not extra and all(k.startswith(('vit.','resnet.')) for k in missing)
            result={'seed':seed,'arm':arm,'best_epoch':selected['epoch'],'rgb_task_updates':updates,
                'real_pointcloud_calls':0,'adapter_gradient_seen':adapter_gradient,
                'initialization_sha256':initial_hash,'batch_order_sha256':fingerprint(orders)}
            for split in ('train','val','test'):
                metrics,predictions=evaluate(model,features,None,data,split,device)
                result[split]=metrics;save_csv(folder/f'{split}-predictions.csv',predictions)
            hook.remove();atomic_json(folder/'summary.json',result);records.append(result)
            paired[f'{arm}-{seed}']=(initial_hash,fingerprint(orders));print(json.dumps(result),flush=True)
            del model,optimizer,selected,state
    for seed in (7,13,2023):assert len({paired[f'{arm}-{seed}'] for arm in ARMS})==1
    aggregate={arm:{split:{m:{'mean':statistics.mean(r[split][m] for r in records if r['arm']==arm),
        'sample_sd':statistics.stdev(r[split][m] for r in records if r['arm']==arm)} for m in METRICS}
        for split in ('val','test')} for arm in ARMS}
    differences=[]
    for seed in (7,13,2023):
        pair={r['arm']:r for r in records if r['seed']==seed}
        for arm in ('shape_teacher','scale_teacher'):
            for split in ('val','test'):
                differences.append({'seed':seed,'comparison':arm+' minus rgb','split':split,
                    **{m:pair[arm][split][m]-pair['rgb'][split][m] for m in METRICS}})
    atomic_json(root/'summary.json',{'status':'completed','aggregate':aggregate,'paired_differences':differences,
        'paired_initialization_and_batches_verified':True,'teachers_frozen':True,'student_eval_rgb_only':True})
    save_csv(root/'paired-differences.csv',differences)
    print('FROZEN TEACHER STUDENT COMPARISON COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw/metafood3d-mfp3d'))
    p.add_argument('--teacher-root',type=Path,default=Path('models/portionnet/runs/mfp3d-scale-teacher50-v1'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()));run(a)
