"""50-epoch paired comparison: RGB+shape vs RGB+shape+source scale teachers."""
import argparse
import hashlib
import json
import os
import platform
import statistics
from pathlib import Path

import numpy as np
import torch
from torchvision.models import ViT_B_16_Weights, ResNet18_Weights

from .common import atomic_json,atomic_checkpoint,fingerprint,random_state,seed_everything,sha256
from .compare_subset import save_csv
from .dataset import MergedBatchSampler
from .scale_teacher import ScaleTeacher,fit_log_scaler
from .subset_experiment import prepare,load_arrays
from .subset_model import objective

ARMS=('shape_only','shape_and_scale')
METRICS=('volume_mae_ml','energy_mae_kcal','top1_known_classes')


def evaluate(model,features,points,scales,data,split):
    ids=[i for i,r in enumerate(data['rows']) if r['split']==split]
    model.eval();predictions=[]
    with torch.no_grad():
        for start in range(0,len(ids),16):
            batch=ids[start:start+16]
            logits,logs,_,_=model.teacher_features(features[batch],points[batch],scales[batch])
            values=torch.expm1(logs).cpu().numpy()
            if not np.isfinite(values).all(): raise ValueError('Nonfinite prediction')
            for i,value,label in zip(batch,values,logits.argmax(1).tolist()):
                r=data['rows'][i]
                predictions.append({'object_id':r['object_id'],'known_class':r['label']>=0,'label':r['label'],'prediction':label,
                    'true_volume_ml':r['targets'][0],'true_energy_kcal':r['targets'][1],
                    'volume_ml':float(value[0]),'energy_kcal':float(value[1])})
    known=[r for r in predictions if r['known_class']]
    return {'count':len(predictions),'known_class_count':len(known),
        'top1_known_classes':sum(r['prediction']==r['label'] for r in known)/len(known),
        'volume_mae_ml':float(np.mean([abs(r['volume_ml']-r['true_volume_ml']) for r in predictions])),
        'energy_mae_kcal':float(np.mean([abs(r['energy_kcal']-r['true_energy_kcal']) for r in predictions]))},predictions


def run(args):
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=prepare(args.raw,42)
    canonical=json.loads(Path('models/portionnet/runs/mfp3d-controlled-long50-v1/dataset.json').read_text())
    assert data==canonical
    manifest=json.loads((args.scale_data/'manifest.json').read_text())
    assert manifest['data_fingerprint']==data['fingerprint']
    for name,digest in manifest['artifacts'].items(): assert sha256(args.scale_data/name)==digest
    atomic_json(root/'dataset.json',data)
    config={'epochs':50,'seeds':[7,13,2023],'arms':list(ARMS),'batch_size':16,'lr':0.001,'weight_decay':0.01,
        'clip_grad_norm':1,'loss':'CE label_smoothing=.05 + .1*(log1p L1+Huber delta=.5)',
        'distillation':False,'training_path':'100% RGB+real normalized pointcloud; teacher upper-bound study',
        'matched_capacity':'same scale encoder; shape arm receives all zeros, no bias',
        'coordinate_unit':'unverified native coordinates, no target-derived calibration',
        'scale_fields':manifest['scale_fields'],'scaler':'log lengths, mean/std fit on train XYZ only',
        'selection':'minimum teacher val normalized volume MAE + normalized energy MAE',
        'data_fingerprint':data['fingerprint'],'source_hashes':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}}
    atomic_json(root/'config.json',config)
    atomic_json(root/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,
        'device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None})
    weights={'vit':ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
             'resnet':ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    atomic_json(root/'backbones.json',{key:{'url':value.url} for key,value in
        [('vit',ViT_B_16_Weights.IMAGENET1K_V1),('resnet',ResNet18_Weights.IMAGENET1K_V1)]})
    train_ids=[i for i,r in enumerate(data['rows']) if r['split']=='train']
    targets=torch.tensor([r['targets'] for r in data['rows']],device=device)
    labels=torch.tensor([r['label'] for r in data['rows']],device=device)
    target_mean=targets[train_ids].mean(0).cpu().numpy()
    records=[];features=None;paired={}
    for seed in (7,13,2023):
        for arm in ARMS:
            print(f'START seed={seed} arm={arm}',flush=True)
            folder=root/f'{arm}-seed{seed}';folder.mkdir()
            seed_everything(seed)
            model=ScaleTeacher(len(data['labels']))
            model.vit.load_state_dict({k:v for k,v in weights['vit'].items() if not k.startswith('heads.')})
            model.resnet.load_state_dict({k:v for k,v in weights['resnet'].items() if not k.startswith('fc.')})
            digest=hashlib.sha256()
            for k,v in sorted(model.state_dict().items()):
                if not k.startswith(('vit.','resnet.')): digest.update(k.encode()+v.numpy().tobytes())
            initial_hash=digest.hexdigest();model.to(device)
            if features is None:
                _,features,points,native=load_arrays(args.raw,data,model,device,16,return_scale=True)
                with np.load(args.scale_data/'shape-and-scale.npz',allow_pickle=False) as saved:
                    np.testing.assert_array_equal(native.cpu().numpy(),saved['scale_native'])
                    np.testing.assert_array_equal(points.cpu().numpy(),saved['normalized_points'])
                mean,std=fit_log_scaler(native,train_ids)
                normalized_scale=(native.log()-mean)/std
                atomic_json(root/'scale-normalization.json',{'fit_split':'train','count':len(train_ids),
                    'mean_log_native':mean.cpu().tolist(),'std_log_native':std.cpu().tolist(),
                    'no_target_labels_used':True,'native_unit_unverified':True})
            scale=normalized_scale if arm=='shape_and_scale' else torch.zeros_like(normalized_scale)
            optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.01)
            history=[];best=float('inf');orders=[];scale_grad_seen=False
            for epoch in range(50):
                model.train();losses=[];order=[]
                for local in MergedBatchSampler(len(train_ids),16,seed+epoch):
                    batch=[train_ids[i] for i in local];order.extend(batch)
                    optimizer.zero_grad(set_to_none=True)
                    outputs=model.teacher_features(features[batch],points[batch],scale[batch])
                    loss=objective(outputs,labels[batch],targets[batch],0)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                    loss.backward()
                    if not scale_grad_seen:
                        scale_grad_seen=any(p.grad is not None and p.grad.abs().sum()>0 for p in model.scale_encoder.parameters())
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                    optimizer.step();losses.append(float(loss.detach()))
                assert len(order)==len(set(order))==len(train_ids);orders.append(order)
                val,_=evaluate(model,features,points,scale,data,'val')
                score=val['volume_mae_ml']/target_mean[0]+val['energy_mae_kcal']/target_mean[1]
                history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'val_teacher':val,'selection_score':float(score)})
                atomic_json(folder/'history.json',history)
                state={'model_without_frozen_backbones':{k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))},
                       'optimizer':optimizer.state_dict(),'random_state':random_state(),'epoch':epoch+1,
                       'arm':arm,'seed':seed,'config':config,'data_fingerprint':data['fingerprint'],
                       'scale_mean_log':mean,'scale_std_log':std}
                atomic_checkpoint(folder/'last.pt',state)
                if score<best:best=float(score);atomic_checkpoint(folder/'best.pt',state)
                if (epoch+1)%10==0: print(json.dumps({'seed':seed,'arm':arm,'epoch':epoch+1,'best_val_score':best}),flush=True)
            assert scale_grad_seen==(arm=='shape_and_scale')
            selected=torch.load(folder/'best.pt',map_location=device,weights_only=False)
            missing,extra=model.load_state_dict(selected['model_without_frozen_backbones'],strict=False)
            assert not extra and all(k.startswith(('vit.','resnet.')) for k in missing)
            result={'seed':seed,'arm':arm,'best_epoch':selected['epoch'],'scale_gradient_seen':scale_grad_seen,
                    'initialization_sha256':initial_hash,'batch_order_sha256':fingerprint(orders)}
            for split in ('train','val','test'):
                metrics,predictions=evaluate(model,features,points,scale,data,split)
                result[split]=metrics;save_csv(folder/f'{split}-predictions.csv',predictions)
            atomic_json(folder/'summary.json',result);records.append(result)
            paired[f'{arm}-{seed}']=(initial_hash,fingerprint(orders))
            print(json.dumps(result),flush=True)
            del model,optimizer,state,selected
    for seed in (7,13,2023): assert paired[f'shape_only-{seed}']==paired[f'shape_and_scale-{seed}']
    aggregate={arm:{split:{m:{'mean':statistics.mean(r[split][m] for r in records if r['arm']==arm),
                              'sample_sd':statistics.stdev(r[split][m] for r in records if r['arm']==arm)}
                           for m in METRICS} for split in ('val','test')} for arm in ARMS}
    differences=[]
    for seed in (7,13,2023):
        pair={r['arm']:r for r in records if r['seed']==seed}
        for split in ('val','test'):
            differences.append({'seed':seed,'split':split,**{m:pair['shape_and_scale'][split][m]-pair['shape_only'][split][m] for m in METRICS}})
    save_csv(root/'paired-differences.csv',differences)
    atomic_json(root/'summary.json',{'status':'completed','aggregate':aggregate,'paired_differences':differences,
        'paired_initialization_and_order_verified':True,'scope':'teacher needs real pointcloud; not RGB-only student evaluation'})
    print('TEACHER COMPARISON COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw/metafood3d-mfp3d'))
    p.add_argument('--scale-data',type=Path,default=Path('data/prepared/mfp3d-native-scale-v1'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()));run(a)
