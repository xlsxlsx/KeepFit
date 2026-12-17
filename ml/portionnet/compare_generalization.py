"""Fixed-budget one-factor experiment; pure RGB, no teacher or extra real data."""
import argparse
import json
import os
import platform
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torchvision.models import ViT_B_16_Weights,ResNet18_Weights

from .common import atomic_json,atomic_checkpoint,fingerprint,random_state,seed_everything,sha256
from .compare_frozen_students import load_backbones,state_hash
from .compare_subset import save_csv
from .dataset import image_tensor
from .epoch_metrics import evaluate_epoch
from .generalization_controls import SmallHeadNet,NarrowHeadNet,head_signature,nested_subsets,budget_batches,augment_image,core_hash,active_parameter_count
from .subset_experiment import prepare,load_arrays,evaluate
from .subset_model import SubsetNet,objective

ARMS={'baseline':{'n':316,'augmentation':False,'small_head':False},
      'augmentation':{'n':316,'augmentation':True,'small_head':False},
      'small_head':{'n':316,'augmentation':False,'small_head':True},
      'data158':{'n':158,'augmentation':False,'small_head':False},
      'data237':{'n':237,'augmentation':False,'small_head':False},
      'width_half':{'n':316,'augmentation':False,'small_head':False,'width_factor':.5},
      'width_quarter':{'n':316,'augmentation':False,'small_head':False,'width_factor':.25}}


def cache_augmentations(raw,data,ids,carrier,device,root):
    rows=[];cache=[];carrier.eval()
    handles={s:h5py.File(raw/f'{s}.h5','r') for s in ('train','test')}
    try:
        for view in range(8):
            tensors=[];features=[]
            for i in ids:
                row=data['rows'][i];assert row['split']=='train'
                a=handles[row['source']]['image'][row['index']].transpose(1,2,0)
                image=Image.fromarray(np.rint(np.clip(a,0,1)*255).astype('uint8'))
                image,parameters=augment_image(image,row['object_id'],view)
                tensors.append(image_tensor(image))
                rows.append({'object_id':row['object_id'],'view':view,**parameters})
                if len(tensors)==16:
                    with torch.no_grad():features.append(carrier.encode(torch.stack(tensors).to(device)).cpu())
                    tensors=[]
            if tensors:
                with torch.no_grad():features.append(carrier.encode(torch.stack(tensors).to(device)).cpu())
            cache.append(torch.cat(features))
            print('Augmentation bank view',view+1,'of 8 cached',flush=True)
    finally:
        for f in handles.values():f.close()
    result=torch.stack(cache)
    np.save(root/'augmented-train-features.npy',result.numpy(),allow_pickle=False)
    save_csv(root/'augmentation-index.csv',rows)
    return result.to(device)


def run(args):
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    arms={name:ARMS[name] for name in args.arms}
    torch.set_num_threads(8);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=prepare(args.raw,42)
    reference=Path('models/portionnet/runs/mfp3d-frozen-student50-metrics-v2')
    assert data==json.loads((reference/'dataset.json').read_text())
    atomic_json(root/'dataset.json',data)
    subsets=nested_subsets(data);full=subsets[316]
    atomic_json(root/'training-subsets.json',{str(n):{'indices':ids,'object_ids':[data['rows'][i]['object_id'] for i in ids],
        'classes':len({data['rows'][i]['class_name'] for i in ids})} for n,ids in subsets.items()})
    config={'date':'2026-11-13','seeds':[7,13,2023],'epochs':50,'updates_per_epoch':20,'updates_total':1000,
        'sample_slots_per_epoch':316,'batch_size':16,'arms':arms,'teacher_used':False,
        'fixed_conditions':'frozen ImageNet V1 dual RGB encoders, no distillation, same losses, AdamW lr .001 wd .01 clip 1',
        'augmentation':'8 fixed per-object views if enabled, otherwise none',
        'validation_policy':'same held-out 83 objects, no augmentation; baseline benchmark normalization constants fixed before this experiment',
        'data_budget_policy':'nested class-preserving subsets; repeat subset within epoch to fix optimizer update and sample-slot budgets',
        'head_policy':'small_head: single 64 hidden unit layer; width_*: original depth and BN placements/settings, only hidden widths scaled; shared core unchanged',
        'selection':'minimum val volume MAE/reference training volume mean + energy MAE/reference training energy mean',
        'test_policy':'selected checkpoint evaluated once; 95 regression, 91 known-class classification',
        'data_fingerprint':data['fingerprint'],'source_hashes':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}}
    atomic_json(root/'config.json',config)
    atomic_json(root/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'device':str(device),
        'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None})
    weights={'vit':ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
             'resnet':ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    carrier=SubsetNet(len(data['labels']));load_backbones(carrier,weights);carrier.to(device)
    _,features,_,_=load_arrays(args.raw,data,carrier,device,16,return_scale=True)
    augmented=cache_augmentations(args.raw,data,full,carrier,device,root) if any(o['augmentation'] for o in arms.values()) else None
    del carrier
    local_of={index:local for local,index in enumerate(full)}
    targets=torch.tensor([r['targets'] for r in data['rows']],device=device)
    labels=torch.tensor([r['label'] for r in data['rows']],device=device)
    # The previously declared benchmark selection rule is fixed for all arms.
    means=targets[full].mean(0).cpu().numpy()
    atomic_json(root/'selection-normalization.json',{'source':'prior full-training benchmark, same criterion for all arms',
        'volume_mean':float(means[0]),'energy_mean':float(means[1]),'not_a_model_input':True})
    records=[]
    for seed in (7,13,2023):
        paired_core=None;paired_full_init=None;paired_full_batches=None
        for arm,options in arms.items():
            print(f'START seed={seed} arm={arm}',flush=True)
            folder=root/f'{arm}-seed{seed}';folder.mkdir()
            selected_ids=subsets[options['n']];allowed=set(selected_ids)
            eval_data={**data,'rows':[{**r,'split':'unused_train'} if r['split']=='train' and i not in allowed else r
                                   for i,r in enumerate(data['rows'])]}
            seed_everything(seed)
            if 'width_factor' in options:model=NarrowHeadNet(len(data['labels']),options['width_factor'])
            else:model=(SmallHeadNet if options['small_head'] else SubsetNet)(len(data['labels']))
            atomic_json(folder/'head-architecture.json',head_signature(model))
            load_backbones(model,weights)
            initial=state_hash({k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))})
            shared=core_hash(model)
            if paired_core is None:paired_core=shared
            assert shared==paired_core
            if not options['small_head'] and 'width_factor' not in options:
                if paired_full_init is None:paired_full_init=initial
                assert initial==paired_full_init
            count=active_parameter_count(model);model.to(device)
            def reject_points(*unused):raise AssertionError('Pure RGB controls must not call PointNet')
            hook=model.points.register_forward_pre_hook(reject_points)
            optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.01)
            history=[];best=float('inf');orders=[];updates=0
            for epoch in range(50):
                model.train();losses=[];order=[]
                for batch in budget_batches(selected_ids,316,seed+epoch):
                    assert set(batch)<=allowed;order.extend(batch)
                    encoded=features[batch]
                    if options['augmentation']:
                        local=[local_of[i] for i in batch]
                        view=[(epoch+3*i)%8 for i in local]
                        encoded=augmented[view,local]
                    optimizer.zero_grad(set_to_none=True)
                    loss=objective(model.predict_features(encoded),labels[batch],targets[batch],0)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                    optimizer.step();updates+=1;losses.append(float(loss.detach()))
                assert len(order)==316 and allowed<=set(order);orders.append(order)
                train=evaluate_epoch(model,features,eval_data,'train')
                val=evaluate_epoch(model,features,eval_data,'val')
                score=val['volume_mae_ml']/means[0]+val['energy_mae_kcal']/means[1]
                history.append({'epoch':epoch+1,'optimization_task_loss':float(np.mean(losses)),
                                'train_eval':train,'val_eval':val,'selection_score':float(score)})
                atomic_json(folder/'history.json',history)
                state={'model_without_frozen_backbones':{k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))},
                    'optimizer':optimizer.state_dict(),'random_state':random_state(),'epoch':epoch+1,'arm':arm,'seed':seed,
                    'config':config,'data_fingerprint':data['fingerprint'],'active_training_indices':selected_ids}
                atomic_checkpoint(folder/'last.pt',state)
                if score<best:best=float(score);atomic_checkpoint(folder/'best.pt',state)
                if (epoch+1)%10==0:print(json.dumps({'seed':seed,'arm':arm,'epoch':epoch+1,'best_score':best}),flush=True)
            assert updates==1000
            order_hash=fingerprint(orders)
            if options['n']==316:
                if paired_full_batches is None:paired_full_batches=order_hash
                assert order_hash==paired_full_batches
            state=torch.load(folder/'best.pt',map_location=device,weights_only=False)
            missing,extra=model.load_state_dict(state['model_without_frozen_backbones'],strict=False)
            assert not extra and all(k.startswith(('vit.','resnet.')) for k in missing)
            result={'seed':seed,'arm':arm,'best_epoch':state['epoch'],'n_train':options['n'],'active_parameters':count,
                    'updates':updates,'core_initialization_sha256':shared,'initialization_sha256':initial,
                    'batch_order_sha256':order_hash,'real_pointcloud_calls':0}
            for split in ('train','val','test'):
                metrics,predictions=evaluate(model,features,None,eval_data,split,device)
                result[split]=metrics;save_csv(folder/f'{split}-predictions.csv',predictions)
            hook.remove();atomic_json(folder/'summary.json',result);records.append(result)
            save_csv(folder/'epoch-metrics.csv',[{'epoch':r['epoch'],'selection_score':r['selection_score'],
                **{f'{s}_{k}':v for s in ('train_eval','val_eval') for k,v in r[s].items()}} for r in history])
            print(json.dumps(result),flush=True)
            del model,optimizer,state
    atomic_json(root/'summary.json',{'status':'completed','records':records,'n_runs':len(records),'teacher_used':False})
    print('GENERALIZATION CONTROLS COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw/metafood3d-mfp3d'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=list(ARMS),default=['baseline','augmentation','small_head','data158','data237'])
    a=p.parse_args()
    if len(set(a.arms))!=len(a.arms):p.error('Duplicate arms are not allowed')
    os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()));run(a)
