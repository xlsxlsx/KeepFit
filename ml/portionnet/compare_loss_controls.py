"""Paired small-head loss ablations; same frozen RGB features and data split."""
import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch
from torchvision.models import ViT_B_16_Weights,ResNet18_Weights

from .common import atomic_json,atomic_checkpoint,fingerprint,random_state,seed_everything,sha256
from .compare_frozen_students import load_backbones,state_hash
from .compare_subset import save_csv
from .epoch_metrics import evaluate_epoch
from .generalization_controls import SmallHeadNet,budget_batches
from .loss_controls import ARMS,controlled_loss
from .subset_experiment import prepare,load_arrays,evaluate


def run(args):
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=prepare(args.raw,42)
    assert data==json.loads(Path('models/portionnet/runs/mfp3d-generalization-controls-v1/dataset.json').read_text())
    atomic_json(root/'dataset.json',data)
    config={'date':'2026-11-13','arms':ARMS,'seeds':[7,13,2023],'epochs':50,'updates_total':1000,
        'architecture':'SmallHeadNet shallow64, unchanged from existing validated baseline',
        'optimizer':'AdamW lr .001 wd .01 clip norm 1','batch_size':16,
        'fixed':'same 316/83/95 objects, frozen ImageNet RGB encoders, no augmentation, no teacher',
        'loss':'lambda_cls*CE + .1*(log1p L1+Huber + alpha*normalized physical L1+Huber)',
        'normalization':'positive target means fitted only on 316 training labels, never per-batch; physical term differentiable expm1',
        'selection':'unchanged validation volume MAE/train volume mean + energy MAE/train energy mean',
        'no_combined_arm':True,'no_per_epoch_test':True,
        'epoch_task_eval_loss_note':'epoch_metrics task_eval_loss retains reference CE+.1 log-reg formula for cross-arm comparison; not the modified optimization loss',
        'data_fingerprint':data['fingerprint'],'source_hashes':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}}
    atomic_json(root/'config.json',config)
    atomic_json(root/'environment.json',{'torch':torch.__version__,'python':platform.python_version(),
        'device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None})
    weights={'vit':ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
             'resnet':ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    carrier=SmallHeadNet(len(data['labels']));load_backbones(carrier,weights);carrier.to(device)
    _,features,_,_=load_arrays(args.raw,data,carrier,device,16,return_scale=True);del carrier
    train_ids=[i for i,r in enumerate(data['rows']) if r['split']=='train']
    targets=torch.tensor([r['targets'] for r in data['rows']],device=device)
    labels=torch.tensor([r['label'] for r in data['rows']],device=device)
    scales=targets[train_ids].mean(0)
    thresholds={name:np.quantile([data['rows'][i]['targets'][j] for i in train_ids],[.25,.5,.75]).tolist()
        for j,name in enumerate(('volume_ml','energy_kcal'))}
    atomic_json(root/'target-normalization.json',{'fit_split':'train','count':316,'means':scales.cpu().tolist(),'quartiles':thresholds})
    records=[]
    for seed in (7,13,2023):
        pair_init=None;pair_order=None
        for arm in ARMS:
            print(f'START seed={seed} arm={arm}',flush=True)
            folder=root/f'{arm}-seed{seed}';folder.mkdir()
            seed_everything(seed);model=SmallHeadNet(len(data['labels']));load_backbones(model,weights)
            initial=state_hash({k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))})
            if pair_init is None:pair_init=initial
            assert initial==pair_init
            model.to(device)
            def reject_points(*unused):raise AssertionError('Pure RGB student must not consume real pointcloud')
            hook=model.points.register_forward_pre_hook(reject_points)
            optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.01)
            history=[];best=float('inf');orders=[];updates=0
            for epoch in range(50):
                model.train();order=[];loss_values=[];norms=[]
                components={k:[] for k in ('classification_ce','log_regression','normalized_physical_regression')}
                for batch in budget_batches(train_ids,316,seed+epoch):
                    order.extend(batch);optimizer.zero_grad(set_to_none=True)
                    loss,parts=controlled_loss(model.predict_features(features[batch]),labels[batch],targets[batch],scales,arm)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite controlled loss')
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                    optimizer.step();updates+=1;loss_values.append(float(loss.detach()));norms.append(float(norm))
                    for k,v in parts.items():components[k].append(float(v.detach()))
                assert len(order)==len(set(order))==316;orders.append(order)
                train=evaluate_epoch(model,features,data,'train');val=evaluate_epoch(model,features,data,'val')
                score=val['volume_mae_ml']/float(scales[0])+val['energy_mae_kcal']/float(scales[1])
                # Preserve the original float32 benchmark selection arithmetic.
                m=scales.cpu().numpy()
                score=val['volume_mae_ml']/m[0]+val['energy_mae_kcal']/m[1]
                history.append({'epoch':epoch+1,'optimization_loss':float(np.mean(loss_values)),
                    'optimization_components':{k:float(np.mean(v)) for k,v in components.items()},
                    'preclip_gradient_norm_mean':float(np.mean(norms)),'clipped_batch_fraction':float(np.mean(np.asarray(norms)>1)),
                    'train_eval':train,'val_eval':val,'selection_score':float(score)})
                atomic_json(folder/'history.json',history)
                state={'model_without_frozen_backbones':{k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))},
                    'optimizer':optimizer.state_dict(),'random_state':random_state(),'epoch':epoch+1,'arm':arm,'seed':seed,
                    'config':config,'data_fingerprint':data['fingerprint'],'target_scales':scales}
                atomic_checkpoint(folder/'last.pt',state)
                if score<best:best=float(score);atomic_checkpoint(folder/'best.pt',state)
                if (epoch+1)%10==0:print(json.dumps({'seed':seed,'arm':arm,'epoch':epoch+1,'best_score':best}),flush=True)
            assert updates==1000
            order_hash=fingerprint(orders)
            if pair_order is None:pair_order=order_hash
            assert pair_order==order_hash
            state=torch.load(folder/'best.pt',map_location=device,weights_only=False)
            missing,extra=model.load_state_dict(state['model_without_frozen_backbones'],strict=False)
            assert not extra and all(k.startswith(('vit.','resnet.')) for k in missing)
            result={'arm':arm,'seed':seed,'best_epoch':state['epoch'],'updates':1000,
                'initialization_sha256':initial,'batch_order_sha256':order_hash,'real_pointcloud_calls':0}
            for split in ('train','val','test'):
                metrics,predictions=evaluate(model,features,None,data,split,device)
                result[split]=metrics;save_csv(folder/f'{split}-predictions.csv',predictions)
            hook.remove();atomic_json(folder/'summary.json',result);records.append(result)
            save_csv(folder/'epoch-metrics.csv',[{'epoch':r['epoch'],'selection_score':r['selection_score'],
                'optimization_loss':r['optimization_loss'],**{f'{s}_{k}':v for s in ('train_eval','val_eval') for k,v in r[s].items()}} for r in history])
            print(json.dumps(result),flush=True);del model,optimizer,state
    atomic_json(root/'summary.json',{'status':'completed','records':records,'n_runs':9,'paired_initialization_and_order_verified':True})
    print('LOSS CONTROLS COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw/metafood3d-mfp3d'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()));run(a)
