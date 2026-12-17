"""Frozen-feature training snapshot adapted from stability_study.train_one.

Only model factory and fixed lower_cls loss differ; history format is preserved
for exact reference trajectory verification. Historical runner stays unchanged.
"""
import argparse
import json
import os
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torchvision.models import ViT_B_16_Weights,ResNet18_Weights

from .common import atomic_json,atomic_checkpoint,fingerprint,random_state,restore_random_state,seed_everything,sha256
from .compare_frozen_students import load_backbones,state_hash
from .compare_subset import save_csv
from .dataset import image_tensor
from .epoch_metrics import evaluate_epoch
from .generalization_controls import SmallHeadNet,budget_batches
from .loss_controls import controlled_loss
from .subset_experiment import evaluate


from .stability_study import log
from .energy_factorization import DensityHeadNet

def train_one(root,data,features,weights,seed,arm,stamp):
    name=f"split{data['split_seed']}-{arm}-seed{seed}";folder=root/name;folder.mkdir(exist_ok=True)
    if (folder/'summary.json').exists():
        result=json.loads((folder/'summary.json').read_text());assert result['protocol_stamp']==stamp
        assert all((folder/f'{s}-predictions.csv').exists() for s in ('train','val'))
        return result
    seed_everything(seed);device=features.device
    model=(DensityHeadNet if arm=='factorized' else SmallHeadNet)(len(data['labels']));load_backbones(model,weights)
    initial=state_hash({k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))});model.to(device)
    def reject_points(*unused):raise AssertionError('Real pointcloud must not enter RGB study')
    hook=model.points.register_forward_pre_hook(reject_points)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.01)
    ids=[i for i,r in enumerate(data['rows']) if r['split']=='train']
    targets=torch.tensor([r['targets'] for r in data['rows']],device=device)
    labels=torch.tensor([r['label'] for r in data['rows']],device=device);scales=targets[ids].mean(0)
    history=[];orders=[];start=0;best=float('inf')
    if (folder/'last.pt').exists():
        saved=torch.load(folder/'last.pt',map_location=device,weights_only=False)
        assert saved['protocol_stamp']==stamp and saved['data_fingerprint']==data['fingerprint']
        missing,extra=model.load_state_dict(saved['model_without_frozen_backbones'],strict=False)
        assert not extra and all(k.startswith(('vit.','resnet.')) for k in missing)
        optimizer.load_state_dict(saved['optimizer']);restore_random_state(saved['random_state'])
        history=saved['history'];orders=saved['orders'];start=saved['epoch'];best=saved['best_score']
        log(f'恢复 {name}，已完成 {start}/50 轮。')
        del saved
    else:log(f'开始能量分解 {name}；训练 {len(ids)}、验证 {len(data["rows"])-len(ids)} 个实物。')
    for epoch in range(start,50):
        model.train();values=[];norms=[];order=[]
        for batch in budget_batches(ids,len(ids),seed+epoch):
            order.extend(batch);optimizer.zero_grad(set_to_none=True)
            loss,_=controlled_loss(model.predict_features(features[batch]),labels[batch],targets[batch],scales,
                                   'lower_cls')
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            optimizer.step();values.append(float(loss.detach()));norms.append(float(norm))
        assert len(order)==len(set(order))==len(ids);orders.append(order)
        train=evaluate_epoch(model,features,data,'train');val=evaluate_epoch(model,features,data,'val')
        means=scales.cpu().numpy();score=val['volume_mae_ml']/means[0]+val['energy_mae_kcal']/means[1]
        history.append({'epoch':epoch+1,'optimization_loss':float(np.mean(values)),
            'clipped_batch_fraction':float(np.mean(np.asarray(norms)>1)),'train_eval':train,'val_eval':val,'selection_score':float(score)})
        improved=score<best;best=min(best,float(score))
        state={'model_without_frozen_backbones':{k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))},
            'optimizer':optimizer.state_dict(),'random_state':random_state(),'epoch':epoch+1,'history':history,'orders':orders,
            'best_score':best,'protocol_stamp':stamp,'data_fingerprint':data['fingerprint'],'target_scales':scales}
        if improved:atomic_checkpoint(folder/'best.pt',state)
        atomic_checkpoint(folder/'last.pt',state);atomic_json(folder/'history.json',history)
        if (epoch+1)%10==0:log(f'{name}：{epoch+1}/50 轮，最低验证分数 {best:.5f}。')
    selected=torch.load(folder/'best.pt',map_location=device,weights_only=False)
    missing,extra=model.load_state_dict(selected['model_without_frozen_backbones'],strict=False)
    assert not extra and all(k.startswith(('vit.','resnet.')) for k in missing)
    result={'split_seed':data['split_seed'],'seed':seed,'arm':arm,'best_epoch':selected['epoch'],
        'protocol_stamp':stamp,'data_fingerprint':data['fingerprint'],'initialization_sha256':initial,
        'batch_order_sha256':fingerprint(orders),'clip_fraction':float(np.mean([h['clipped_batch_fraction'] for h in history])),
        'validation_score':history[selected['epoch']-1]['selection_score'],'test_evaluations':0}
    thresholds={name:np.quantile([data['rows'][i]['targets'][j] for i in ids],[.25,.5,.75]).tolist()
        for j,name in enumerate(('volume_ml','energy_kcal'))};tails={}
    for split in ('train','val'):
        result[split],predictions=evaluate(model,features,None,data,split,device);save_csv(folder/f'{split}-predictions.csv',predictions)
        if split=='val':
            for target,cuts in thresholds.items():
                for q in (0,3):
                    e=np.asarray([p[target]-p['true_'+target] for p in predictions if np.searchsorted(cuts,p['true_'+target],side='right')==q])
                    tails[target+f'_Q{q+1}']={'n':len(e),'mae':float(np.abs(e).mean()),'bias':float(e.mean())}
    result['validation_tails']=tails;atomic_json(folder/'summary.json',result)
    hook.remove()
    log(f'完成 {name}：选第 {result["best_epoch"]} 轮；验证 MAE {result["val"]["volume_mae_ml"]:.2f} mL / {result["val"]["energy_mae_kcal"]:.2f} kcal，Top1 {result["val"]["top1_known_classes"]*100:.2f}%。')
    return result

