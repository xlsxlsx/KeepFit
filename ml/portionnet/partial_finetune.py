"""Paired last-ResNet-stage unfreezing, with fixed backbone BatchNorm statistics.

Only frozen ViT output and frozen ResNet layer3 activations are cached. The
trainable layer4 is executed outside SubsetNet.encode's no_grad context.
"""
import argparse
import json
import os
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
from .stability_study import log
from .subset_experiment import evaluate

PARENT=Path('models/portionnet/runs/mfp3d-stability-study-v1')


def configure(model,unfreeze):
    model.vit.requires_grad_(False);model.resnet.requires_grad_(False)
    model.resnet.layer4.requires_grad_(unfreeze)
    model.train()  # SubsetNet keeps both backbone modules in eval mode.
    assert not model.resnet.training and not model.vit.training


def encode_tail(model,vit,prefix):
    tail=model.resnet.layer4(prefix)
    return torch.cat((vit,model.resnet.avgpool(tail).flatten(1)),dim=1)


def portable_state(model):
    return {k:v for k,v in model.state_dict().items()
            if not k.startswith(('vit.','resnet.')) or k.startswith('resnet.layer4.')}


def restore_model(model,state):
    missing,extra=model.load_state_dict(state,strict=False)
    assert not extra and all(k.startswith(('vit.','resnet.')) and not k.startswith('resnet.layer4.') for k in missing)


def cached_prefix(root,data,weights,device):
    file=root/'development-resnet-layer3.npy'
    reference=torch.from_numpy(np.load(PARENT/'development-rgb-features.npy',allow_pickle=False)).to(device)
    carrier=SmallHeadNet(len(data['labels']));load_backbones(carrier,weights);carrier.to(device).eval()
    if not file.exists():
        images=[]
        with h5py.File('data/raw/metafood3d-mfp3d/train.h5','r') as h:
            for row in data['rows']:
                assert row['source']=='train'
                a=h['image'][row['index']].transpose(1,2,0)
                images.append(image_tensor(Image.fromarray(np.rint(np.clip(a,0,1)*255).astype('uint8'))))
        count=len(images)
        while len(images)%16:images.append(images[-1])
        values=[];res=carrier.resnet
        with torch.no_grad():
            for start in range(0,len(images),16):
                x=torch.stack(images[start:start+16]).to(device)
                x=res.maxpool(res.relu(res.bn1(res.conv1(x))))
                values.append(res.layer3(res.layer2(res.layer1(x))).cpu())
        np.save(file,torch.cat(values)[:count].numpy(),allow_pickle=False)
    prefix=torch.from_numpy(np.load(file,allow_pickle=False)).to(device)
    assert prefix.shape==(399,256,14,14) and torch.isfinite(prefix).all()
    with torch.no_grad():
        reconstructed=torch.cat([encode_tail(carrier,reference[i:i+16,:768],prefix[i:i+16]) for i in range(0,399,16)])
    error=float((reconstructed-reference).abs().max())
    torch.testing.assert_close(reconstructed,reference,rtol=1e-4,atol=1e-4)
    atomic_json(root/'prefix-verification.json',{'max_abs_reconstruction_error':error,
        'prefix_sha256':sha256(file),'shape':list(prefix.shape),'source':'train.h5 only','test_objects':0})
    del carrier
    return reference[:,:768],prefix


def current_features(model,vit,prefix):
    with torch.no_grad():return torch.cat([encode_tail(model,vit[i:i+16],prefix[i:i+16]) for i in range(0,len(vit),16)])


def train_one(root,data,vit,prefix,weights,seed,unfreeze,stamp):
    arm='layer4' if unfreeze else 'frozen';name=f'{arm}-seed{seed}';folder=root/name;folder.mkdir(exist_ok=True)
    if (folder/'summary.json').exists():
        saved=json.loads((folder/'summary.json').read_text());assert saved['protocol_stamp']==stamp
        return saved
    seed_everything(seed);device=vit.device
    model=SmallHeadNet(len(data['labels']));load_backbones(model,weights);configure(model,unfreeze);model.to(device)
    initial=state_hash(portable_state(model));tail_initial=state_hash(model.resnet.layer4.state_dict())
    bn_initial={k:v.detach().clone() for k,v in model.resnet.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    heads=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('resnet.')]
    groups=[{'params':heads,'lr':.001}]
    if unfreeze:groups.append({'params':list(model.resnet.layer4.parameters()),'lr':1e-5})
    optimizer=torch.optim.AdamW(groups,weight_decay=.01)
    ids=[i for i,r in enumerate(data['rows']) if r['split']=='train']
    labels=torch.tensor([r['label'] for r in data['rows']],device=device)
    targets=torch.tensor([r['targets'] for r in data['rows']],device=device);scales=targets[ids].mean(0)
    start=0;best=float('inf');history=[];orders=[];tail_gradient_steps=0
    if (folder/'last.pt').exists():
        state=torch.load(folder/'last.pt',map_location=device,weights_only=False)
        assert state['protocol_stamp']==stamp
        restore_model(model,state['model']);optimizer.load_state_dict(state['optimizer']);restore_random_state(state['random_state'])
        start=state['epoch'];best=state['best_score'];history=state['history'];orders=state['orders'];tail_gradient_steps=state['tail_gradient_steps']
        del state
        log(f'恢复局部微调 {name}，已完成 {start}/50 轮。')
    else:log(f'开始局部微调对照 {name}：分类权重 0.25；layer4 学习率 {1e-5 if unfreeze else 0}；BN 统计固定。')
    for epoch in range(start,50):
        model.train();losses=[];norms=[];order=[]
        for batch in budget_batches(ids,len(ids),seed+epoch):
            order.extend(batch);optimizer.zero_grad(set_to_none=True)
            features=encode_tail(model,vit[batch],prefix[batch])
            loss,_=controlled_loss(model.predict_features(features),labels[batch],targets[batch],scales,'lower_cls')
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward()
            gradients=[p.grad for p in model.resnet.layer4.parameters() if p.grad is not None]
            if unfreeze:
                assert gradients and all(torch.isfinite(g).all() for g in gradients)
                tail_gradient_steps+=1
            else:assert not gradients
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            optimizer.step();norms.append(float(norm));losses.append(float(loss.detach()))
        assert len(order)==len(set(order))==316;orders.append(order)
        features=current_features(model,vit,prefix)
        train=evaluate_epoch(model,features,data,'train');val=evaluate_epoch(model,features,data,'val')
        score=float(val['volume_mae_ml']/float(scales[0])+val['energy_mae_kcal']/float(scales[1]))
        history.append({'epoch':epoch+1,'optimization_loss':float(np.mean(losses)),
            'clipped_batch_fraction':float(np.mean(np.array(norms)>1)),'train_eval':train,'val_eval':val,'selection_score':score})
        improved=score<best;best=min(best,score)
        state={'model':portable_state(model),'optimizer':optimizer.state_dict(),'random_state':random_state(),
            'epoch':epoch+1,'history':history,'orders':orders,'best_score':best,'protocol_stamp':stamp,
            'data_fingerprint':data['fingerprint'],'target_scales':scales,'tail_gradient_steps':tail_gradient_steps}
        if improved:atomic_checkpoint(folder/'best.pt',state)
        atomic_checkpoint(folder/'last.pt',state);atomic_json(folder/'history.json',history)
        if (epoch+1)%10==0:log(f'局部微调 {name}：{epoch+1}/50 轮，最低验证分数 {best:.5f}。')
    assert tail_gradient_steps==(1000 if unfreeze else 0)
    for key,value in bn_initial.items():assert torch.equal(value,model.resnet.state_dict()[key]),'Backbone BN statistics changed'
    tail_final=state_hash(model.resnet.layer4.state_dict())
    assert (tail_initial!=tail_final)==unfreeze
    best_state=torch.load(folder/'best.pt',map_location=device,weights_only=False);restore_model(model,best_state['model'])
    features=current_features(model,vit,prefix)
    result={'arm':arm,'seed':seed,'best_epoch':best_state['epoch'],'protocol_stamp':stamp,'data_fingerprint':data['fingerprint'],
        'initialization_sha256':initial,'batch_order_sha256':fingerprint(orders),'layer4_initial_sha256':tail_initial,
        'layer4_final_sha256':tail_final,'tail_gradient_steps':tail_gradient_steps,'backbone_bn_statistics_unchanged':True,
        'validation_score':history[best_state['epoch']-1]['selection_score'],
        'clip_fraction':float(np.mean([h['clipped_batch_fraction'] for h in history])),'test_evaluations':0}
    thresholds=np.quantile(targets[ids].cpu().numpy(),.75,axis=0);tails={}
    for split in ('train','val'):
        result[split],pred=evaluate(model,features,None,data,split,device);save_csv(folder/f'{split}-predictions.csv',pred)
        if split=='val':
            for i,target in enumerate(('volume_ml','energy_kcal')):
                errors=np.array([p[target]-p['true_'+target] for p in pred if p['true_'+target]>=thresholds[i]])
                tails[target]={'n':len(errors),'mae':float(np.abs(errors).mean()),'bias':float(errors.mean())}
    result['validation_Q4']=tails;atomic_json(folder/'summary.json',result)
    log(f'完成局部微调 {name}：选第 {result["best_epoch"]} 轮，验证 MAE {result["val"]["volume_mae_ml"]:.2f} mL / {result["val"]["energy_mae_kcal"]:.2f} kcal，Top1 {result["val"]["top1_known_classes"]:.2%}。')
    return result


def run(args):
    root=args.output;root.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8)
    prior=json.loads((PARENT/'summary.json').read_text());assert prior['gate_passed']
    data=json.loads((PARENT/'dataset-split42.json').read_text())
    assert len(data['rows'])==399 and all(r['source']=='train' for r in data['rows'])
    assert sha256(Path('data/raw/metafood3d-mfp3d/train.h5'))==data['train_source_sha256']
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config={'date':'2026-11-15','arms':['frozen','layer4'],'seeds':[7,13,2023],'epochs':50,'updates':1000,
        'head_lr':.001,'layer4_lr':1e-5,'weight_decay':.01,'clip_grad_norm':1,'classification_weight':.25,'regression_weight':.1,
        'backbone_bn':'fixed running statistics; train layer4 affine parameters only in unfreezing arm',
        'data_fingerprint':data['fingerprint'],'test_evaluations':0,'augmentation':False,
        'selection':'val MAE volume/train mean + val MAE energy/train mean',
        'gate':'all 3 paired validation scores improve and mean relative improvement >=5%; then resplit replication',
        'limits':'split42 development experiment, not deployment or blind test',
        'source_hashes':{p.name:sha256(p) for p in (Path(__file__),Path('ml/portionnet/loss_controls.py'),Path('ml/portionnet/generalization_controls.py'))}}
    stamp=fingerprint(config)
    if (root/'config.json').exists():assert json.loads((root/'config.json').read_text())==config
    else:atomic_json(root/'config.json',config)
    weights={'vit':ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
        'resnet':ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    vit,prefix=cached_prefix(root,data,weights,device);records=[]
    for seed in (7,13,2023):
        a=train_one(root,data,vit,prefix,weights,seed,False,stamp);b=train_one(root,data,vit,prefix,weights,seed,True,stamp)
        assert a['initialization_sha256']==b['initialization_sha256'] and a['batch_order_sha256']==b['batch_order_sha256']
        records.extend((a,b));atomic_json(root/'progress.json',{'records':records,'completed':len(records)})
    paired=[]
    for seed in (7,13,2023):
        a,b=[next(r for r in records if r['seed']==seed and r['arm']==arm) for arm in ('frozen','layer4')]
        paired.append({'seed':seed,'relative_score_change':b['validation_score']/a['validation_score']-1,
            'volume_mae_change':b['val']['volume_mae_ml']-a['val']['volume_mae_ml'],
            'energy_mae_change':b['val']['energy_mae_kcal']-a['val']['energy_mae_kcal']})
    wins=sum(p['relative_score_change']<0 for p in paired);change=float(np.mean([p['relative_score_change'] for p in paired]))
    atomic_json(root/'summary.json',{'status':'completed','records':records,'paired_changes':paired,
        'gate_passed':wins==3 and change<=-.05,'test_evaluations':0})
    log(f'局部微调六次训练完成：{wins}/3 验证综合分数改善，平均变化 {change:+.2%}。待核算后决定后续。')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('models/portionnet/runs/mfp3d-partial-finetune-v1'))
    os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()));run(p.parse_args())
