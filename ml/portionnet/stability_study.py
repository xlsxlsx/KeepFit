"""Resplit stability and global-loss-scale controls with resumable logging."""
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

SPLITS=(42,73,101)
SEEDS=(7,13,2023)
JOURNAL=Path('models/portionnet/experiments.log')


def log(message):
    print(message,flush=True)
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL.open('a',encoding='utf-8') as f:f.write('\n- '+message+'\n')


def development_split(parent,seed):
    rows=[{**r,'split':'train'} for r in parent['rows'] if r['source']=='train']
    rng=random.Random(seed)
    for name in sorted({r['class_name'] for r in rows}):
        members=[r for r in rows if r['class_name']==name]
        if len(members)>=3:rng.choice(members)['split']='val'
    assert len({r['object_id'] for r in rows})==len(rows)
    assert {r['class_name'] for r in rows if r['split']=='val'}<={r['class_name'] for r in rows if r['split']=='train'}
    result={'profile':'author-train-development-resplit','parent_fingerprint':parent['fingerprint'],
        'split_seed':seed,'rows':rows,'labels':parent['labels'],'train_source_sha256':parent['sources']['train']}
    result['fingerprint']=fingerprint(result)
    return result


def dev_features(raw,data,weights,device):
    carrier=SmallHeadNet(len(data['labels']));load_backbones(carrier,weights);carrier.to(device).eval()
    images=[]
    with h5py.File(raw/'train.h5','r') as source:
        for row in data['rows']:
            assert row['source']=='train'
            a=source['image'][row['index']].transpose(1,2,0)
            images.append(image_tensor(Image.fromarray(np.rint(np.clip(a,0,1)*255).astype('uint8'))))
    count=len(images)
    while len(images)%16:images.append(images[-1])
    images=torch.stack(images);features=[]
    with torch.no_grad():
        for i in range(0,len(images),16):features.append(carrier.encode(images[i:i+16].to(device)).cpu())
    del carrier
    return torch.cat(features)[:count].to(device)


def train_one(root,data,features,weights,seed,arm,stamp):
    name=f"split{data['split_seed']}-{arm}-seed{seed}";folder=root/name;folder.mkdir(exist_ok=True)
    if (folder/'summary.json').exists():
        result=json.loads((folder/'summary.json').read_text());assert result['protocol_stamp']==stamp
        assert all((folder/f'{s}-predictions.csv').exists() for s in ('train','val'))
        return result
    seed_everything(seed);device=features.device
    model=SmallHeadNet(len(data['labels']));load_backbones(model,weights)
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
    else:log(f'开始 {name}；训练 {len(ids)}、验证 {len(data["rows"])-len(ids)} 个实物。')
    for epoch in range(start,50):
        model.train();values=[];norms=[];order=[]
        for batch in budget_batches(ids,len(ids),seed+epoch):
            order.extend(batch);optimizer.zero_grad(set_to_none=True)
            loss,_=controlled_loss(model.predict_features(features[batch]),labels[batch],targets[batch],scales,
                                   'lower_cls' if arm=='rescaled_low' else arm)
            if arm=='rescaled_low':loss=loss*(1.1/.35)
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


def run(args):
    root=args.output;root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parent=json.loads(Path('models/portionnet/runs/mfp3d-loss-controls-v1/dataset.json').read_text())
    assert fingerprint({k:v for k,v in parent.items() if k!='fingerprint'})==parent['fingerprint']
    assert sha256(args.raw/'train.h5')==parent['sources']['train']
    config={'date':'2026-11-15','split_seeds':list(SPLITS),'model_seeds':list(SEEDS),'epochs':50,'arms':['baseline','lower_cls'],
        'stage2':'split42 rescaled_low = lower_cls * (1.1/.35)',
        'source':'399 valid author train objects only; original 95 test objects excluded from features, training and evaluation',
        'limits':'development sensitivity study, not new blind test; validation objects overlap across resplits',
        'gate':'at least 6/9 paired validation-score improvements and mean relative improvement >=5%',
        'source_hashes':{p.name:sha256(p) for p in [Path(__file__),Path('ml/portionnet/loss_controls.py'),Path('ml/portionnet/generalization_controls.py')]}}
    stamp=fingerprint(config)
    if (root/'config.json').exists():assert json.loads((root/'config.json').read_text())==config,'Configuration changed; use new directory'
    else:atomic_json(root/'config.json',config)
    splits={s:development_split(parent,s) for s in SPLITS}
    assert splits[42]['rows']==[r for r in parent['rows'] if r['source']=='train']
    for s,d in splits.items():
        assert len(d['rows'])==399 and sum(r['split']=='train' for r in d['rows'])==316
        atomic_json(root/f'dataset-split{s}.json',d)
    weights={'vit':ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
             'resnet':ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    feature_path=root/'development-rgb-features.npy'
    if not feature_path.exists():np.save(feature_path,dev_features(args.raw,splits[42],weights,device).cpu().numpy(),allow_pickle=False)
    features=torch.from_numpy(np.load(feature_path,allow_pickle=False)).to(device)
    assert features.shape==(399,1280) and torch.isfinite(features).all()
    records=[]
    for split_seed in SPLITS:
        for seed in SEEDS:
            pair=[train_one(root,splits[split_seed],features,weights,seed,arm,stamp) for arm in ('baseline','lower_cls')]
            assert pair[0]['initialization_sha256']==pair[1]['initialization_sha256']
            assert pair[0]['batch_order_sha256']==pair[1]['batch_order_sha256']
            records.extend(pair);atomic_json(root/'progress.json',{'records':records,'completed':len(records),'stage':'resplits'})
    deltas=[]
    for split_seed in SPLITS:
        for seed in SEEDS:
            pair={r['arm']:r for r in records if r['split_seed']==split_seed and r['seed']==seed}
            a=pair['baseline'];b=pair['lower_cls']
            deltas.append({'split_seed':split_seed,'seed':seed,
                'relative_score_change':b['validation_score']/a['validation_score']-1,
                'volume_mae_change':b['val']['volume_mae_ml']-a['val']['volume_mae_ml'],
                'energy_mae_change':b['val']['energy_mae_kcal']-a['val']['energy_mae_kcal']})
    wins=sum(r['relative_score_change']<0 for r in deltas);mean_change=float(np.mean([r['relative_score_change'] for r in deltas]))
    gate=wins>=6 and mean_change<=-.05
    log(f'阶段一完成：验证综合分数 {wins}/9 配对改善，平均相对变化 {mean_change*100:+.2f}%；候选门槛 {"通过" if gate else "未通过"}，不作显著性声明。')
    for seed in SEEDS:
        records.append(train_one(root,splits[42],features,weights,seed,'rescaled_low',stamp))
        atomic_json(root/'progress.json',{'records':records,'completed':len(records),'stage':'loss_scale'})
    atomic_json(root/'summary.json',{'status':'completed','records':records,'paired_changes':deltas,
        'gate_passed':gate,'score_improvement_pairs':wins,'mean_relative_score_change':mean_change,'test_evaluations':0})
    log('本轮两阶段计算完成，共 21 次训练；开始核算指标并生成结论。')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw/metafood3d-mfp3d'))
    p.add_argument('--output',type=Path,default=Path('models/portionnet/runs/mfp3d-stability-study-v1'))
    a=p.parse_args();os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()));run(a)
