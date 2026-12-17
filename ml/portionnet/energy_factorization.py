"""Same-capacity direct-energy versus predicted-volume times density study."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import ViT_B_16_Weights,ResNet18_Weights
from .common import atomic_json,fingerprint,sha256
from .generalization_controls import SmallHeadNet
from .stability_study import log

PARENT=Path('models/portionnet/runs/mfp3d-stability-study-v1')


def log_physical_volume(log1p_volume):
    # Stable log(expm1(t)); floor only guards underflow of softplus at t=0.
    t=log1p_volume.clamp_min(1e-8)
    return t+torch.log(-torch.expm1(-t))


class DensityEnergy(nn.Sequential):
    def forward(self,x):
        log_density=super().forward(x)
        # Parent applies softplus: log1p(V*exp(log_density)). No true V input.
        return log_density+log_physical_volume(x[:,-1:])


class DensityHeadNet(SmallHeadNet):
    def __init__(self,classes):
        super().__init__(classes)
        # Reuse original layer instances: no new parameters or RNG draws.
        self.energy=DensityEnergy(*self.energy.children())


def gate(records,split_seed):
    pairs=[]
    for seed in (7,13,2023):
        a,b=[next(r for r in records if r['split_seed']==split_seed and r['seed']==seed and r['arm']==arm) for arm in ('direct','factorized')]
        assert a['initialization_sha256']==b['initialization_sha256'] and a['batch_order_sha256']==b['batch_order_sha256']
        pairs.append({'split_seed':split_seed,'seed':seed,'relative_score_change':b['validation_score']/a['validation_score']-1,
            'volume_mae_change':b['val']['volume_mae_ml']-a['val']['volume_mae_ml'],
            'energy_mae_change':b['val']['energy_mae_kcal']-a['val']['energy_mae_kcal']})
    direct=[r for r in records if r['split_seed']==split_seed and r['arm']=='direct']
    factor=[r for r in records if r['split_seed']==split_seed and r['arm']=='factorized']
    volume_ratio=np.mean([r['val']['volume_mae_ml'] for r in factor])/np.mean([r['val']['volume_mae_ml'] for r in direct])
    energy_ratio=np.mean([r['val']['energy_mae_kcal'] for r in factor])/np.mean([r['val']['energy_mae_kcal'] for r in direct])
    mean_change=float(np.mean([p['relative_score_change'] for p in pairs]));wins=sum(p['relative_score_change']<0 for p in pairs)
    return {'split_seed':split_seed,'pairs':pairs,'wins':wins,'mean_relative_score_change':mean_change,
        'volume_mae_ratio':float(volume_ratio),'energy_mae_ratio':float(energy_ratio),
        'passed':bool(wins==3 and mean_change<=-.05 and energy_ratio<1 and volume_ratio<=1.02)}


def run(args):
    from .energy_trial import train_one
    root=args.output;root.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8)
    config={'date':'2026-11-15','arms':['direct','factorized'],'seeds':[7,13,2023],'epochs':50,
        'split_policy':'42 first; run 73 and 101 only if predeclared gate passes on 42',
        'gate':'3/3 score wins, mean relative score <= -5%, energy mean improves, volume mean <= +2%',
        'loss':'0.25 CE + 0.1 log regression; no auxiliary density loss','density_unit':'kcal/mL; not kcal/g',
        'density_parameterization':'log1p(E)=softplus(log(expm1(pred_log1pV))+raw_log_density); predicted volume only',
        'volume_log_floor':1e-8,'lr':.001,'weight_decay':.01,'clip_grad_norm':1,'augmentation':False,
        'test_evaluations':0,'limits':'overlapping development splits, not blind test; fixed pretrained RGB backbones',
        'feature_sha256':sha256(PARENT/'development-rgb-features.npy'),
        'source_hashes':{p.name:sha256(p) for p in (Path(__file__),Path('ml/portionnet/energy_trial.py'),Path('ml/portionnet/generalization_controls.py'),Path('ml/portionnet/loss_controls.py'),Path('ml/portionnet/subset_model.py'))}}
    stamp=fingerprint(config)
    if (root/'config.json').exists():assert json.loads((root/'config.json').read_text())==config,'Use a new output for changed protocol'
    else:atomic_json(root/'config.json',config)
    features=torch.from_numpy(np.load(PARENT/'development-rgb-features.npy',allow_pickle=False)).to('cuda' if torch.cuda.is_available() else 'cpu')
    assert features.shape==(399,1280) and torch.isfinite(features).all()
    weights={'vit':ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
        'resnet':ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    records=[];gates=[];reproduced=[]
    for split_seed in (42,73,101):
        if split_seed!=42 and not gates[0]['passed']:break
        data=json.loads((PARENT/f'dataset-split{split_seed}.json').read_text())
        assert fingerprint({k:v for k,v in data.items() if k!='fingerprint'})==data['fingerprint']
        assert len(data['rows'])==399 and all(r['source']=='train' for r in data['rows'])
        atomic_json(root/f'dataset-split{split_seed}.json',data)
        for seed in (7,13,2023):
            a=train_one(root,data,features,weights,seed,'direct',stamp)
            old=PARENT/f'split{split_seed}-lower_cls-seed{seed}'
            current=root/f'split{split_seed}-direct-seed{seed}'
            assert json.loads((old/'history.json').read_text())==json.loads((current/'history.json').read_text()),'Direct trajectory does not reproduce reference'
            previous=json.loads((old/'summary.json').read_text())
            assert a['train']==previous['train'] and a['val']==previous['val']
            reproduced.append(current.name)
            b=train_one(root,data,features,weights,seed,'factorized',stamp)
            records.extend((a,b));atomic_json(root/'progress.json',{'completed':len(records),'records':records})
        result=gate(records,split_seed);gates.append(result)
        log(f'能量分解划分 {split_seed} 完成：{result["wins"]}/3 配对改善，分数平均变化 {result["mean_relative_score_change"]:+.2%}，门槛{"通过" if result["passed"] else "未通过"}。')
    atomic_json(root/'summary.json',{'status':'completed','records':records,'gates':gates,
        'direct_trajectory_reproduced':reproduced,'test_evaluations':0,'replication_triggered':gates[0]['passed']})
    log(f'本批能量分解计算结束，共 {len(records)} 次训练，开始独立核算并形成报告。')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('models/portionnet/runs/mfp3d-energy-factorization-v1'))
    os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()));run(p.parse_args())
