"""Frozen RGB / paired depth / shuffled depth pilot and conditional output KD."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from torchvision.models import ViT_B_16_Weights,ResNet18_Weights
from .common import atomic_json,atomic_checkpoint,fingerprint,sha256,seed_everything,random_state,restore_random_state
from .compare_frozen_students import load_backbones,state_hash
from .compare_subset import save_csv
from .dataset import image_tensor
from .generalization_controls import SmallHeadNet,budget_batches
from .nutrition5k_pilot_data import ROOT,OUT
from .stability_study import log

RUN=Path('models/portionnet/runs/nutrition5k-pilot-v1')
SEEDS=(7,13,2023)


class PilotHead(nn.Module):
    def __init__(self):
        super().__init__();self.rgb=nn.Sequential(nn.Linear(1280,128),nn.ReLU())
        self.depth=nn.Sequential(nn.Linear(128,32),nn.ReLU())
        self.fusion=nn.Sequential(nn.Linear(160,128),nn.ReLU(),nn.Linear(128,5),nn.Softplus())
    def forward(self,rgb,depth):return self.fusion(torch.cat((self.rgb(rgb),self.depth(depth)),1))


def regression(logs,expected):return F.l1_loss(logs,expected)+F.huber_loss(logs,expected,delta=.5)


def metrics(logs,targets,ids,data):
    p=torch.expm1(logs).detach().cpu().numpy();y=targets[ids].cpu().numpy();e=p-y
    assert np.isfinite(p).all()
    return {name:{'mae':float(np.abs(e[:,i]).mean()),'rmse':float(np.sqrt(np.square(e[:,i]).mean())),
        'bias':float(e[:,i].mean())} for i,name in enumerate(data['targets'])}


def shuffled_depth(depth,data):
    result=depth.clone()
    for split in ('train','val'):
        ids=[i for i,r in enumerate(data['rows']) if r['split']==split]
        # Cyclic nonzero shift guarantees no fixed points and never crosses split.
        ordered=sorted(ids,key=lambda i:fingerprint({'dish_id':data['rows'][i]['dish_id'],'shuffle':833}))
        result[ordered]=depth[ordered[1:]+ordered[:1]]
    return result


def features(data,weights,device):
    path=RUN/'rgb-features.npy'
    if not path.exists():
        model=SmallHeadNet(92);load_backbones(model,weights);model.to(device).eval();values=[]
        with torch.no_grad():
            for start in range(0,len(data['rows']),16):
                images=[]
                for r in data['rows'][start:start+16]:
                    with Image.open(ROOT/'imagery'/r['dish_id']/'rgb.png') as im:images.append(image_tensor(im))
                values.append(model.encode(torch.stack(images).to(device)).cpu())
        np.save(path,torch.cat(values).numpy(),allow_pickle=False)
    return torch.from_numpy(np.load(path,allow_pickle=False)).to(device)


def trial(data,rgb,depth,seed,arm,stamp,teacher=None):
    folder=RUN/f'{arm}-seed{seed}';folder.mkdir(exist_ok=True)
    if (folder/'summary.json').exists():
        result=json.loads((folder/'summary.json').read_text());assert result['stamp']==stamp;return result
    seed_everything(seed);device=rgb.device;model=PilotHead().to(device);initial=state_hash(model.state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    targets=torch.tensor([r['targets'] for r in data['rows']],device=device,dtype=torch.float32)
    ids=[i for i,r in enumerate(data['rows']) if r['split']=='train'];val=[i for i,r in enumerate(data['rows']) if r['split']=='val']
    scales=targets[ids].mean(0);history=[];orders=[];best=float('inf');start=0
    use_depth=depth if arm=='rgbd' else shuffled_depth(depth,data) if arm=='shuffled' else torch.zeros_like(depth)
    teacher_logs=None
    if teacher is not None:
        source=RUN/f'rgbd-seed{seed}'/'best.pt';saved=torch.load(source,map_location=device,weights_only=False)
        assert saved['stamp']==stamp
        teacher_model=PilotHead().to(device);teacher_model.load_state_dict(saved['model']);teacher_model.eval().requires_grad_(False)
        teacher_logs=torch.zeros_like(targets)
        with torch.no_grad():teacher_logs[ids]=teacher_model(rgb[ids],depth[ids])
        atomic_json(folder/'teacher-provenance.json',{'path':str(source),'sha256':sha256(source),
            'cached_split':'train only','count':len(ids),'teacher_predictions_sha256':state_hash({'logs':teacher_logs[ids]})})
        del teacher_model,saved
    last=folder/'last.pt'
    if last.exists():
        saved=torch.load(last,map_location=device,weights_only=False);assert saved['stamp']==stamp
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);restore_random_state(saved['rng'])
        history=saved['history'];orders=saved['orders'];start=saved['epoch'];best=saved['score'];del saved
    log(f'Nutrition5k 开始 {arm}-seed{seed}，已完成 {start}/50 轮，训练{len(ids)}验证{len(val)}。')
    for epoch in range(start,50):
        model.train();order=[];losses=[]
        for batch in budget_batches(ids,len(ids),seed+epoch):
            order.extend(batch);optimizer.zero_grad(set_to_none=True);logs=model(rgb[batch],use_depth[batch])
            loss=regression(logs,torch.log1p(targets[batch]))
            if teacher_logs is not None:loss=loss+.1*regression(logs,teacher_logs[batch])
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optimizer.step();losses.append(float(loss.detach()))
        assert len(order)==len(set(order))==len(ids);orders.append(order);model.eval()
        with torch.no_grad():
            prediction=model(rgb,use_depth);train_m=metrics(prediction[ids],targets,ids,data);val_m=metrics(prediction[val],targets,val,data)
        score=val_m['energy_kcal']['mae']/float(scales[0])+val_m['mass_g']['mae']/float(scales[1])
        history.append({'epoch':epoch+1,'optimization_loss':float(np.mean(losses)),'train':train_m,'val':val_m,'score':score})
        improved=score<best;best=min(best,score)
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':random_state(),'epoch':epoch+1,
            'score':best,'history':history,'orders':orders,'stamp':stamp}
        if improved:atomic_checkpoint(folder/'best.pt',state)
        atomic_checkpoint(last,state);atomic_json(folder/'history.json',history)
        if (epoch+1)%10==0:log(f'Nutrition5k {arm}-seed{seed}: {epoch+1}/50，最佳验证分数{best:.4f}。')
    selected=torch.load(folder/'best.pt',map_location=device,weights_only=False);model.load_state_dict(selected['model']);model.eval()
    with torch.no_grad():prediction=model(rgb,use_depth)
    result={'seed':seed,'arm':arm,'stamp':stamp,'best_epoch':selected['epoch'],'initial_sha256':initial,'order_sha256':fingerprint(orders),
        'validation_score':selected['score'],'train':metrics(prediction[ids],targets,ids,data),'val':metrics(prediction[val],targets,val,data),
        'official_test_evaluations':0,'real_depth_input':arm in ('rgbd','shuffled')}
    for split,index in (('train',ids),('val',val)):
        p=torch.expm1(prediction[index]).detach().cpu().numpy();y=targets[index].cpu().numpy()
        save_csv(folder/f'{split}-predictions.csv',[{'dish_id':data['rows'][k]['dish_id'],
            **{name:float(p[j,i]) for i,name in enumerate(data['targets'])},
            **{'true_'+name:float(y[j,i]) for i,name in enumerate(data['targets'])}} for j,k in enumerate(index)])
    atomic_json(folder/'summary.json',result)
    log(f'Nutrition5k 完成 {arm}-seed{seed}，验证能量MAE {result["val"]["energy_kcal"]["mae"]:.2f} kcal，重量MAE {result["val"]["mass_g"]["mae"]:.2f} g。')
    return result


def external_baseline(data,rgb,weights):
    records=[];targets=torch.tensor([r['targets'] for r in data['rows']],device=rgb.device)
    for seed in SEEDS:
        path=Path(f'models/portionnet/runs/mfp3d-stability-study-v1/split42-lower_cls-seed{seed}/best.pt')
        model=SmallHeadNet(92);load_backbones(model,weights);model.to(rgb.device)
        state=torch.load(path,map_location=rgb.device,weights_only=False)
        missing,extra=model.load_state_dict(state['model_without_frozen_backbones'],strict=False)
        assert not extra and all(k.startswith(('vit.','resnet.')) for k in missing);model.eval()
        with torch.no_grad():logs=model.predict_features(rgb)[1];p=torch.expm1(logs)[:,1].cpu().numpy()
        truth=targets[:,0].cpu().numpy();records.append({'seed':seed,'checkpoint_sha256':sha256(path),'count':len(p),
            'energy_mae_kcal':float(np.abs(p-truth).mean()),'energy_bias_kcal':float((p-truth).mean()),
            'scope':'all pilot objects, cross-domain development diagnosis; not blind test'})
        save_csv(RUN/f'external-seed{seed}-predictions.csv',[{'dish_id':r['dish_id'],'true_energy_kcal':float(y),'energy_kcal':float(v)} for r,y,v in zip(data['rows'],truth,p)])
    atomic_json(RUN/'external-baseline.json',records);return records


def run():
    RUN.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=json.loads((OUT/'dataset.json').read_text());assert json.loads((OUT/'verification.json').read_text())['status']=='passed'
    weights={'vit':ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),'resnet':ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    rgb=features(data,weights,device);depth=torch.from_numpy(np.load(OUT/'depth-descriptors.npy')).to(device)
    assert rgb.shape==(len(data['rows']),1280) and depth.shape==(len(data['rows']),128)
    config={'date':'2026-11-17','data_fingerprint':data['fingerprint'],'protocol':'nutrition5k-pilot',
        'epochs':50,'seeds':list(SEEDS),'rgb_sha256':sha256(RUN/'rgb-features.npy'),'depth_sha256':sha256(OUT/'depth-descriptors.npy'),
        'source_sha256':sha256(Path(__file__)),'official_test_evaluations':0}
    stamp=fingerprint(config)
    if (RUN/'config.json').exists():assert json.loads((RUN/'config.json').read_text())==config
    else:atomic_json(RUN/'config.json',config)
    external=external_baseline(data,rgb,weights);records=[]
    for seed in SEEDS:
        for arm in ('rgb','rgbd','shuffled'):
            records.append(trial(data,rgb,depth,seed,arm,stamp));atomic_json(RUN/'progress.json',{'records':records})
    changes=[]
    for seed in SEEDS:
        a,b=[next(r for r in records if r['seed']==seed and r['arm']==arm) for arm in ('rgb','rgbd')]
        assert a['initial_sha256']==b['initial_sha256'] and a['order_sha256']==b['order_sha256']
        changes.append(b['validation_score']/a['validation_score']-1)
    energy=lambda arm:float(np.mean([r['val']['energy_kcal']['mae'] for r in records if r['arm']==arm]))
    passed=sum(c<0 for c in changes)>=2 and np.mean(changes)<=-.05 and energy('rgbd')<energy('rgb')
    log(f'Nutrition5k 深度教师门槛{"通过" if passed else "未通过"}：{sum(c<0 for c in changes)}/3改善，平均变化{np.mean(changes):+.2%}。')
    if passed:
        for seed in SEEDS:records.append(trial(data,rgb,depth,seed,'rgb_kd',stamp,teacher=True))
    atomic_json(RUN/'summary.json',{'status':'completed','records':records,'external_baseline':external,'teacher_gate':bool(passed),
        'teacher_relative_score_changes':changes,'official_test_evaluations':0})
    log(f'Nutrition5k 小批实验计算完成，共{len(records)}次训练，待独立核算。')


if __name__=='__main__':
    os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()));run()
