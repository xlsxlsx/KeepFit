"""Training snapshot from nutrition5k_pilot.trial; only depth selection differs."""
import json
import numpy as np
import torch
from .nutrition5k_pilot import PilotHead,regression,metrics
from .common import atomic_json,atomic_checkpoint,fingerprint,seed_everything,random_state,restore_random_state,sha256
from .compare_frozen_students import state_hash
from .compare_subset import save_csv
from .generalization_controls import budget_batches
from .stability_study import log
from .nutrition5k_depth_controls import RUN

def trial(data,rgb,depth,seed,arm,stamp,teacher=None):
    folder=RUN/f'{arm}-seed{seed}';folder.mkdir(exist_ok=True)
    if (folder/'summary.json').exists():
        result=json.loads((folder/'summary.json').read_text());assert result['stamp']==stamp;return result
    seed_everything(seed);device=rgb.device;model=PilotHead().to(device);initial=state_hash(model.state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    targets=torch.tensor([r['targets'] for r in data['rows']],device=device,dtype=torch.float32)
    ids=[i for i,r in enumerate(data['rows']) if r['split']=='train'];val=[i for i,r in enumerate(data['rows']) if r['split']=='val']
    scales=targets[ids].mean(0);history=[];orders=[];best=float('inf');start=0
    use_depth=torch.zeros_like(depth) if arm=='rgb' else depth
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
        'official_test_evaluations':0,'real_depth_input':arm!='rgb'}
    for split,index in (('train',ids),('val',val)):
        p=torch.expm1(prediction[index]).detach().cpu().numpy();y=targets[index].cpu().numpy()
        save_csv(folder/f'{split}-predictions.csv',[{'dish_id':data['rows'][k]['dish_id'],
            **{name:float(p[j,i]) for i,name in enumerate(data['targets'])},
            **{'true_'+name:float(y[j,i]) for i,name in enumerate(data['targets'])}} for j,k in enumerate(index)])
    atomic_json(folder/'summary.json',result)
    log(f'Nutrition5k 完成 {arm}-seed{seed}，验证能量MAE {result["val"]["energy_kcal"]["mae"]:.2f} kcal，重量MAE {result["val"]["mass_g"]["mae"]:.2f} g。')
    return result

