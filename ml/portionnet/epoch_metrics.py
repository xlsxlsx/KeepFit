"""End-of-epoch RGB metrics in evaluation mode, independent of training batches."""
import numpy as np
import torch
from torch.nn import functional as F


def summarize(logits,logs,amounts,labels,targets):
    """Losses use log1p space; MAE/RMSE/bias use physical target units."""
    if not all(torch.isfinite(x).all() for x in (logits,logs,amounts,targets)):
        raise ValueError('Nonfinite metric inputs')
    if logits.ndim!=2 or logs.shape!=targets.shape or amounts.shape!=targets.shape or logs.shape[1]!=2:
        raise ValueError('Invalid metric tensor shapes')
    known=labels>=0
    classification=F.cross_entropy(logits[known],labels[known],label_smoothing=.05).item() if known.any() else None
    accuracy=(logits[known].argmax(1)==labels[known]).float().double().mean().item() if known.any() else None
    expected=torch.log1p(targets)
    l1=(logs-expected).abs().double().mean(0)
    huber=F.huber_loss(logs,expected,delta=.5,reduction='none').double().mean(0)
    regression=float((l1+huber).mean())
    error=amounts.double().numpy()-targets.double().numpy()
    result={'count':len(labels),'known_class_count':int(known.sum()),'top1_known_classes':accuracy,
            'classification_ce_smoothed':classification,'regression_log_loss':regression,
            'task_eval_loss':classification+.1*regression if classification is not None else None}
    for i,(name,unit) in enumerate([('volume','ml'),('energy','kcal')]):
        result.update({f'{name}_mae_{unit}':float(np.abs(error[:,i]).mean()),
                       f'{name}_rmse_{unit}':float(np.sqrt(np.square(error[:,i]).mean())),
                       f'{name}_bias_{unit}':float(error[:,i].mean()),
                       f'{name}_log_l1':float(l1[i]),f'{name}_log_huber':float(huber[i]),
                       f'{name}_log_loss':float(l1[i]+huber[i])})
    return result


def evaluate_epoch(model,features,data,split):
    ids=[i for i,r in enumerate(data['rows']) if r['split']==split]
    was_training=model.training
    model.eval()
    logits_all=[];logs_all=[];amounts_all=[]
    try:
        with torch.no_grad():
            for start in range(0,len(ids),16):
                batch=ids[start:start+16]
                logits,logs,_,_=model.predict_features(features[batch])
                logits_all.append(logits.cpu());logs_all.append(logs.cpu())
                amounts_all.append(torch.expm1(logs).cpu())
        return summarize(torch.cat(logits_all),torch.cat(logs_all),torch.cat(amounts_all),
            torch.tensor([data['rows'][i]['label'] for i in ids]),
            torch.tensor([data['rows'][i]['targets'] for i in ids]))
    finally:
        model.train(was_training)
