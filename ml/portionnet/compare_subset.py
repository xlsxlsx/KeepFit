"""Paired-seed RGB / geometry without distillation / geometry-distillation study.

Keep the preflight data, architecture and selection rule; budget is configurable.
All validation and test inference uses RGB only. No test-driven tuning.
"""
import argparse
import csv
import json
import os
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torchvision.models import ViT_B_16_Weights, ResNet18_Weights

from .common import atomic_json, atomic_checkpoint, fingerprint, random_state, seed_everything, sha256
from .dataset import MergedBatchSampler
from .subset_experiment import prepare, load_arrays, evaluate
from .subset_model import SubsetNet, objective

ARMS = {'rgb': {'multimodal': False, 'distill_weight': 0.0},
        'geometry_no_distill': {'multimodal': True, 'distill_weight': 0.0},
        'geometry_distill': {'multimodal': True, 'distill_weight': 0.5}}
METRICS = ('volume_mae_ml', 'energy_mae_kcal', 'top1_known_classes')


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    canonical = json.loads(args.reference.read_text(encoding='utf-8'))
    data = prepare(args.raw, 42)
    assert data == canonical, 'Data or split differs from the preflight'
    atomic_json(output / 'dataset.json', data)
    config = {'seeds': args.seeds, 'epochs': args.epochs, 'batch_size': 16, 'lr': 0.001,
              'weight_decay': 0.01, 'clip_grad_norm': 1.0, 'split_seed': 42,
              'arms': ARMS, 'frozen_backbones': True, 'augmentation': False,
              'selection': 'RGB val volume MAE/train volume mean + energy MAE/train energy mean',
              'test_policy': '95 test samples; Top1 on 91 known-class samples only',
              'data_fingerprint': data['fingerprint'],
              'source_hashes': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}}
    atomic_json(output / 'config.json', config)
    atomic_json(output / 'environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(0) if device.type=='cuda' else None, 'device': str(device)})
    weights = {'vit': ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
               'resnet': ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    atomic_json(output / 'backbone-sources.json', {
        key: {'url': value.url} for key, value in
        [('vit', ViT_B_16_Weights.IMAGENET1K_V1), ('resnet', ResNet18_Weights.IMAGENET1K_V1)]})
    train_ids = [i for i,r in enumerate(data['rows']) if r['split']=='train']
    targets = torch.tensor([r['targets'] for r in data['rows']], device=device)
    labels = torch.tensor([r['label'] for r in data['rows']], device=device)
    target_mean = targets[train_ids].mean(0).cpu().numpy()
    records, features, points = [], None, None
    started = time.perf_counter()
    checks = {}
    for seed in args.seeds:
        initialization = None
        for arm, options in ARMS.items():
            print(f'START seed={seed} arm={arm} epochs={args.epochs}',flush=True)
            root = output / f'{arm}-seed{seed}'
            root.mkdir()
            seed_everything(seed)
            model = SubsetNet(len(data['labels']))
            model.vit.load_state_dict({k:v for k,v in weights['vit'].items() if not k.startswith('heads.')})
            model.resnet.load_state_dict({k:v for k,v in weights['resnet'].items() if not k.startswith('fc.')})
            # Hash the actual common trainable initialization, including BN buffers.
            state = {k:v for k,v in model.state_dict().items() if not k.startswith(('vit.', 'resnet.'))}
            import hashlib
            digest = hashlib.sha256()
            for key, value in sorted(state.items()):
                digest.update(key.encode())
                digest.update(value.numpy().tobytes())
            initial_hash = digest.hexdigest()
            if initialization is None:
                initialization = initial_hash
            assert initial_hash == initialization, 'Unpaired initialization'
            model.to(device)
            if features is None:
                _, features, points = load_arrays(args.raw, data, model, device, 16)
            atomic_json(root / 'config.json', {**config, 'seed': seed, 'arm': arm,
                        'initialization_sha256': initial_hash})
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                          lr=0.001, weight_decay=0.01)
            history, best, gradients, mode_counts = [], float('inf'), set(), Counter()
            point_calls = [0]
            hook = model.points.register_forward_hook(lambda *unused: point_calls.__setitem__(0,point_calls[0]+1))
            batch_orders = []
            for epoch in range(args.epochs):
                model.train()
                losses, epoch_order = [], []
                for step, local in enumerate(MergedBatchSampler(len(train_ids), 16, seed+epoch)):
                    batch = [train_ids[i] for i in local]
                    epoch_order.extend(batch)
                    multimodal = options['multimodal'] and (step % 10) < 7
                    mode_counts['multimodal' if multimodal else 'rgb_only'] += 1
                    optimizer.zero_grad(set_to_none=True)
                    outputs = model.predict_features(features[batch], points[batch] if multimodal else None, multimodal)
                    loss = objective(outputs, labels[batch], targets[batch], options['distill_weight'])
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite loss')
                    loss.backward()
                    for name in ('rgb','adapter','points','geometry','fusion','classifier','volume','energy'):
                        if any(p.grad is not None and p.grad.abs().sum()>0 for p in getattr(model,name).parameters()):
                            gradients.add(name)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                assert len(epoch_order)==len(set(epoch_order))==len(train_ids)
                batch_orders.append(epoch_order)
                val, _ = evaluate(model, features, points, data, 'val', device)
                score = val['volume_mae_ml']/target_mean[0] + val['energy_mae_kcal']/target_mean[1]
                history.append({'epoch':epoch+1, 'train_loss':float(np.mean(losses)),
                                'val_rgb_only':val, 'selection_score':float(score)})
                atomic_json(root/'history.json',history)
                checkpoint = {'model_without_frozen_backbones': {
                    k:v for k,v in model.state_dict().items() if not k.startswith(('vit.','resnet.'))},
                    'optimizer':optimizer.state_dict(), 'random_state':random_state(), 'epoch':epoch+1,
                    'seed':seed,'arm':arm,'data_fingerprint':data['fingerprint']}
                atomic_checkpoint(root/'last.pt',checkpoint)
                if score < best:
                    best = float(score)
                    atomic_checkpoint(root/'best.pt',checkpoint)
                if (epoch+1)%5==0:
                    print(json.dumps({'seed':seed,'arm':arm,'epoch':epoch+1,
                                      'train_loss':history[-1]['train_loss'],'val_score':float(score),
                                      'best_val_score':best}),flush=True)
            hook.remove()
            assert point_calls[0] == (14*args.epochs if options['multimodal'] else 0)
            assert ('points' in gradients) == options['multimodal']
            assert ('geometry' in gradients) == options['multimodal']
            checkpoint = torch.load(root/'best.pt',map_location=device,weights_only=False)
            missing, unexpected = model.load_state_dict(checkpoint['model_without_frozen_backbones'],strict=False)
            assert not unexpected and all(k.startswith(('vit.','resnet.')) for k in missing)
            train, _ = evaluate(model,features,points,data,'train',device)
            val, val_predictions = evaluate(model,features,points,data,'val',device)
            save_csv(root/'val-predictions.csv',val_predictions)
            test, predictions = evaluate(model,features,points,data,'test',device)
            save_csv(root/'test-predictions.csv',predictions)
            result = {'seed':seed,'arm':arm,'best_epoch':checkpoint['epoch'],
                      'train_rgb_only':train,'val_rgb_only':val,
                      'test_rgb_only':test,'gradient_modules':sorted(gradients),'point_calls':point_calls[0],
                      'initialization_sha256':initial_hash,'batch_order_sha256':fingerprint(batch_orders),
                      'modes':dict(mode_counts)}
            atomic_json(root/'summary.json',result)
            records.append(result)
            checks[f'{arm}-{seed}'] = (initial_hash, fingerprint(batch_orders))
            print(json.dumps(result),flush=True)
            del model,optimizer,checkpoint
    for seed in args.seeds:
        assert len({checks[f'{arm}-{seed}'] for arm in ARMS})==1
    aggregate = {}
    for arm in ARMS:
        aggregate[arm] = {metric:{'mean':statistics.mean(r['test_rgb_only'][metric] for r in records if r['arm']==arm),
                                'sample_sd':statistics.stdev(r['test_rgb_only'][metric] for r in records if r['arm']==arm)}
                          for metric in METRICS}
    deltas = []
    for seed in args.seeds:
        matching = {r['arm']:r for r in records if r['seed']==seed}
        for comparator in ('rgb','geometry_no_distill'):
            deltas.append({'seed':seed,'difference':'geometry_distill minus '+comparator,
                           **{metric:matching['geometry_distill']['test_rgb_only'][metric]-matching[comparator]['test_rgb_only'][metric]
                              for metric in METRICS}})
    # A training-only constant baseline helps interpret absolute regression errors.
    test_targets=targets[[i for i,r in enumerate(data['rows']) if r['split']=='test']].cpu().numpy()
    median=np.median(targets[train_ids].cpu().numpy(),axis=0)
    baseline=np.abs(test_targets-median).mean(0)
    summary={'status':'completed','aggregate_test_rgb_only':aggregate,'paired_differences':deltas,
             'split_counts':data['split_counts'],'seeds':args.seeds,'epochs':args.epochs,
             'train_median_baseline':{'volume_mae_ml':float(baseline[0]),'energy_mae_kcal':float(baseline[1])},
             'paired_initialization_and_batches_verified':True,'seconds':time.perf_counter()-started,
             'limitations':[f'{args.epochs} epochs, frozen backbones, no augmentation, small fixed split',
                            '3 seeds do not establish statistical significance',
                            'geometry_distill vs RGB includes both multimodal training and distillation',
                            'geometry_distill vs geometry_no_distill isolates added distillation loss',
                            'shape-only geometry; unknown absolute units; not full paper reproduction']}
    atomic_json(output/'summary.json',summary)
    save_csv(output/'paired-differences.csv',deltas)
    print('COMPARISON COMPLETE',output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=Path('data/raw/metafood3d-mfp3d'))
    parser.add_argument('--reference',type=Path,default=Path('models/portionnet/runs/mfp3d-gt-subset-preflight-v1/dataset.json'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[7,13,2023])
    parser.add_argument('--epochs',type=int,default=3)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or len(args.seeds)<2:
        parser.error('At least two unique paired seeds are required')
    if args.epochs<1:
        parser.error('epochs must be positive')
    os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()))
    compare(args)
