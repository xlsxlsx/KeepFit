"""Date-held-out RGB controls on visually reviewed, measured same-food additions."""

import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, read_json, seed_everything, sha256
from .compare_subset import save_csv
from .nutrition5k_item_context_external import encode_rgb
from .nutrition5k_item_measurements import verify_measurements
from .nutrition5k_item_weight import SEEDS
from .nutrition5k_item_weight_bias import individual_losses
from .stability_study import log


DATA = Path('research/portionnet/item-real-increments-v1/reviewed-manifest.json')
ZERO_PAIRS = Path('research/portionnet/item-context-external-v1/manifest.json')
RUN = Path('models/portionnet/runs/nutrition5k-item-real-increments-v1')
EPOCHS = (50, 100)
ENDPOINTS = ('rgb_absolute', 'rgb_absolute_delta', 'rgb_absolute_rank')
PAIRED = ('paired_rgb_delta', 'paired_rgb_ridge')
ARMS = {'median_endpoint': [0], 'median_increment': [0], **dict.fromkeys(ENDPOINTS, list(SEEDS)),
        'paired_rgb_delta': list(SEEDS), 'paired_rgb_ridge': [0]}
PAIR_COEFFICIENT = .5
WIDTH = 1280


def freeze_inputs(path):
    manifest = read_json(path)
    assert manifest['fingerprint'] == fingerprint({k: v for k, v in manifest.items() if k != 'fingerprint'})
    assert all(sha256(source) == digest for source, digest in manifest['sources_sha256'].items())
    assert manifest['official_test_evaluations'] == 0
    rows = []
    for r in manifest['rows']:
        if r['tier'] != 'adjacent' or r['review_status'] != 'confirmed':
            continue
        review = r['review']
        visibility = review.get('visibility')
        if visibility is None:
            visibility = 'both_visible' if review.get('before_target_visible') is True else 'trace_before'
        rows.append({**r, 'visual_stratum': 'both_visible' if visibility == 'both_visible' else 'trace_before'})
    dates = {r['date_group'] for r in rows}
    assert len(dates) >= 3 and len(rows) >= 4
    control = read_json(ZERO_PAIRS)
    assert control['fingerprint'] == fingerprint({k: v for k, v in control.items() if k != 'fingerprint'})
    placebos = [{**r, 'delta_g': 0., 'visual_stratum': 'unchanged_target'}
                for r in control['rows'] if r['review_status'] == 'confirmed' and r['date_group'] not in dates]
    assert len({r['pair_id'] for r in rows + placebos}) == len(rows + placebos)
    verify_measurements(rows + placebos)
    return rows, placebos


def load_rgb(rows):
    frames = {}
    for r in rows:
        for side in ('before', 'after'):
            dish = r[f'{side}_dish_id']
            proposed = (Path(r[f'{side}_rgb_path']), r[f'{side}_rgb_sha256'])
            assert sha256(proposed[0]) == proposed[1]
            if dish in frames:
                assert frames[dish][1] == proposed[1]
            else:
                frames[dish] = proposed
    vectors, checkpoints = encode_rgb(frames)
    rgb = torch.stack([torch.stack([vectors[r[f'{side}_dish_id']][:WIDTH] for side in ('before', 'after')])
                       for r in rows])
    return rgb, checkpoints


def endpoint_head():
    model = nn.Sequential(nn.Linear(WIDTH, 32), nn.Tanh(), nn.Linear(32, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def pair_head():
    # Odd activation and no bias make both swap sign and identical-input zero hold.
    return nn.Sequential(nn.Linear(WIDTH, 32, bias=False), nn.Tanh(), nn.Linear(32, 1, bias=False))


def endpoint_logs(model, x, prior):
    return (model(x).squeeze(-1) + prior.log1p()).clamp(0., math.log1p(4000.))


def optimize(arm, seed, x_train, y_train, x_eval, prior, delta_scale):
    seed_everything(seed)
    paired = arm == 'paired_rgb_delta'
    model = (pair_head() if paired else endpoint_head()).to(x_train.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    truth_delta = y_train[:, 1] - y_train[:, 0]
    traces, snapshots = [], {}
    for epoch in range(1, EPOCHS[-1] + 1):
        optimizer.zero_grad(set_to_none=True)
        if paired:
            signed = model(x_train[:, 1] - x_train[:, 0]).squeeze(-1)
            a = F.smooth_l1_loss(signed, truth_delta / delta_scale, beta=.2)
            b = a.new_zeros(())
        else:
            logs = endpoint_logs(model, x_train, prior)
            grams, log_loss, gram_loss = individual_losses(logs, y_train, prior)
            predicted_delta = grams[:, 1] - grams[:, 0]
            a = (log_loss + .5 * gram_loss).mean()
            b = a.new_zeros(())
            if arm == 'rgb_absolute_delta':
                b = F.smooth_l1_loss(predicted_delta / delta_scale, truth_delta / delta_scale, beta=.2)
            if arm == 'rgb_absolute_rank':
                margin = torch.minimum(truth_delta, truth_delta.new_tensor(10.))
                b = F.relu((margin - predicted_delta) / delta_scale).mean()
        loss = a + PAIR_COEFFICIENT * b
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        traces.append({'epoch': epoch, 'objective': float(loss.detach()), 'main_loss': float(a.detach()),
                       'auxiliary_loss': float(b.detach())})
        if epoch in EPOCHS:
            with torch.inference_mode():
                if paired:
                    difference = x_eval[:, 1] - x_eval[:, 0]
                    predictions = [model(v).squeeze(-1) * delta_scale for v in
                                   (difference, -difference, torch.zeros_like(difference))]
                    snapshots[epoch] = (None, *[v.cpu().numpy() for v in predictions])
                else:
                    grams = torch.expm1(endpoint_logs(model, x_eval, prior))
                    signed = grams[:, 1] - grams[:, 0]
                    snapshots[epoch] = (grams.cpu().numpy(), signed.cpu().numpy(), -signed.cpu().numpy(),
                                        torch.zeros_like(signed).cpu().numpy())
    return snapshots, traces, model.state_dict()


def paired_ridge(x_train, y_train, x_eval):
    diff = (x_train[:, 1] - x_train[:, 0]).cpu().numpy().astype(np.float64)
    query = (x_eval[:, 1] - x_eval[:, 0]).cpu().numpy().astype(np.float64)
    t = (y_train[:, 1] - y_train[:, 0]).cpu().numpy()
    gram = diff @ diff.T
    scale = max(float(np.diag(gram).mean()), 1e-9)
    coef = np.linalg.solve(gram / scale + .3 * np.eye(len(diff)), t)
    weights = diff.T @ coef / scale
    prediction = query @ weights
    return (None, prediction, -prediction, np.zeros(len(query))), torch.from_numpy(weights)


def fit_fold(rgb, truth, pairs, train, evaluate, fold_name, split, run, stamp):
    tensors = rgb[train]
    center = tensors.mean((0, 1))
    scale = tensors.std((0, 1), unbiased=False).clamp_min(.1)
    x_train = (tensors - center) / scale
    x_eval = (rgb[evaluate] - center) / scale
    y_train = truth[train]
    prior = y_train.flatten().quantile(.5).clamp_min(1.)
    delta_scale = (y_train[:, 1] - y_train[:, 0]).quantile(.5).clamp_min(5.)
    outputs, losses = [], []
    for arm, seeds in ARMS.items():
        for seed in seeds:
            trace, state = [], None
            if arm == 'median_endpoint':
                const = np.full((len(evaluate), 2), float(prior))
                zero = np.zeros(len(evaluate))
                snapshots = dict.fromkeys(EPOCHS, (const, zero, zero, zero))
            elif arm == 'median_increment':
                const = np.full(len(evaluate), float(delta_scale))
                snapshots = dict.fromkeys(EPOCHS, (None, const, const, const))
            elif arm == 'paired_rgb_ridge':
                values, state = paired_ridge(x_train, y_train, x_eval)
                snapshots = dict.fromkeys(EPOCHS, values)
            else:
                snapshots, trace, state = optimize(arm, seed, x_train, y_train, x_eval, prior, delta_scale)
            if fold_name == 'all_confirmed':
                atomic_checkpoint(run / f'{arm}-seed{seed}.pt', {
                    'arm': arm, 'seed': seed, 'weights': state, 'epochs': list(EPOCHS),
                    'center': center.cpu(), 'scale': scale.cpu(), 'prior': prior.cpu(), 'delta_scale': delta_scale.cpu(),
                    'config_fingerprint': stamp, 'scope': 'exploratory model; pair-only arms require two RGB images',
                })
            losses.extend({'arm': arm, 'seed': seed, 'fold': fold_name, **record} for record in trace)
            for epoch, (endpoints, delta, reverse, identical) in snapshots.items():
                assert np.isfinite(delta).all() and np.isfinite(reverse).all() and np.isfinite(identical).all()
                if arm != 'median_increment':
                    assert np.allclose(delta, -reverse, rtol=0, atol=1e-5)
                    assert np.allclose(identical, 0., rtol=0, atol=1e-6)
                if endpoints is not None:
                    assert np.isfinite(endpoints).all() and np.all(endpoints >= 0)
                for pos, i in enumerate(evaluate):
                    pair = pairs[i]
                    outputs.append({
                        'arm': arm, 'seed': seed, 'epoch': epoch, 'split': split, 'pair_id': pair['pair_id'],
                        'date_group': pair['date_group'], 'class_key': pair['class_key'],
                        'before_weight_g': pair['before_weight_g'], 'after_weight_g': pair['after_weight_g'],
                        'pred_before_g': float(endpoints[pos, 0]) if endpoints is not None else None,
                        'pred_after_g': float(endpoints[pos, 1]) if endpoints is not None else None,
                        'pred_delta_g': float(delta[pos]), 'pred_reverse_delta_g': float(reverse[pos]),
                        'pred_identical_delta_g': float(identical[pos]),
                    })
    return outputs, losses


def run(args):
    torch.set_num_threads(4)
    rows, placebos = freeze_inputs(args.manifest)
    pairs = rows + placebos
    features, encoder_checkpoint_hashes = load_rgb(pairs)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    features = features.to(device)
    truth = torch.tensor([[r['before_weight_g'], r['after_weight_g']] for r in pairs], dtype=torch.float32, device=device)
    dates = sorted({r['date_group'] for r in rows})
    folds = []
    for day in dates:
        train = [i for i, r in enumerate(rows) if r['date_group'] != day]
        test = [i for i, r in enumerate(rows) if r['date_group'] == day]
        assert len(train) >= 2 and test
        assert not {rows[i][f'{side}_dish_id'] for i in train for side in ('before', 'after')} & {
            rows[i][f'{side}_dish_id'] for i in test for side in ('before', 'after')}
        folds.append({'holdout_date': day, 'train_pair_ids': [rows[i]['pair_id'] for i in train],
                      'train_dates': sorted({rows[i]['date_group'] for i in train}),
                      'held_out_pair_ids': [rows[i]['pair_id'] for i in test]})
    config = {
        'arms': ARMS, 'epochs': list(EPOCHS), 'pairs': rows, 'placebos': placebos, 'folds': folds,
        'manifest_path': args.manifest.as_posix(), 'manifest_sha256': sha256(args.manifest),
        'placebo_manifest_sha256': sha256(ZERO_PAIRS), 'trainer_sha256': sha256(Path(__file__)),
        'encoder_sha256': encoder_checkpoint_hashes, 'official_test_evaluations': 0,
        'inputs': 'frozen 1280d full RGB descriptors; end mass predictions never read the other photo',
        'protocol': 'cross-food pooled pilot; chronological additions sampled without picture-derived fake mass',
        'training': 'full-batch AdamW; equal endpoint loss; delta add loss and order add loss fixed coefficient .5',
        'prior': 'train-fold pooled median endpoint grams and median measured positive delta as training-loss scale',
        'blind_increment_control': 'training fold median positive increase, regardless of RGB or frame order',
        'evaluation': 'outer leave-date-out for real pairs; separate previously audited unchanged target with disjoint dates',
    }
    args.run.mkdir(parents=True, exist_ok=False)
    atomic_json(args.run / 'config.json', config)
    stamp = fingerprint(config)
    log(f'同盘同食材增重实验开始，{len(rows)} 对实称变化、{len(dates)} 个采集日，另有 {len(placebos)} 对同重对照。')
    predictions, losses = [], []
    for fold in folds:
        day = fold['holdout_date']
        train = [i for i, r in enumerate(rows) if r['date_group'] != day]
        test = [i for i, r in enumerate(rows) if r['date_group'] == day]
        evaluated, history = fit_fold(features, truth, pairs, train, test, day, 'oof', args.run, stamp)
        predictions.extend(evaluated)
        losses.extend(history)
        log(f'同盘增重留出 {day} 完成，两轮检查点各 {len(test)} 项。')
    assert placebos
    evaluated, history = fit_fold(features, truth, pairs, list(range(len(rows))),
                                  list(range(len(rows), len(pairs))), 'all_confirmed', 'placebo', args.run, stamp)
    predictions.extend(evaluated)
    losses.extend(history)
    assert len(predictions) == len(pairs) * sum(map(len, ARMS.values())) * len(EPOCHS)
    assert len({(r['arm'], r['seed'], r['epoch'], r['pair_id']) for r in predictions}) == len(predictions)
    save_csv(args.run / 'pair-predictions.csv', predictions)
    save_csv(args.run / 'epoch-loss.csv', losses)
    atomic_json(args.run / 'summary.json', {
        'verified_prediction_rows': len(predictions), 'loss_rows': len(losses),
        'dates': dates, 'strata': dict(Counter(r['visual_stratum'] for r in rows)), 'official_test_evaluations': 0,
    })
    log(f'同盘增重完成，按日留出 {len(dates)} 折，已保存 {len(predictions)} 条固定轮次预测。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DATA)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--cpu', action='store_true')
    run(parser.parse_args())
