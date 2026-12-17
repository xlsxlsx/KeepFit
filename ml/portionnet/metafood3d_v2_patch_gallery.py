"""Match one RGB to distinct training foods using local texture and local size slopes."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import metafood3d_v2_seed7_moge_capacity as visual
from . import metafood3d_v2_selective_heat_guard as strong
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-local-patch-gallery-v1')
RANKINGS = ('global', 'local')
VOTES = ('quantity', 'size-slope', 'physical-slope')
SEEDS = (7, 53)
STRENGTHS = (.125, .25, .5, .75)


@torch.inference_mode()
def extract(data, ids, device):
    frames = data.view_indices[ids].ravel()
    cache = data.rgb_cache()
    result, valid = [], []
    for start in range(0, len(frames), 80):
        rgb = torch.as_tensor(cache[frames[start:start + 80]], device=device).permute(0, 3, 1, 2).float() / 255.
        foreground = (rgb.amax(1, keepdim=True) > 2. / 255.).float()
        # Canonicalize only the patch descriptors. Area retains its original-image units.
        mask = foreground[:, 0].bool()
        yy, xx = mask.any(2), mask.any(1)
        coord = torch.arange(rgb.shape[-1], device=device)[None]
        low_x = torch.where(xx, coord, rgb.shape[-1]).amin(1)
        high_x = torch.where(xx, coord, -1).amax(1)
        low_y = torch.where(yy, coord, rgb.shape[-2]).amin(1)
        high_y = torch.where(yy, coord, -1).amax(1)
        t = torch.linspace(0., 1., 96, device=device)[None]
        x = (low_x[:, None] + t * (high_x - low_x)[:, None]) / (rgb.shape[-1] - 1) * 2 - 1
        y = (low_y[:, None] + t * (high_y - low_y)[:, None]) / (rgb.shape[-2] - 1) * 2 - 1
        grid = torch.stack((x[:, None].expand(-1, 96, -1), y[:, :, None].expand(-1, -1, 96)), -1)
        source = F.grid_sample(torch.cat((rgb, foreground), 1), grid, align_corners=True)
        rgb, mass = source[:, :3], source[:, 3:4]
        # Suppress silhouette edges during filtering by normalizing the local support.
        color = rgb / mass.clamp_min(.05)
        gray = color.mean(1, keepdim=True)
        features = [color, color.square(), color - gray]
        for size in (3, 7, 15):
            smooth = F.avg_pool2d(rgb, size, 1, size // 2) / F.avg_pool2d(mass, size, 1, size // 2).clamp_min(.05)
            features.append((color - smooth).abs())
        coverage = F.avg_pool2d(mass, 24)
        values = F.avg_pool2d(torch.cat(features, 1) * mass, 24) / coverage.clamp_min(.02)
        result.append(values.flatten(2).transpose(1, 2).cpu().numpy())
        valid.append((coverage.flatten(1) >= .15).cpu().numpy())
    return (np.concatenate(result).reshape(len(ids), VIEWS, 16, -1),
            np.concatenate(valid).reshape(len(ids), VIEWS, 16))


def summarize(values, weights):
    order = values.argsort(axis=1)
    sorted_weights = np.take_along_axis(weights, order, axis=1)
    position = (np.cumsum(sorted_weights, axis=1) < .5).sum(1, keepdims=True)
    return np.take_along_axis(values, np.take_along_axis(order, position, 1), 1)[:, 0]


def vote(score, log_area, targets, query_area, count):
    order = np.argsort(-score, axis=1)[:, :count]
    rows = np.arange(len(score))[:, None]
    values = targets[rows, order]
    area = log_area[rows, order]
    s = score[rows, order]
    w = np.exp(2. * (s - s[:, :1]) / (s[:, :1] - s[:, -1:]).clip(.04))
    w /= w.sum(1, keepdims=True)
    diff = (query_area[:, None] - area).clip(-1.6, 1.6)
    area_delta = area - (w * area).sum(1, keepdims=True)
    var = (w * area_delta ** 2).sum(1)
    output = {name: [] for name in VOTES}
    for j in range(2):
        y = values[..., j]
        # A local slope is allowed to flatten when the photographs have been rescaled.
        cov = (w * area_delta * (y - (w * y).sum(1, keepdims=True))).sum(1)
        beta = (cov / (var + .09)).clip(-.4, 1.5)
        for key, slope in zip(VOTES, (0., beta[:, None], 1.5), strict=True):
            log = summarize(y + slope * diff, w)
            output[key].append(np.expm1(log.clip(0., 9.4)))
    return {k: np.stack(v, 1) for k, v in output.items()}


@torch.inference_mode()
def match(data, known, sharp, masks, outline, fit, query, slots, device):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('A held food entered the training gallery.')
    i, j = query[:, None], slots
    a = []
    b = []
    for feature in known:
        center = feature[fit].mean((0, 1))
        a.append(F.normalize(torch.as_tensor(feature[fit] - center, device=device), dim=-1).flatten(0, 1).T.contiguous())
        b.append(F.normalize(torch.as_tensor(feature[i, j] - center, device=device), dim=-1).flatten(0, 1))
    scale = sharp[fit][masks[fit]].std(0).clip(.012)
    gallery = torch.as_tensor(sharp[fit] / scale, device=device)
    gallery_mask = torch.as_tensor(masks[fit], device=device)
    q = torch.as_tensor((sharp[i, j] / scale).reshape(-1, 16, len(scale)), device=device)
    q_mask = torch.as_tensor(masks[i, j].reshape(-1, 16), device=device)
    qa = outline[i, j, 0].ravel()
    gold = np.log1p(data.targets[fit].astype(np.float64))
    values = {}
    for start in range(0, len(q), 32):
        sl = slice(start, start + 32)
        sim = sum(w * (x[sl] @ y) for w, x, y in zip((.5, .25, .25), b, a, strict=True))
        sim, view_ids = sim.reshape(-1, len(fit), VIEWS).topk(2, dim=2)
        _, donors = sim[:, :, 0].topk(32, dim=1)
        rows = torch.arange(len(donors), device=device)[:, None]
        scores = sim[rows, donors]
        chosen_views = view_ids[rows, donors]
        donor_ids = donors[:, :, None].expand_as(chosen_views)
        patches = gallery[donor_ids, chosen_views]
        keep = gallery_mask[donor_ids, chosen_views]
        # Symmetric closest-patch distance allows texture locations to move between views.
        local = torch.cdist(q[sl, None, None], patches) / np.sqrt(len(scale))
        valid_q = q_mask[sl, None, None, :]
        to_gallery = local.masked_fill(~keep[..., None, :], 50).amin(-1)
        to_query = local.masked_fill(~valid_q[..., None], 50).amin(-2)
        gap = .5 * ((to_gallery * valid_q).sum(-1) / valid_q.sum(-1).clamp_min(1) +
                    (to_query * keep).sum(-1) / keep.sum(-1).clamp_min(1))
        for mode, priority in zip(RANKINGS, (scores, scores - .20 * gap), strict=True):
            best, angle = priority.max(-1)
            matched_view = chosen_views.gather(-1, angle[..., None])[..., 0].cpu().numpy()
            near = donors.cpu().numpy()
            areas = outline[fit[near], matched_view, 0]
            for count in (5, 16):
                predictions = vote(best.cpu().numpy(), areas, gold[near], qa[sl], count)
                for kind, pred in predictions.items():
                    values.setdefault(f'{mode}_{kind}_{count}', []).append(pred)
    return {k: np.concatenate(v).reshape(*slots.shape, 2) for k, v in values.items()}


def policies():
    for n in (5, 16):
        for s in STRENGTHS:
            for mode in RANKINGS:
                for vote_name in VOTES:
                    key = f'{mode}_{vote_name}_{n}'
                    yield ('incumbent', key, s)
                    if key != f'global_quantity_{n}':
                        yield (f'global_quantity_{n}', key, s)


def apply(base, p, config, t):
    before, after, weight = config
    control = base[..., t] if before == 'incumbent' else p[before][..., t]
    return visual.transfer(base[..., t], control, p[after][..., t], weight)


def select(data, p_by_seed, base, groups):
    truth = data.targets[data.train, None].astype(np.float64)
    choices, trials = [], []
    for j in range(2):
        options = []
        for cfg in policies():
            scores = []
            for seed, p in p_by_seed.items():
                delta = abs(apply(base, p, cfg, j) - truth[..., j]) - abs(base[..., j] - truth[..., j])
                folds = [float(delta[h].mean()) for h in groups[seed]]
                positive = truth[:, 0, j] > 0
                scores.append({'change': float(delta.mean()), 'folds': folds,
                               'mape_pp': float((delta[positive] / truth[positive, :, j]).mean() * 100.)})
            eligible = all(s['change'] < 0 and sum(f < 0 for f in s['folds']) >= 4 for s in scores)
            options.append({'config': cfg, 'seeds': scores, 'eligible': eligible,
                            'worst': max(x['change'] for x in scores)})
        options.sort(key=lambda x: x['worst'])
        trials.append(options)
        choices.append(next((x['config'] for x in options if x['eligible']), None))
    return choices, trials


def run():
    data = Development.load(PREPARED)
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    known, outline, stamp = visual.rgb_inputs(data)
    phase, other, _, earlier, latest, signed, proof = strong.load(data)
    baseline = strong.tail.OUTPUT / 'locked-predictions.csv'
    if sha256(baseline) != proof['previous_development_ledger_sha256']:
        raise ValueError('Strong reference ledger changed.')
    base = np.zeros_like(phase)
    folds = {}
    for seed in SEEDS:
        folds[seed] = []
        for fit, held in data.folds(seed):
            f, h = (np.searchsorted(data.train, ids) for ids in (fit, held))
            folds[seed].append(h)
            if seed == 7:
                base[h], _ = strong.parent_predictions(phase[f], other[f], data.targets[fit].astype(np.float64),
                                                        phase[h], other[h], earlier, latest, (0, 1))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    sharp = np.empty((len(data.objects), VIEWS, 16, 18), np.float32)
    masks = np.zeros(sharp.shape[:3], bool)
    sharp[data.train], masks[data.train] = extract(data, data.train, device)
    p_by_seed = {}
    for seed in SEEDS:
        pred = {}
        for number, (fit, held) in enumerate(data.folds(seed)):
            h = folds[seed][number]
            result = match(data, known, sharp, masks, outline, fit, held, signed[h], device)
            for name, x in result.items():
                pred.setdefault(name, np.full_like(base, np.nan))[h] = x
            print(f'Seed {seed} fold {number+1} matched.', flush=True)
        if not all(np.isfinite(x).all() for x in pred.values()):
            raise ValueError('Incomplete food-disjoint predictions.')
        p_by_seed[seed] = pred
    choices, trials = select(data, p_by_seed, base, folds)
    archive = OUTPUT / 'training-oof.npz'
    selected = base.copy()
    for j, cfg in enumerate(choices):
        if cfg is not None:
            selected[..., j] = apply(base, p_by_seed[7], cfg, j)
    np.savez_compressed(archive, ids=data.train, slots=signed, base=base, selected=selected, **p_by_seed[7])
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'rgb_sha256': stamp,
                       'baseline_sha256': sha256(baseline), 'oof_sha256': sha256(archive), 'choices': choices,
                       'options': trials, 'seeds': SEEDS, 'historical_test_evaluations': 0, 'dev_evaluations': 0})
    print('Training-locked choices', choices, flush=True)
    sharp[data.val], masks[data.val] = extract(data, data.val, device)
    all_views = np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS))
    dev = match(data, known, sharp, masks, outline, data.train, data.val, all_views, device)
    start = open_ledger(baseline, data)
    pred = start.copy()
    for j, cfg in enumerate(read_json(lock)['choices']):
        if cfg is not None:
            pred[..., j] = apply(start, dev, cfg, j)
    ledger = OUTPUT / 'locked-predictions.csv'
    save_predictions(ledger, data, pred, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), pred)
    result = {'lock_sha256': sha256(lock), 'baseline': metrics(data, start, data.val), 'locked': metrics(data, pred, data.val),
              'paired': paired(data, start, pred), 'controls': {k: metrics(data, x, data.val) for k, x in dev.items()},
              'ledger_sha256': sha256(ledger), 'images_per_prediction': 1, 'held_foods': 51, 'test_evaluations': 0}
    atomic_json(OUTPUT / 'results.json', result)
    print('Held', result['locked'], result['paired'], flush=True)


if __name__ == '__main__':
    run()
