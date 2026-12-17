"""Audit error concentration and signed bias on the original single-view development cohort."""

from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'metafood3d-v2-phase6-audit-v1' / 'results.json'
ANCHOR = ROOT / 'metafood3d-v2-phase5-unidepth-v1' / 'locked-predictions.csv'
VERIFICATION = ROOT / 'metafood3d-v2-phase5-verification-v1' / 'verification.json'
ENDPOINTS = ('volume', 'energy')


def summarize(mask, error, denominators):
    selected = error[mask]
    count = int(mask.sum())
    if not count:
        return {'objects': 0}
    absolute = np.abs(selected)
    return {'objects': count, 'images': count * error.shape[1],
            'volume_mae_ml': float(absolute[..., 0].mean()),
            'energy_mae_kcal': float(absolute[..., 1].mean()),
            'signed_bias_ml_kcal': selected.mean((0, 1)).tolist(),
            'composite_pct': float((absolute / denominators).mean() * 100),
            'share_of_total_error_pct': float((absolute / denominators).sum() / (np.abs(error) / denominators).sum() * 100)}


def run():
    data = Development.load(PREPARED)
    verified = read_json(VERIFICATION)
    digest = sha256(ANCHOR)
    if verified['dataset'] != data.fingerprint or verified['scores']['phase5-unidepth']['sha256'] != digest:
        raise ValueError('The audit requires the verified Phase 5 incumbent.')
    if (len(data.train), len(data.val), VIEWS) != (456, 51, 20):
        raise ValueError('The original scoring cohort changed.')
    prediction = open_ledger(ANCHOR, data)
    truth = data.targets[data.val].astype(np.float64)
    training = data.targets[data.train].astype(np.float64)
    denominators = training.mean(0)
    error = prediction - truth[:, None]
    peers = [training[data.classes[data.train] == data.classes[i]] for i in data.val]
    support = np.asarray([len(x) for x in peers])
    maxima = np.asarray([x.max(0) if len(x) else [np.inf, np.inf] for x in peers])
    minima = np.asarray([x.min(0) if len(x) else [-np.inf, -np.inf] for x in peers])
    above, below = truth > maxima, truth < minima
    upper_quartile = np.quantile(training, .75, axis=0)
    object_score = (np.abs(error) / denominators).mean((1, 2))
    signed = error.mean(1)
    ranking = np.argsort(-object_score)
    groups = {'above_either_class_max': above.any(1),
              'below_either_class_min': below.any(1),
              'both_endpoints_in_class_range': (support > 0) & ~(above | below).any(1),
              'at_most_three_training_peers': support <= 3,
              'more_than_three_training_peers': support > 3,
              'no_training_peers': support == 0}
    for j, name in enumerate(ENDPOINTS):
        groups[f'above_class_max_{name}'] = above[:, j]
        groups[f'below_class_min_{name}'] = below[:, j]
        groups[f'above_training_q75_{name}'] = truth[:, j] >= upper_quartile[j]

    objects = [{'object_id': data.objects[data.val[i]]['object_id'], 'training_peers': int(support[i]),
                'true_ml_kcal': truth[i].tolist(), 'train_class_max_ml_kcal': maxima[i].tolist() if support[i] else None,
                'mean_prediction_ml_kcal': prediction[i].mean(0).tolist(), 'signed_bias_ml_kcal': signed[i].tolist(),
                'view_prediction_sd_ml_kcal': prediction[i].std(0).tolist(),
                'composite_pct': float(object_score[i] * 100)} for i in ranking]

    result = {'dataset': data.fingerprint, 'anchor_sha256': digest, 'all_images': metrics(data, prediction, data.val),
              'upper_quartile_training_ml_kcal': upper_quartile.tolist(),
              'groups': {name: summarize(mask, error, denominators) for name, mask in groups.items()},
              'top_five_share_pct': float(object_score[ranking[:5]].sum() / object_score.sum() * 100),
              'object_mean_error_share_pct': (np.abs(signed).sum(0) / np.abs(error).mean(1).sum(0) * 100).tolist(),
              'object_mean_error_share_composite_pct': float((np.abs(signed) / denominators).mean() / object_score.mean() * 100),
              'median_view_prediction_sd_ml_kcal': np.median(prediction.std(1), axis=0).tolist(),
              'objects_by_error': objects, 'historical_test_evaluations': 0}
    atomic_json(OUTPUT, result)
    print(f"Audited {len(data.val) * VIEWS} images. Top five objects contribute {result['top_five_share_pct']:.2f}% of error.")


if __name__ == '__main__':
    run()
