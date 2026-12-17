"""Recheck the frozen energy correction on multiple training specimen partitions."""

import numpy as np
import torch

from . import metafood3d_v2_target_ratio_guard as guard
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


SEEDS = (7, 13, 53, 97, 121, 2023)


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    diag = guard.ratio
    lock_path = guard.OUTPUT / 'training-lock.json'
    lock = read_json(lock_path)
    if lock['dataset'] != data.fingerprint or lock['source_sha256'] != sha256(guard.__file__):
        raise ValueError('The frozen guard does not match the code and original specimens.')
    selected = lock['choices']['strict']
    if selected is None:
        raise ValueError('The ratio guard needs a frozen training recipe.')
    rule = lock['previous_trials'][selected['from']]
    phase6, slots, aux, _, parent, veto, source = diag.joint.sources(data)
    y = data.targets[data.train].astype(np.float64)
    dino, _, _ = diag.irclip.matched.rgb_inputs(data)
    ir, _ = diag.irclip.verify_features(data, diag.irclip.IR_FEATURES, 1024)
    visual = {'dino': dino, 'food': ir}
    ranking = []
    for seed in SEEDS:
        folds = [(np.searchsorted(data.train, f), np.searchsorted(data.train, h)) for f, h in data.folds(seed)]
        results = []
        for fit, held in folds:
            base = diag.joint.protected(phase6, aux, y, fit, held, parent, veto)
            # Only establish cutoffs using protected training estimates with inner held labels removed.
            ref = np.full_like(phase6, np.nan)
            for _, subgroup in folds:
                active = np.intersect1d(fit, subgroup)
                if len(active):
                    ref[active] = diag.joint.protected(phase6, aux, y, np.setdiff1d(fit, active), active, parent, veto)
            if not np.isfinite(ref[fit]).all():
                raise ValueError('The guard must not read held-fold target information.')
            observed = diag.features(data, visual, data.train[fit], data.train[held], slots[held])
            ranges = observed[rule['source'], rule['count'], tuple(rule['quantiles'])]
            p = diag.correction(base, ranges, rule['shares'], rule['gate'], np.quantile(ref[fit, :, 1], .8))[..., 1]
            dim = 1 if selected['cond'] == 'kcal' else 0
            el = np.quantile(ref[fit, :, dim], selected['gate_quantile'])
            final = guard.protect(p, base[..., 1], base[..., dim], el, selected['weight'], selected['mode'])
            groups = diag.protected.rgb.bins(data, data.train[fit], data.train[held], 1)
            results.append(diag.protected.rgb.quantify(final, base[..., 1], y[held, 1, None], groups))
        ranking.append({'seed': seed, 'mean_delta_kcal': float(np.mean([record['overall'] for record in results])),
                        'folds_improved': sum(record['overall'] < 0 for record in results), 'folds': results})
        print(seed, ranking[-1]['mean_delta_kcal'], ranking[-1]['folds_improved'], flush=True)
    atomic_json(guard.OUTPUT / 'repeat-results.json', {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                      'recipe_sha256': sha256(lock_path), 'results': ranking, 'upstream_features_reused': source,
                      'new_historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
