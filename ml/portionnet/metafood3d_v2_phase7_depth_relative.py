"""Evaluate physically aligned relative depth evidence for the Phase 6 upward volume correction."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase7_depth_consensus as absolute
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase7-depth-relative-v1')
tail, uni = absolute.tail, absolute.uni
ANCHOR, INCUMBENT = absolute.reference.ANCHOR, absolute.INCUMBENT
VOTE_MODELS = {'silhouette-moge': (0, 1), 'moge-depthpro': (1, 2), 'three-metric': (1, 2, 3),
               'silhouette-three-metric': (0, 1, 2, 3)}
ARMS = ('relative-size', 'relative-size-with-relief')
SCHEDULE = (.0625, .125, .25, .5, .75)


def pack(bank, ids, slots, depth, descriptors):
    standard = tail.gather(bank, ids, slots, depth)
    area, with_relief = absolute.metric_cues(absolute.bundle(bank, ids, slots, depth, descriptors))[0]
    silhouette = standard[-1][..., :1]
    values = np.concatenate((silhouette, area, with_relief), -1)
    return *standard[:2], values


def relative_scales(data, fit, held, train, query, only=None):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('The reference objects must belong to the train split and exclude the query.')
    logv = np.log1p(data.targets[fit, 0].astype(np.float64))
    power = tail.fit_exponents(data, fit, train[-1])[:, 0]
    answer = {}
    for pose, score, delta in tail.matched_pairs(train, query):
        if pose != .25:
            continue
        raw = np.exp(18. * (score - score.max(1, keepdims=True)))
        weights = raw / raw.sum(1, keepdims=True)
        targets = np.broadcast_to(logv, score.shape)
        plain = tail.weighted_quantile(targets, weights, .5)
        for index, arm in enumerate(ARMS):
            for name, sources in VOTE_MODELS.items():
                cols = [i + 3 * index if i else i for i in sources]
                for variant, p in (('physical', np.ones(len(cols))), ('fitted', power[cols])):
                    key = f'{name}/{arm}/{variant}'
                    if only is not None and key not in only:
                        continue
                    changes = delta[..., cols].clip(-2., 2.) * p
                    midpoint = np.median(changes, axis=-1)
                    minimum_agreement = np.sort(changes, axis=-1)[..., (len(cols) - 1) // 2].clip(0.)
                    shifted = tail.weighted_quantile(targets + midpoint, weights, .5)
                    positive = tail.weighted_quantile(targets + minimum_agreement, weights, .5)
                    answer[key] = np.stack((plain, shifted, positive), -1).reshape(*query[-1].shape[:2], 3)
    return answer


def correction(anchor, observations):
    plain, fused, conservative = np.moveaxis(observations, -1, 0)
    gap = (conservative - np.log1p(anchor)).clip(0., .6)
    return np.minimum(gap, (fused - plain).clip(0., .6))


def search(data, known, base, incumbent):
    values = {}
    high, beyond = (np.zeros(len(data.train), dtype=bool) for _ in range(2))
    groups = []
    support = np.empty(base.shape)
    for fit, held in data.folds(7):
        fi, hi = (np.searchsorted(data.train, idx) for idx in (fit, held))
        groups.append(hi)
        masks = tail.tail_masks(data, fit, held)
        high[hi], beyond[hi] = masks['global_top_quartile'][:, 0], masks['above_class_training_max'][:, 0]
        support[hi] = np.quantile(data.targets[fit, 0], .75)
        for key, forecast in relative_scales(data, fit, held, [x[fi] for x in known], [x[hi] for x in known]).items():
            values.setdefault(key, np.full((*base.shape, 3), np.nan))[hi] = forecast
    if any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError('Missing original fold-out depth comparisons.')
    truth = data.targets[data.train, None, 0]
    trials = []
    for key, predictions in values.items():
        for mode, origin in (('replace', base), ('add-on', incumbent)):
            shift = correction(origin, predictions)
            for gate in ('all', 'top-quartile'):
                prediction_mask = origin >= support if gate == 'top-quartile' else True
                for strength in SCHEDULE:
                    augmented = tail.apply(origin, shift * prediction_mask, strength)
                    delta = (np.abs(augmented - truth) - np.abs(incumbent - truth)).mean(1)
                    pooled, tail_change, high_change = float(delta.mean()), float(delta[beyond].mean()), float(delta[high].mean())
                    folds = [float(delta[idx].mean()) for idx in groups]
                    wins = sum(x < 0. for x in folds)
                    trials.append({'model': key, 'mode': mode, 'gate': gate, 'strength': strength, 'folds_ml': folds,
                                   'fold_wins': wins, 'mae_change_ml': pooled, 'above_class_max_change_ml': tail_change,
                                   'large_change_ml': high_change, 'eligible': wins >= 4 and max(pooled, tail_change, high_change) < 0.,
                                   'existing_phase6_rule': (key == 'silhouette-moge/relative-size/physical' and mode == 'replace'
                                                            and gate == 'all' and strength == .125)})
    arms = {'without-unidepth': [x for x in trials if 'three-metric' not in x['model']],
            'with-unidepth': [x for x in trials if 'three-metric' in x['model']]}
    controls = [r for r in trials if r['existing_phase6_rule']]
    if len(controls) != 1 or abs(controls[0]['mae_change_ml']) > 1e-10:
        raise ValueError(f'The independently reconstructed original correction differs: {controls}')
    selected = {}
    for name, options in arms.items():
        noncontrol = [x for x in options if not x['existing_phase6_rule']]
        selected[name] = min([x for x in noncontrol if x['eligible']] or noncontrol,
                             key=lambda x: x['mae_change_ml'] + .25 * x['above_class_max_change_ml'])
    return selected, trials, values


def run(stage):
    uni.torch.set_num_threads(2)
    data = Development.load(uni.common.PREPARED)
    strong, slots, _ = absolute.reference.updated_reference(data)
    train_base = strong[np.arange(len(slots))[:, None], slots]
    incumbent_train = absolute.aligned_oof(data, slots, train_base)
    saved = uni.OUTPUT / 'unidepth-train.npz'
    d0 = sha256(saved)
    if read_json(uni.OUTPUT / 'training-lock.json')['feature_sha256'] != d0:
        raise ValueError('Signed training depth features changed.')
    uni_train = absolute.load_uni(saved, data.view_indices[data.train[:, None], slots])
    bank, inputs = uni.depthpro.inputs(data)
    dp_train, dp_metadata = uni.depthpro.read_features(data, 'train', data.train, slots)
    known = pack(bank, data.train, slots, dp_train, uni_train)
    protocol = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'phase5_sha256': sha256(ANCHOR),
                'phase6_sha256': sha256(INCUMBENT), 'unidepth_train_sha256': d0, 'depthpro_train_sha256': dp_metadata['archive_sha256'],
                'inputs': inputs, 'single_image': True, 'test_evaluations': 0}
    lock = OUTPUT / 'training-lock.json'
    oof = OUTPUT / 'training-oof.npz'
    if stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        chosen, trials, score = search(data, known, train_base[..., 0], incumbent_train)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(oof, ids=data.train, slots=slots, **score)
        atomic_json(lock, {**protocol, 'selected': chosen, 'trials': trials, 'oof_sha256': sha256(oof),
                           'development_evaluations': 0})
        print(chosen, flush=True)
        return
    written = read_json(lock)
    result_path = OUTPUT / 'results.json'
    if any(written[k] != v for k, v in protocol.items()) or written['oof_sha256'] != sha256(oof) or result_path.exists():
        raise ValueError('The experiment must match its training lock and can only be scored once.')
    slots_dev = np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS))
    dp_dev, _ = uni.depthpro.read_features(data, 'dev', data.val, slots_dev)
    third_path = absolute.OUTPUT / 'unidepth-dev.npz'
    third_hash = sha256(third_path)
    stamp = read_json(absolute.OUTPUT / 'unidepth-dev.json')
    if stamp['feature_sha256'] != third_hash or stamp['dataset'] != data.fingerprint:
        raise ValueError('The original dev depth cache changed.')
    uni_dev = absolute.load_uni(third_path, data.view_indices[data.val])
    query = pack(bank, data.val, slots_dev, dp_dev, uni_dev)
    base, incumbent = open_ledger(ANCHOR, data), open_ledger(INCUMBENT, data)
    chosen = written['selected']
    model_forecast = relative_scales(data, data.train, data.val, known, query, {x['model'] for x in chosen.values()})
    threshold = np.quantile(data.targets[data.train, 0], .75)
    scores = {}
    for name, rule in chosen.items():
        origin = base[..., 0] if rule['mode'] == 'replace' else incumbent[..., 0]
        shift = correction(origin, model_forecast[rule['model']])
        prediction_mask = origin >= threshold if rule['gate'] == 'top-quartile' else True
        result = base.copy()
        result[..., 0] = tail.apply(origin, shift * prediction_mask, rule['strength'])
        ledger = OUTPUT / f'{name}-predictions.csv'
        save_predictions(ledger, data, result, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), result)
        np.testing.assert_array_equal(result[..., 1], incumbent[..., 1])
        scores[name] = {'metrics': metrics(data, result, data.val), 'training_rule': rule,
                        'paired_vs_phase6': paired(data, incumbent, result), 'paired_vs_phase5': paired(data, base, result),
                        'tail_vs_phase6': tail.stress_score(data, incumbent, result), 'ledger_sha256': sha256(ledger),
                        'edited_vs_phase6': int(np.count_nonzero(result[..., 0] != incumbent[..., 0]))}
    atomic_json(result_path, {'phase5': metrics(data, base, data.val), 'phase6': metrics(data, incumbent, data.val),
                             'results': scores, 'training_lock_sha256': sha256(lock), 'unidepth_dev_sha256': third_hash,
                             'heat_predictions_exactly_unchanged': True, 'development_evaluations': len(scores), 'test_evaluations': 0})
    print({k: v['metrics']['selection_score'] for k, v in scores.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
