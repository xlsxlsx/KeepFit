"""Test whether inferred shape identifies where a single-RGB shape correction helps."""

import argparse

import numpy as np

from . import metafood3d_v2_single_view_slice_fill as fill
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


QUANTILES = (.35, .50, .65, .80)
STRENGTHS = (.125, .25, .5, .75, 1.)


def angles(data):
    lock = read_json(fill.OUTPUT / 'training-lock.json')
    source = fill.OUTPUT / 'training-oof.npz'
    if lock['source_sha256'] != sha256(fill.__file__) or lock['dataset'] != data.fingerprint or lock['oof_sha256'] != sha256(source):
        raise ValueError('Paired training predictions changed.')
    with np.load(source, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], data.train)
        index = np.arange(len(data.train))[:, None], archive['slots']
        return lock, archive['anchor'], {k: archive[k][index] for k in fill.METHODS}, archive['occupancy'][index]


def candidates(anchor, predicted, occupancy):
    a = np.log1p(predicted['direct'][..., 0])
    corrections = {name: (np.log1p(predicted[name][..., 0]) - a).clip(-.5, .5)
                   for name in ('scalar-fill', 'slice-fill')}
    corrections['extra-slice-shape'] = np.log(occupancy[..., 1] / occupancy[..., 0]).clip(-.25, .25)
    gates = {'anchor-volume': anchor[..., 0], 'slice-fill': occupancy[..., 1],
             'fill-disagreement': abs(occupancy[..., 1] - occupancy[..., 0])}
    return corrections, gates


def revised(volume, delta, active, direction, strength):
    if direction == 'up':
        delta = delta.clip(0.)
    if direction == 'down':
        delta = delta.clip(max=0.)
    return np.expm1((np.log1p(volume) + strength * delta * active).clip(0., 9.3))


def run(stage):
    data = Development.load(PREPARED)
    prior, anchor, forecast, occupancy = angles(data)
    truth = data.targets[data.train, 0, None].astype(np.float64)
    signed = fill.OUTPUT / 'training-gates.json'
    proof = {'source_sha256': sha256(__file__), 'parent_sha256': sha256(fill.OUTPUT / 'training-lock.json'),
             'dataset': data.fingerprint, 'historical_test_evaluations': 0}
    volume = anchor[..., 0]
    shifts, signals = candidates(anchor, forecast, occupancy)
    folds = [(np.searchsorted(data.train, f), np.searchsorted(data.train, h)) for f, h in data.folds(7)]
    if stage == 'train':
        baseline = abs(volume - truth)
        masks = {'all': (np.ones_like(volume, bool), None, None, None)}
        for name, signal in signals.items():
            for cut in QUANTILES:
                cutoff = np.zeros_like(signal)
                for kept, held in folds:
                    cutoff[held] = np.quantile(signal[kept], cut)
                for sense in ('low', 'high'):
                    active = signal < cutoff if sense == 'low' else signal >= cutoff
                    masks[f'{name}/{sense}/{cut}'] = (active, name, sense, float(np.quantile(signal, cut)))
        rows = []
        for method, delta in shifts.items():
            for gate, (active, signal, sense, cutoff) in masks.items():
                for direction in ('both', 'up', 'down'):
                    for strength in STRENGTHS:
                        value = revised(volume, delta, active, direction, strength)
                        difference = abs(value - truth) - baseline
                        per_fold = [float(difference[h].mean()) for _, h in folds]
                        mean = float(difference.mean())
                        mape = float((difference / truth.clip(.01)).mean() * 100.)
                        count = int(np.count_nonzero(abs(value - volume) > 1.e-5))
                        rows.append({'method': method, 'gate': gate, 'signal': signal, 'sense': sense, 'cutoff': cutoff,
                                     'direction': direction, 'mix': strength, 'overall_delta': mean, 'mape_delta_pp': mape,
                                     'modified_rows': count, 'fold_deltas': per_fold,
                                     'eligible': count >= 90 and mean < 0. and mape <= 0. and sum(d < 0. for d in per_fold) >= 4})
        by_mean = sorted(rows, key=lambda a: a['overall_delta'])
        selected = next((a for a in by_mean if a['eligible']), None)
        atomic_json(signed, {**proof, 'selected': selected, 'best_exploration': by_mean[0], 'trials': by_mean})
        print('Shape gate training choice', selected, 'best by mean', by_mean[0], flush=True)
        return

    choice = read_json(signed)
    if any(choice[k] != v for k,v in proof.items()):
        raise ValueError('Shape gate changed after training.')
    visual, outline, _ = fill.common.rgb_inputs(data)
    geo, _ = fill.common.checked_moge(fill.DENSE, data, fill.WEIGHT_SHA256)
    targets, _ = fill.point_labels(data)
    profiles = fill.profile_bank(data, np.r_[data.train, data.val])
    forecast, occupancy = fill.predictions(data, (visual, outline, geo, profiles), targets, data.train, data.val)
    receipt = fill.incumbent.tail.OUTPUT / 'locked-predictions.csv'
    if sha256(receipt) != prior['baseline_sha256']:
        raise ValueError('Development baseline changed.')
    anchor = open_ledger(receipt, data)
    raw = anchor[..., 0]
    output = {}
    for label in ('selected', 'best_exploration'):
        selected = choice[label]
        prediction = anchor.copy()
        if selected:
            shifts, signals = candidates(anchor, forecast, occupancy)
            mask = np.ones_like(raw, bool)
            if selected['signal'] is not None:
                signal = signals[selected['signal']]
                mask = signal < selected['cutoff'] if selected['sense'] == 'low' else signal >= selected['cutoff']
            prediction[..., 0] = revised(raw, shifts[selected['method']], mask, selected['direction'], selected['mix'])
            prediction[~mask] = anchor[~mask]
        destination = fill.OUTPUT / f'conditional-{label}-predictions.csv'
        save_predictions(destination, data, prediction, data.val)
        np.testing.assert_array_equal(open_ledger(destination, data), prediction)
        output[label] = {'metrics': metrics(data, prediction, data.val), 'paired': paired(data, anchor, prediction),
                         'ledger_sha256': sha256(destination)}
    atomic_json(fill.OUTPUT / 'conditional-results.json', {**proof, 'training_gate_sha256': sha256(signed), 'outcomes': output})
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
