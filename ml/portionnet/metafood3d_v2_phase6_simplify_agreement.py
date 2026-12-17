"""Use UniDepth-free calibration only where two students agree on its direction."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase6_simplify as single
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = single.teacher.common.ROOT / 'metafood3d-v2-phase6-simplify-agreement-v1'
STUDENTS = [('descriptor', False, .1), ('descriptor', True, .1)]
RULES = ('agreement', 'agreement-no-small-upward')
STRENGTHS = (.5, 1., 2., 4.)


def agreement(first, second, baseline, volume_mean, rule):
    signed_minimum = np.sign(first) * np.minimum(np.abs(first), np.abs(second))
    eligible = (first * second) > 0.
    if rule == 'agreement-no-small-upward':
        eligible &= (signed_minimum < 0.) | (baseline > volume_mean)
    return np.where(eligible, signed_minimum, 0.)


def choose(first, second, original, teacher, truth, volume_mean, groups):
    original_errors = np.abs(original - truth)
    teacher_mae = float(np.abs(teacher - truth).mean())
    trials = []
    for rule in RULES:
        shift = agreement(first, second, original, volume_mean, rule)
        for strength in STRENGTHS:
            error = np.abs(single.adjust(original, shift, strength) - truth)
            delta = (error - original_errors).mean(1)
            changes = [float(delta[group].mean()) for group in groups]
            trials.append({'rule': rule, 'strength': strength, 'mae_ml': float(error.mean()),
                           'changes_over_no_unidepth_ml': changes, 'wins': sum(x < 0. for x in changes),
                           'change_over_unidepth_ml': float(error.mean()) - teacher_mae})
    eligible = [trial for trial in trials if trial['wins'] >= 4 and trial['change_over_unidepth_ml'] < 0.]
    if not eligible:
        raise ValueError('No agreement candidate passed the training screen.')
    return min(eligible, key=lambda trial: trial['mae_ml']), trials


def sources(data):
    lock_path = single.OUTPUT / 'training-lock.json'
    archive_path = single.OUTPUT / 'training-oof.npz'
    plan_path = single.OUTPUT / 'plan.json'
    lock = read_json(lock_path)
    plan = read_json(plan_path)
    if (lock['oof_sha256'] != sha256(archive_path) or lock['plan_sha256'] != sha256(plan_path)
            or lock['test_evaluations'] != 0 or plan['dataset'] != data.fingerprint
            or plan['source_sha256'] != sha256(single.__file__)):
        raise ValueError('Agreement depends on verified single-student training predictions.')
    stamp = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
             'student_source_sha256': sha256(single.__file__), 'student_training_lock_sha256': sha256(lock_path),
             'student_oof_sha256': sha256(archive_path), 'rules': list(RULES), 'strengths': list(STRENGTHS),
             'students': [list(spec) for spec in STUDENTS], 'test_evaluations': 0}
    with np.load(archive_path, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['ids'], data.train)
        idx = [plan['specs'].index(list(spec)) for spec in STUDENTS]
        return stamp, stored['slots'], stored['shifts'][idx]


def run(args):
    data = Development.load(single.teacher.common.PREPARED)
    plan, archived_slots, estimates = sources(data)
    slots, bank, depth, measured, original, exact, _ = single.read_sources(data)
    np.testing.assert_array_equal(archived_slots, slots)
    volume_mean = float(data.targets[data.train, 0].astype(np.float64).mean())
    folds = data.folds(single.teacher.common.SEED)
    groups = [np.searchsorted(data.train, held) for _, held in folds]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / 'training-lock.json'
    ledger_path = output / 'locked-predictions.csv'
    result_path = output / 'results.json'
    if args.stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        truth = data.targets[data.train, None, 0]
        best, trials = choose(*estimates, original, exact, truth, volume_mean, groups)
        atomic_json(lock_path, {'plan': plan, 'trials': trials, 'choice': best, 'volume_mean_ml': volume_mean,
                               'images_per_prediction': 1, 'training_images': int(slots.size), 'development_evaluations': 0,
                               'test_evaluations': 0})
        print(best, flush=True)
        return

    lock = read_json(lock_path)
    if lock['plan'] != plan or lock['volume_mean_ml'] != volume_mean:
        raise ValueError('The signed training plan changed.')
    prior = open_ledger(single.teacher.current.ANCHOR, data)
    incumbent = open_ledger(single.incumbent.ANCHOR, data)
    control = open_ledger(single.OUTPUT / 'locked-predictions.csv', data)
    for x in (prior, incumbent):
        np.testing.assert_array_equal(x[..., 1], control[..., 1])
    best = lock['choice']
    if args.stage == 'verify':
        result = read_json(result_path)
        if result['training_lock_sha256'] != sha256(lock_path) or result['ledger_sha256'] != sha256(ledger_path):
            raise ValueError('The agreement candidate lock or scored output changed.')
        candidate = open_ledger(ledger_path, data)
        np.testing.assert_array_equal(candidate[..., 1], prior[..., 1])
        if (metrics(data, candidate, data.val) != result['candidate'] or paired(data, incumbent, candidate) != result['paired']
                or int(np.count_nonzero(candidate[..., 0] != prior[..., 0])) != result['changed_views']):
            raise ValueError('The recorded score or change count does not match the full ledger.')
        print(f"Verified {result['candidate']['views']} RGB predictions at {result['candidate']['selection_score']:.8%}.", flush=True)
        return
    if result_path.exists():
        raise FileExistsError(result_path)
    dev_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    dev_depth, stamp = single.teacher.depthpro.read_features(data, 'dev', data.val, dev_slots)
    known = single.first_four(bank, data.train, slots, depth)
    query = single.first_four(bank, data.val, dev_slots, dev_depth)
    training_shifts = single.teaching_shifts(data, data.train, slots, bank, depth, measured, folds, data.train)
    estimates = dict(single.student_arms(data, data.train, known, query, measured, training_shifts, STUDENTS))
    shift = agreement(*(estimates[key] for key in STUDENTS), prior[..., 0], volume_mean, best['rule'])
    candidate = prior.copy()
    changed = shift != 0.
    candidate[..., 0][changed] = single.adjust(prior[..., 0][changed], shift[changed], best['strength'])
    save_predictions(ledger_path, data, candidate, data.val)
    np.testing.assert_array_equal(open_ledger(ledger_path, data), candidate)
    result = {'candidate': metrics(data, candidate, data.val), 'unidepth': metrics(data, incumbent, data.val),
              'no_unidepth': metrics(data, prior, data.val), 'single_student': metrics(data, control, data.val),
              'paired': paired(data, incumbent, candidate), 'paired_vs_single_student': paired(data, control, candidate),
              'changed_views': int(changed.sum()), 'training_lock_sha256': sha256(lock_path), 'ledger_sha256': sha256(ledger_path),
              'depthpro_development_sha256': stamp['archive_sha256'], 'images_per_prediction': 1,
              'unidepth_checkpoint_used_at_query': False, 'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(result_path, result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate', 'verify'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
