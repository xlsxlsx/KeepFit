"""Use paired same-specimen auxiliary RGBs to test robust visual similarity."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_shape_surface as previous
from . import metafood3d_v2_phase4_support_mfp_images as aux
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_seed7_density_gate import DINO
from .metafood3d_v2_seed7_moge3_dense_compare import DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = aux.OUTPUT
ARMS = ('matched-frozen', 'mode-suppression-8', 'mode-suppression-24', 'paired-reference', 'unpaired-reference')
WEIGHTS = (0., .125, .25, .50, .75, 1.)


def inputs(data):
    source = OUTPUT / 'mfp-train-dino-b.npz'
    stamp = read_json(source.with_suffix('.json'))
    if (stamp['dataset'] != data.fingerprint or stamp['feature_sha256'] != sha256(source)
            or stamp['checkpoint_sha256'] != sha256(aux.WEIGHTS) or stamp['extractor_sha256'] != sha256(aux.__file__)
            or stamp['mfp_amount_labels_used'] or stamp['dev_images_extracted'] or stamp['test_images_extracted']):
        raise ValueError('Unexpected auxiliary feature source or held split.')
    with np.load(source, allow_pickle=False) as datafile:
        ids, bank = datafile['ids'], datafile['dino']
        np.testing.assert_array_equal(ids, [r[2] for r in stamp['original_pairs']])
        if not np.isin(ids, data.train).all() or bank.shape != (len(ids), aux.WIDTH):
            raise ValueError('Auxiliary embeddings must contain original training IDs only.')
    dino_stamp = read_json(DINO.with_suffix('.json'))
    if (dino_stamp['sha256'] != sha256(DINO) or dino_stamp['inputs']['dataset'] != data.fingerprint
            or dino_stamp['inputs']['weights'] != stamp['checkpoint_sha256']):
        raise ValueError('Original frozen DINOv2-B embeddings are from another release.')
    with np.load(DINO, allow_pickle=False) as encoded:
        rendering = encoded['full'].reshape(len(data.objects), VIEWS, aux.WIDTH)
    return (ids, bank, rendering), {'auxiliary_stamp_sha256': sha256(source.with_suffix('.json')),
                                   'auxiliary_features_sha256': sha256(source), 'original_b14_sha256': sha256(DINO)}


def compare(a, b):
    commonality = a @ b.T
    return commonality + np.exp(3. * (commonality - 1.))


def visual_banks(paired_rgb, fit, query):
    aux_ids, aux_rgb, original = paired_rgb
    keep = np.isin(aux_ids, fit)
    support = aux_ids[keep]
    if not len(support) or np.intersect1d(support, query).size:
        raise ValueError('Held same-specimen source RGB must not be used in training.')
    sim_center = original[fit].mean((0, 1))
    rgb_f = common.unit(original[fit].mean(1) - sim_center)
    rgb_q = common.unit(original[query].reshape(-1, aux.WIDTH) - sim_center)
    pairs = rgb_f[np.searchsorted(fit, support)]
    mfp = common.unit(aux_rgb[keep] - aux_rgb[keep].mean(0))
    change = mfp - pairs
    _, modes = np.linalg.eigh(change.T @ change)
    control = rgb_f, rgb_q
    arms = {'matched-frozen': control}
    for rank in (8, 24):
        subspace = modes[:, -rank:]
        transformed = [common.unit(x - .75 * (x @ subspace) @ subspace.T) for x in control]
        arms[f'mode-suppression-{rank}'] = transformed
    # A map estimated from same-specimen embedding similarities has a permutation control.
    factor = pairs @ pairs.T
    factor.flat[::len(factor) + 1] += .6
    order = np.random.default_rng(common.SEED).permutation(len(mfp))
    for name, target in (('paired-reference', mfp), ('unpaired-reference', mfp[order])):
        reduced = np.linalg.solve(factor, target)
        arms[name] = [common.unit(.60 * x + .40 * common.unit((x @ pairs.T) @ reduced)) for x in control]
    return {arm: (compare(a, a), compare(b, a)) for arm, (a, b) in arms.items()}, support.tolist()


def forecasts(data, inputs, auxiliary, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Fits must use disjoint original training objects.')
    rgb, outline, geometry = inputs
    gram, cross = common.visual_kernel(rgb, fit, held)
    for bank, strength in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        known, query = common.physical_kernel(bank, fit, held)
        gram += strength * known
        cross += strength * query
    extra, objects = visual_banks(auxiliary, fit, held)
    y = np.log1p(data.targets[fit].astype(np.float64))
    panels = {}
    for arm, (g, q) in extra.items():
        predicted, _ = common.readout(gram + .45 * g, cross + .45 * q, y)
        panels[arm] = np.expm1(predicted.clip(0., 9.3)).reshape(len(held), VIEWS, 2)
    return panels, objects


def choices(data, archive, strong, slots, energy):
    fold = [np.searchsorted(data.train, ids) for _, ids in data.folds(common.SEED)]
    y = data.targets[data.train, None]
    i = np.arange(len(data.train))[:, None], slots
    selected, evidence = [], []
    for endpoint in (0, 1):
        baseline = archive['matched-frozen'][..., endpoint]
        candidates = []
        for arm in ARMS[1:-1]:
            pred = archive[arm][..., endpoint]
            for s in WEIGHTS:
                options = {'matched': (baseline, baseline, pred), 'strong': (strong[..., endpoint], baseline, pred)}
                if endpoint == 1:
                    options['energy_exact'] = energy, baseline[i], pred[i]
                proof = {}
                for key, (ref, control, estimate) in options.items():
                    changed = common.transfer(ref, control, estimate, s) if s else ref
                    errors = (np.abs(changed - y[..., endpoint]) - np.abs(ref - y[..., endpoint])).mean(1)
                    groups = [float(errors[group].mean()) for group in fold]
                    proof[key] = {'mae_change': float(errors.mean()), 'fold_mae_change': groups, 'wins': sum(x < 0 for x in groups)}
                eligible = s == 0. or all(x['mae_change'] < 0 and x['wins'] >= 4 for x in proof.values())
                candidates.append({'arm': arm, 'strength': s, 'eligible': eligible, 'evidence': proof,
                                   'worst': max(x['mae_change'] for x in proof.values())})
        selected.append(min((r for r in candidates if r['eligible']), key=lambda r: r['worst']))
        evidence.append(candidates)
    return selected, evidence


def run(args):
    data = Development.load(common.PREPARED)
    auxiliary, audit = inputs(data)
    rgb, outline, orig = common.rgb_inputs(data)
    geo, stamp = common.checked_moge(DENSE, data, WEIGHT_SHA256)
    bank = rgb, outline, geo
    strong, slots, energy = previous.updated_reference(data)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'source_sha256': sha256(__file__),
            'rgb_sha256': orig, 'geometry_sha256': stamp['features_sha256'], 'anchor_sha256': sha256(previous.PARENT),
            'test_evaluations': 0, 'images_per_inference': 1, 'additional_images_for_fit': len(auxiliary[0]), 'audit': audit}
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    plan_path, lock, source = (root / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock.exists() or source.exists():
            raise FileExistsError(lock)
        atomic_json(plan_path, plan)
        oof = {arm: np.full((len(data.train), VIEWS, 2), np.nan) for arm in ARMS}
        evidence = []
        for fit, held in data.folds(common.SEED):
            values, used = forecasts(data, bank, auxiliary, fit, held)
            indices = np.searchsorted(data.train, held)
            for arm in ARMS:
                oof[arm][indices] = values[arm]
            evidence.append({'fit': fit.tolist(), 'held': held.tolist(), 'auxiliary_object_ids': used})
            print(f'Auxiliary paired original RGB fold {len(evidence)}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in oof.values()):
            raise ValueError('Incomplete OOF dataset.')
        selected, trials = choices(data, oof, strong, slots, energy)
        np.savez_compressed(source, ids=data.train, frames=data.view_indices[data.train], **oof)
        atomic_json(lock, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(source), 'selection': selected,
                           'trials': trials, 'folds': evidence, 'development_evaluations': 0, 'test_evaluations': 0,
                           'scores': {k: metrics(data, x, data.train) for k, x in oof.items()}})
        print([(x['arm'], x['strength']) for x in selected], flush=True)
        return
    signed = read_json(lock)
    if read_json(plan_path) != plan or signed['plan_sha256'] != sha256(plan_path) or signed['oof_sha256'] != sha256(source):
        raise ValueError('The provenance of the locked MFP RGB pair model changed.')
    if not any(x['strength'] for x in signed['selection']):
        print('All paired RGB transfers selected zero. No new development predictions scored.', flush=True)
        return
    record = root / 'results.json'
    if record.exists():
        raise FileExistsError(record)
    vals, _ = forecasts(data, bank, auxiliary, data.train, data.val)
    baseline = open_ledger(previous.PARENT, data)
    proposal = baseline.copy()
    for i, x in enumerate(signed['selection']):
        if x['strength']:
            proposal[..., i] = common.transfer(baseline[..., i], vals['matched-frozen'][..., i], vals[x['arm']][..., i], x['strength'])
    ledger = root / 'locked-predictions.csv'
    save_predictions(ledger, data, proposal, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), proposal)
    result = {'anchor': metrics(data, baseline, data.val), 'metrics': metrics(data, proposal, data.val),
              'paired': paired(data, baseline, proposal), 'ledger_sha256': sha256(ledger), 'lock_sha256': sha256(lock),
              'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(record, result)
    print(f"Locked development joint error {result['metrics']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
