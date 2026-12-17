"""Evaluate storage precision and an exact early exit for the locked single-photo volume correction."""

import numpy as np
import torch

from . import metafood3d_v2_large_recipe_volume as original
from .common import atomic_json, read_json, sha256


model = original.model
OUT = original.OUTPUT.parent / 'portionnet-compact-volume-gallery-v1'
FORMATS = ('int4', 'int8', 'float16', 'float32')
WEIGHTS = (.55, .45)


def normalize(values):
    return torch.nn.functional.normalize(values, dim=-1)


def pack(vectors, fmt):
    if fmt.startswith('float'):
        return vectors.astype(fmt)
    bound = 7 if fmt == 'int4' else 127
    peak = np.max(abs(vectors), axis=-1, keepdims=True)
    codes = np.rint(vectors * (bound / peak.clip(1.e-12))).clip(-bound, bound).astype('i1')
    if fmt == 'int8':
        return codes
    assert fmt == 'int4' and codes.shape[-1] % 2 == 0
    nibbles = (codes + bound).astype('u1')
    return nibbles[..., ::2] | (nibbles[..., 1::2] << 4)


def unpack(packed, fmt, device):
    if fmt == 'int4':
        codes = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.int8)
        codes[..., ::2] = packed & 15
        codes[..., 1::2] = packed >> 4
        packed = codes - 7
    raw = torch.as_tensor(np.ascontiguousarray(packed), dtype=torch.float32, device=device)
    # Per-vector quantization scales cancel when the reference is normalized for cosine similarity.
    return normalize(raw).flatten(0, 1)


@torch.inference_mode()
def similarities(all_features, references, fmt, bank, rows, n_train, device):
    queries = []
    for source in all_features:
        part = source[bank['ids'][rows], bank['slots'][rows]]
        queries.append(normalize(torch.as_tensor(part, dtype=torch.float32, device=device)))
    donors = [unpack(v, fmt, device) for v in references]
    scores = np.zeros((len(bank['ids']), n_train), 'f4')
    for start in range(0, len(rows), 64):
        block = slice(start, start + 64)
        combined = sum(w * (q[block] @ d.T) for w, q, d in zip(WEIGHTS, queries, donors, strict=True))
        scores[rows[block]] = combined.reshape(-1, n_train, model.VIEWS).topk(3).values.mean(-1).cpu().numpy()
    return scores


def predict(data, bank, scores, features, codes, fit, held, base, choice):
    moves, indices = original.merge.proposals(data, bank, scores, features, codes, fit, held, base)
    selected = np.searchsorted(data.train, fit)
    adjustment = original.candidates(moves, base, bank['ref'][selected])[choice]
    result = base.copy()
    result[:, 0] *= np.exp(adjustment)
    return result, indices


def run():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = model.Development.load(model.PREPARED)
    bank = model.gallery.gallery.inputs(data)
    features, proof = model.representations(data)
    _, codes, _ = model.gallery.gallery.prior.prior.workbook(data, data.train)
    visual = model.gallery.gallery.prior.prior.ruler.physical.visible.visual
    recipe = model.gallery.gallery.prior.prior.recipe
    dino, _, _ = visual.rgb_inputs(data)
    ir, _ = recipe.verify_features(data, recipe.IR_FEATURES, 768, ['recipe_crop'])
    branches = (dino[0], ir[0])
    choice = tuple(read_json(original.OUTPUT / 'confirmation.json')['chosen_after_confirmation'])
    assert choice == ('exact', 'either', .5)
    ref = bank['ref'].reshape(-1, 2)
    fit_rows = np.flatnonzero(np.isin(bank['ids'], data.train))
    np.testing.assert_array_equal(fit_rows, np.arange(len(ref)))
    OUT.mkdir(exist_ok=True, parents=True)
    protocol = OUT / 'protocol.json'
    atomic_json(protocol, {'source': sha256(__file__), 'features': proof, 'parent_rule': choice,
                           'choice': 'smallest format giving exactly equal OOF volume for every training image on every partition',
                           'formats': FORMATS, 'seeds': [7, 53, 139], 'early_exit': 'parent volume below training median',
                           'input': data.fingerprint, 'test_views': 0})
    # Only training rows enter these passes and the precision decision.
    heldout = {}
    size = {}
    for fmt in FORMATS:
        packed = [pack(source[data.train], fmt) for source in branches]
        size[fmt] = sum(a.nbytes for a in packed)
        sim = similarities(branches, packed, fmt, bank, fit_rows, len(data.train), device)
        predictions = []
        for seed in (7, 53, 139):
            answers = np.full_like(ref, np.nan)
            for fit, held in data.folds(seed):
                idx = np.flatnonzero(np.isin(bank['ids'], held))
                values, rows = predict(data, bank, sim, features, codes, fit, held, ref[idx], choice)
                np.testing.assert_array_equal(rows, idx)
                answers[rows] = values
            assert np.isfinite(answers).all()
            predictions.append(answers)
        heldout[fmt] = np.stack(predictions)
        print('Training gallery evaluated:', fmt, flush=True)
    raw = heldout['float32']
    train_checks = {}
    for fmt, pred in heldout.items():
        delta = abs(pred[..., 0] - raw[..., 0])
        train_checks[fmt] = {'changed_by_seed': (delta != 0).sum(1).tolist(),
                             'max_volume_change_by_seed': delta.max(1).tolist()}
        np.testing.assert_array_equal(pred[..., 1], raw[..., 1])
    selected = next(fmt for fmt in FORMATS if np.array_equal(raw, heldout[fmt]))
    lock = OUT / 'training-lock.json'
    atomic_json(lock, {'protocol': sha256(protocol), 'selected': selected, 'training_foods': len(data.train),
                       'photos_per_seed': len(ref), 'frozen_checks': train_checks, 'array_bytes': size})

    # Now open the previously scored development predictions by verified image identity.
    anchor = model.gallery.gallery.prior.prior.ruler.physical.parent.caption.OUTPUT / 'locked-predictions.csv'
    confirmed = original.OUTPUT / 'confirmed-predictions.csv'
    assert sha256(anchor) == read_json(anchor.with_name('results.json'))['results']['locked']['ledger_sha256']
    assert sha256(confirmed) == read_json(confirmed.with_name('results.json'))['scores']['confirmed']['sha256']
    base = model.open_ledger(anchor, data).reshape(-1, 2)
    reference = model.open_ledger(confirmed, data).reshape(-1, 2)
    all_rows = np.flatnonzero(np.isin(bank['ids'], data.val))
    cut = np.quantile(bank['ref'][:, :, 0], choice[2])
    eligible = base[:, 0] >= cut
    truth = data.targets[bank['ids'][all_rows]]
    denom = data.targets[data.train].astype(float).mean(0)
    checks = {}
    for fmt in FORMATS:
        packed = [pack(source[data.train], fmt) for source in branches]
        if fmt == selected:
            dest = OUT / 'reference-vectors.npz'
            np.savez(dest, dino=packed[0], recipe=packed[1], format=fmt)
            with np.load(dest, allow_pickle=False) as bundle:
                assert bundle['format'].item() == fmt
                packed = [bundle[k] for k in ('dino', 'recipe')]
        # Zero rows are placeholders for images whose scores cannot affect any reported answer.
        computed = all_rows if fmt == 'float32' else all_rows[eligible]
        sim = similarities(branches, packed, fmt, bank, computed, len(data.train), device)
        p, rows = predict(data, bank, sim, features, codes, data.train, data.val, base, choice)
        np.testing.assert_array_equal(rows, all_rows)
        np.testing.assert_array_equal(p[~eligible], base[~eligible])
        if fmt == 'float32':
            np.testing.assert_array_equal(p, reference)
            sim[all_rows[~eligible]] = 0
            lazy, _ = predict(data, bank, sim, features, codes, data.train, data.val, base, choice)
            np.testing.assert_array_equal(p, lazy)
        np.testing.assert_array_equal(p[:, 1], reference[:, 1])
        error = abs(p - truth)
        changed = np.any(p != reference, axis=1)
        checks[fmt] = {'volume_ml_energy_kcal_mae': error.mean(0).tolist(),
                       'score_pct': float((error / denom).mean() * 100),
                       'changed_photos': int(changed.sum()), 'changed_foods': int(np.unique(bank['ids'][all_rows][changed]).size),
                       'max_change_ml': float(abs(p[:, 0] - reference[:, 0]).max()),
                       'revised_vs_uncorrected': int((p[:, 0] != base[:, 0]).sum())}
        if fmt == selected:
            model.save_predictions(OUT / 'selected-predictions.csv', data, p.reshape(len(data.val), model.VIEWS, 2), data.val)
    np.testing.assert_array_equal(reference, model.open_ledger(confirmed, data).reshape(-1, 2))
    result = {'lock': sha256(lock), 'archive_sha256': sha256(dest), 'archive_bytes': dest.stat().st_size,
              'baseline_ledger': sha256(confirmed), 'development': checks, 'chosen': selected,
              'volume_threshold_ml': float(cut), 'compared_photos': int(eligible.sum()),
              'skipped_photos': int((~eligible).sum()), 'donor_views': len(data.train) * model.VIEWS,
              'training_raw_dtype': [str(source.dtype) for source in branches],
              'stored_reference_shapes': [list(x[data.train].shape) for x in branches],
              'gallery_scalar_bytes': size, 'historical_test_evaluations': 0,
              'prediction_ledger': sha256(OUT / 'selected-predictions.csv')}
    atomic_json(OUT / 'results.json', result)
    print(selected, result['skipped_photos'], checks, flush=True)


if __name__ == '__main__':
    run()
