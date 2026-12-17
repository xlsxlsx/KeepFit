"""Shared evaluation for the MetaFood3D v2 seed-7, single-RGB experiments."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_portion_difference import CALIBRATION, load_reference, validation_summary
from .metafood3d_v2_regions import OUTPUT as REGIONS
from .metafood3d_v2_under30 import Development, OUTPUT as REFERENCE, SCREEN_SEED, VIEWS, foreground_cache, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_validation import bootstrap, independent_metrics, read_ledger
from .metafood3d_v2_under30_rgb import ASSETS


OUTPUT = Path('research/portionnet/metafood3d-v2-under25-v1')
SCRATCH = Path('.cache/metafood3d-v2-under25-assets')
GATE = .25


@dataclass
class Study:
    data: Development
    root: Path
    device: torch.device
    baseline: np.ndarray
    anchors: np.ndarray
    mass: np.ndarray
    logits: np.ndarray
    labels_g: np.ndarray
    outline: np.ndarray

    @classmethod
    def load(cls, prepared, output):
        torch.set_num_threads(4)
        data = Development.load(prepared)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        baseline, weight, _ = load_reference(data)
        path = REGIONS / 'refine/reference-amounts.npz'
        prior = read_json(path.with_name('protocol.json'))
        if prior['dataset_fingerprint'] != data.fingerprint or prior['reference_amounts_sha256'] != sha256(path):
            raise ValueError('The seed-7 volume and energy anchors changed.')
        with np.load(path, allow_pickle=False) as source:
            anchors = source['volume_energy']
        with np.load(CALIBRATION / 'incumbent.npz', allow_pickle=False) as source:
            mass, logits = source['amounts'][..., 2], source['logits']
        if not np.array_equal(anchors[data.val], baseline) or not np.array_equal(mass[data.val], weight):
            raise ValueError('Single-RGB predictions do not replay the calibrated reference.')
        output.mkdir(parents=True, exist_ok=True)
        return cls(data, output, device, baseline, anchors, mass, logits, training_mass(data),
                   foreground_cache(data, REFERENCE))

    def tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def write_stage(self, name, candidates, protocol, *, seed=SCREEN_SEED):
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        data = self.data
        mass_truth = training_mass(replace(data, train=data.val))
        _, baseline_error = independent_metrics(data, self.baseline)
        records = {}
        for arm, (amounts, weight) in candidates.items():
            report = validation_summary(data, amounts, weight, mass_truth, 187.)
            path = folder / f'{arm}-validation.csv'
            save_predictions(path, data, amounts, data.val)
            with path.open(encoding='utf-8', newline='') as stream:
                checked, error = independent_metrics(data, read_ledger(stream, data))
            if any(abs(checked[key] - report[key]) > 1e-8 for key in checked):
                raise ValueError(f'Ledger replay disagrees for {arm}.')
            report['prediction_sha256'] = sha256(path)
            report['paired_score_change'] = bootstrap(data, baseline_error, error)
            records[arm] = report
            print(f"{name}/{arm}: {report['selection_score']:.6f}, volume {report['volume_mae_ml']:.2f}, "
                  f"energy {report['energy_mae_kcal']:.2f}.", flush=True)
        atomic_json(folder / 'results.json',
                    {'seed': seed, 'threshold': GATE, 'dataset_fingerprint': data.fingerprint,
                     'historical_test_inference_runs': 0, 'protocol': protocol, 'validation': records})
        return records


def original_diagnostics(study):
    data = study.data
    valid = data.val
    anchors = study.baseline
    m = study.mass[valid]
    expected = data.targets[valid, None].astype(np.float64)
    w = training_mass(replace(data, train=valid))[valid, None]
    denom = data.targets[data.train].astype(np.float64).mean(0)
    volume, energy = np.abs(anchors - expected).mean((0, 1))
    oracle = {
        'true_mass_energy_mae_kcal': float(abs(anchors[..., 1] * w / m - expected[..., 1]).mean()),
        'true_kcal_per_g_energy_mae_kcal': float(abs(expected[..., 1] * m / w - expected[..., 1]).mean()),
        'paired_all20_score': float((np.abs(anchors.mean(1) - expected[:, 0]).mean(0) / denom).mean()),
    }
    return {'score': float((np.asarray([volume, energy]) / denom).mean()),
            'volume_mae_ml': float(volume), 'energy_mae_kcal': float(energy),
            'remaining_energy_mae_if_volume_fixed_at_baseline': float(denom[1] * (2 * GATE - volume / denom[0])),
            'remaining_volume_mae_if_energy_fixed_at_baseline': float(denom[0] * (2 * GATE - energy / denom[1])),
            'training_means': denom.tolist(), 'baseline_ledger_sha256': sha256(CALIBRATION / 'confirmed-validation.csv'),
            'diagnostics_separate_from_gate': oracle, 'images_per_prediction': 1,
            'train_objects': len(data.train), 'development_objects': len(valid), 'development_views': len(valid) * VIEWS}
