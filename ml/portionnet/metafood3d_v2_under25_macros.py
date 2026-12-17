"""Use workbook protein, fat, and carbohydrate as training-only supervision."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, read_json, seed_everything, sha256
from .metafood3d_v2_portion_difference import OUTPUT as PAIR_STUDY
from .metafood3d_v2_smoke import XLSX_NS
from .metafood3d_v2_under25 import ASSETS, CALIBRATION, OUTPUT, PREPARED, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under30 import mean_and_std


ARMS = {'energy_control': (0., 0.), 'macro_auxiliary': (.24, 0.), 'macro_energy': (.24, .5)}


def workbook_macros(study):
    data = study.data
    manifest = read_json(data.root / 'dataset.json')
    expected = manifest['audit']['workbook_sha256']
    with ZipFile(manifest['archive']) as archive:
        payload = archive.read(manifest['audit']['workbook_member'])
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError('Workbook fingerprint differs from the prepared data.')
    with ZipFile(BytesIO(payload)) as workbook:
        strings = [''.join(t.text or '' for t in row.findall('.//m:t', XLSX_NS))
                   for row in ET.fromstring(workbook.read('xl/sharedStrings.xml'))]
        sheet = ET.fromstring(workbook.read('xl/worksheets/sheet1.xml'))
    rows = sheet.findall('.//m:row', XLSX_NS)
    headers = {strings[int(cell.findtext('m:v', namespaces=XLSX_NS))]: cell.get('r').rstrip('0123456789')
               for cell in rows[0] if cell.get('t') == 's'}
    columns = [headers[name] for name in ('Protein (g)', 'Fat (g)', 'Carbs (g)')]
    row_index = {int(row.get('r')): row for row in rows[1:]}
    values = []
    for index in data.train:
        number = data.objects[index]['workbook_row']
        values.append([float(row_index[number].findtext(f"m:c[@r='{column}{number}']/m:v", namespaces=XLSX_NS))
                       for column in columns])
    measured = np.asarray(values, dtype=np.float32)
    if not np.isfinite(measured).all() or np.min(measured) < 0:
        raise ValueError('Expected finite macro amounts in grams.')
    return measured, expected


def inputs(study, assets, macro):
    data = study.data
    source = PAIR_STUDY / 'frozen-amount-inputs.npz'
    stamp = read_json(source.with_suffix('.json'))
    old = read_json(CALIBRATION / 'incumbent.json')
    if (stamp['dataset_fingerprint'] != data.fingerprint or stamp['parent_sha256'] != old['energy_checkpoint_sha256']
            or stamp['cache_sha256'] != sha256(source)):
        raise ValueError('Frozen semantic features do not match the seed-7 checkpoint.')
    with np.load(source, allow_pickle=False) as cache:
        features = study.tensor(cache['features'][:, :144].reshape(len(data.objects), VIEWS, 144))
    rgb = study.tensor(np.load(assets / 'imagenet-crop.npy', allow_pickle=False)[..., :768])
    probabilities = (study.tensor(study.logits) / .75).softmax(-1)
    density = study.tensor(study.anchors[..., 1] / study.mass).clamp_min(.015)
    values = torch.cat((features, rgb, probabilities, density[..., None].log()), -1)
    center, spread = mean_and_std(values[data.train])
    spread = spread.clamp_min(.012)
    values = ((values - center) / spread).clamp(-6., 6.)
    train_labels = torch.as_tensor(data.classes[data.train], device=study.device)
    counts = F.one_hot(train_labels, len(data.labels)).float().T
    prior = (counts @ macro + .20 * macro.mean(0)) / (counts.sum(1, keepdim=True) + .20)
    base = (probabilities @ prior).clamp_min(1e-4).log()
    state = {'features_center': center.cpu(), 'features_scale': spread.cpu(), 'composition_prior': prior.cpu()}
    return values.flatten(0, 1), density.flatten(), base.flatten(0, 1), state, stamp['cache_sha256']


class MacroResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(width, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(.25),
                                  nn.Linear(160, 80), nn.LayerNorm(80), nn.GELU())
        self.density = nn.Linear(80, 1)
        self.composition = nn.Linear(80, 4)
        for layer in (self.density, self.composition):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, visual, anchor, prior, calories, calorimetry):
        h = self.body(visual)
        log_correction = .62 * self.density(h)[:, 0].tanh()
        composition = (prior + self.composition(h)).softmax(-1)
        learned = anchor * log_correction.exp()
        energy = (1 - calorimetry) * learned + calorimetry * (composition @ calories)
        return energy, composition, log_correction


def train_arm(study, args, folder, name, tensors, norm, factor):
    seed_everything(args.seed)
    data = study.data
    features, density, prior, macro = tensors
    indices = [torch.as_tensor((objs[:, None] * VIEWS + np.arange(VIEWS)).ravel(), device=study.device)
               for objs in (data.train, data.val)]
    train, valid = indices
    y = study.tensor(data.targets[data.train, 1])
    mass = study.tensor(study.labels_g[data.train])
    amount = study.tensor(study.mass).flatten()
    base_score = y.mean()
    macro_scale = macro[:, :3].std(0, unbiased=False).clamp_min(.035)
    factor_tensor = macro.new_tensor([4., 9., 4., 0.]) * factor
    aux_weight, calorimetry = ARMS[name]
    model = MacroResidual(features.shape[-1]).to(study.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .00055, pct_start=.15,
                                                    steps_per_epoch=(len(train) + 127) // 128, epochs=args.epochs)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        aggregate = torch.zeros(3, device=study.device)
        for batch in torch.randperm(len(train), device=study.device).split(128):
            selection, obj = train[batch], batch // VIEWS
            d, composition, offset = model(features[selection], density[selection], prior[selection], factor_tensor, calorimetry)
            physical = F.smooth_l1_loss(d * amount[selection] / base_score, y[obj] / base_score, beta=.13)
            reference = F.smooth_l1_loss(d.clamp_min(.012).log(), (y[obj] / mass[obj]).clamp_min(.012).log(), beta=.3)
            nutrition = F.smooth_l1_loss(composition[:, :3] / macro_scale, macro[obj, :3] / macro_scale, beta=.4)
            loss = physical + .18 * reference + aux_weight * nutrition + .05 * offset.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            aggregate += torch.stack((physical.detach(), reference.detach(), nutrition.detach())) * len(batch)
        summary = (aggregate / len(train)).tolist()
        history.append({'epoch': epoch, 'energy': summary[0], 'density': summary[1], 'macro': summary[2]})
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f'{name} epoch {epoch}/{args.epochs}: physical loss {summary[0]:.5f}, macro loss {summary[2]:.5f}.', flush=True)
    model.eval()
    with torch.inference_mode():
        d = model(features[valid], density[valid], prior[valid], factor_tensor, calorimetry)[0]
        energy = (d * amount[valid]).reshape(len(data.val), VIEWS).cpu().numpy().astype(np.float64)
    atomic_checkpoint(folder / f'{name}.pt', {'state': model.state_dict(), 'normalization': norm,
                                             'factor': factor, 'calorimetry_weight': calorimetry,
                                             'seed': args.seed, 'history': history})
    return energy, history


def run(args):
    study = Study.load(args.prepared, args.output)
    data = study.data
    seed_everything(args.seed)
    measured, workbook = workbook_macros(study)
    grams = study.labels_g[data.train]
    comparison = measured @ np.asarray([4., 9., 4.])
    actual = data.targets[data.train, 1]
    usable = comparison > .1
    factor = float(np.median(actual[usable] / comparison[usable]))
    remainder = grams - measured.sum(1)
    composition = np.column_stack((measured, remainder.clip(0.)))
    composition /= composition.sum(1, keepdims=True)
    macro = study.tensor(composition)
    features, density, prior, norm, cache = inputs(study, args.assets, macro)
    folder = args.output / 'macros'
    folder.mkdir(parents=True, exist_ok=True)
    candidates, history = {}, {}
    w = study.mass[data.val]
    for name in args.arms:
        output, history[name] = train_arm(study, args, folder, name, (features, density, prior, macro), norm, factor)
        for key, prediction in ((name, output), (f'{name}_half_blend', .5 * (output + study.baseline[..., 1]))):
            candidates[key] = np.stack((study.baseline[..., 0], prediction), axis=-1), w
    study.write_stage('macros', candidates, {'source_sha256': sha256(Path(__file__)), 'workbook_sha256': workbook,
                      'semantic_cache_sha256': cache, 'train_macro_rows': len(macro), 'held_macro_rows_read': 0,
                      'estimated_macro_energy_factor': factor, 'total_grams_above_food_mass_rows': int((remainder < 0).sum()),
                      'raw_4_9_4_formula_train_mae': float(np.abs(comparison - actual).mean()),
                      'arms': {name: ARMS[name] for name in args.arms}, 'epochs': args.epochs,
                      'history': history, 'inference': 'single RGB; reference volume and mass'}, seed=args.seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--seed', type=int, default=SCREEN_SEED)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=list(ARMS))
    run(parser.parse_args())
