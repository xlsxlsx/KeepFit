"""Check original MetaFood3D v2 labels and geometry for the validation upper quartiles."""

import argparse
import csv
import hashlib
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from plyfile import PlyData

from .common import atomic_json, read_json
from .compare_subset import save_csv
from .geometry import separate_shape_scale
from .metafood3d_v2_data import PREPARED, load_index
from .metafood3d_v2_smoke import WORKBOOK, XLSX_NS, read_render, read_workbook

STUDY = Path('research/portionnet/metafood3d-v2-directions-v1')
PREVIOUS = Path('research/portionnet/metafood3d-v2-followup-v1')
FIELDS = ('volume_ml', 'energy_kcal')


def workbook_rows(payload):
    with ZipFile(BytesIO(payload)) as workbook:
        shared = ET.fromstring(workbook.read('xl/sharedStrings.xml'))
        strings = [''.join(t.text or '' for t in s.findall('.//m:t', XLSX_NS)) for s in shared]
        sheet = ET.fromstring(workbook.read('xl/worksheets/sheet1.xml'))
    result = {}
    for row in sheet.findall('m:sheetData/m:row', XLSX_NS):
        values = {}
        for cell in row:
            value = cell.findtext('m:v', namespaces=XLSX_NS)
            if value is not None:
                column = cell.get('r').rstrip('0123456789')
                values[column] = strings[int(value)] if cell.get('t') == 's' else value
        result[int(row.get('r'))] = values
    columns = result.pop(1)
    return list(columns.values()), {number: {columns[key]: value for key, value in row.items() if key in columns}
                                     for number, row in result.items()}


def prediction_errors(seeds):
    errors = defaultdict(list)
    for seed in seeds:
        path = PREVIOUS / 'verification' / f'seed{seed}' / 'validation-rgb-parent-replay.csv'
        with path.open(encoding='utf-8', newline='') as file:
            for row in csv.DictReader(file):
                errors[row['object_id']].append([float(row[name]) - float(row[f'true_{name}']) for name in FIELDS])
    return errors


def tile(draw, sheet, position, label, renders, points, font):
    x, y = position
    draw.text((x + 5, y + 1), label, font=font, fill='#273548')
    for index, view in enumerate(renders):
        view = view.convert('RGB')
        box = view.getbbox()
        if box:
            view = view.crop(box)
        thumbnail = ImageOps.pad(view, (109, 94), color='#e9edf3')
        sheet.paste(thumbnail, (x + 4 + 112 * index, y + 23))
    extent = points[:, [0, 2]]
    scale = 94 / max(np.ptp(extent, axis=0).max(), 1e-6)
    extent = (extent - extent.mean(axis=0)) * scale
    for u, v in extent:
        draw.point((x + 4 + 112 * 2 + 54 + float(u), y + 71 - float(v)), fill='#255d83')


def audit(prepared, study):
    study.mkdir(parents=True, exist_ok=True)
    data = load_index(prepared)
    protocol = read_json(study / 'protocol.json')
    if data['fingerprint'] != protocol['dataset_fingerprint']:
        raise ValueError('Data fingerprints differ from the registered study.')
    objects = data['objects']
    train = [row for row in objects if row['split'] == 'train']
    validation = [row for row in objects if row['split'] == 'val']
    thresholds = np.quantile([row['targets'] for row in train], [.25, .5, .75], axis=0)
    labels_by_class = defaultdict(list)
    for row in train:
        labels_by_class[row['class_name']].append(row['targets'])
    selected = [(index, row) for index, row in enumerate(objects)
                if row['split'] == 'val' and np.any(np.asarray(row['targets']) >= thresholds[2])]
    scores = prediction_errors([protocol['screen_seed'], *protocol['confirmation_seeds']])
    font_path = Path('C:/Windows/Fonts/segoeui.ttf')
    font = ImageFont.truetype(str(font_path), 15) if font_path.exists() else ImageFont.load_default()
    sheet = Image.new('RGB', (1360, 150 * ((len(selected) + 3) // 4) + 38), '#f6f8fb')
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 10), 'Validation upper quartiles  |  two archive views and raw cloud XZ', font=font, fill='#273548')
    audit_rows = []
    with np.load(prepared / 'geometry.npz', allow_pickle=False) as cached, ZipFile(data['archive']) as archive:
        workbook = archive.read(WORKBOOK)
        workbook_sha = hashlib.sha256(workbook).hexdigest()
        if workbook_sha != data['audit']['workbook_sha256']:
            raise ValueError('Nutrition workbook was changed after dataset preparation.')
        headers, full_rows = workbook_rows(workbook)
        labels = {number: [float(volume), float(energy)] for number, _, _, volume, energy in read_workbook(workbook)
                  if number in {row['workbook_row'] for row in validation}}
        for review_id, (index, row) in enumerate(selected, 1):
            identity = row['object_id']
            source_label = labels[row['workbook_row']]
            np.testing.assert_array_equal(row['targets'], source_label)
            assert archive.getinfo(row['cloud_member']).CRC == int(row['point_crc32'], 16)
            ply = PlyData.read(BytesIO(archive.read(row['cloud_member'])))['vertex']
            points = np.column_stack([ply[axis] for axis in 'xyz'])
            shape, scale, _ = separate_shape_scale(points)
            np.testing.assert_array_equal(shape, cached['points'][index])
            np.testing.assert_array_equal(scale[1:], cached['extents'][index])
            offsets = (0, len(row['views']) // 2)
            members = [row['views'][view] for view in offsets]
            for offset, member in zip(offsets, members, strict=True):
                assert archive.getinfo(member).CRC == int(row['view_crc32'][offset], 16)
            x, y = ((review_id - 1) % 4) * 340, 38 + ((review_id - 1) // 4) * 150
            tile(draw, sheet, (x, y), f'{review_id:02d}  {identity}',
                 [read_render(archive, member) for member in members], shape, font)
            err = np.asarray(scores[identity])
            assert err.shape == (60, 2)
            top = np.asarray(source_label) >= thresholds[2]
            same_class = np.asarray(labels_by_class[row['class_name']])
            entry = {'review_id': review_id, 'object_id': identity, 'workbook_row': row['workbook_row'],
                     'workbook_values': full_rows[row['workbook_row']], 'cloud_member': row['cloud_member'],
                     'rgb_members': members, 'point_count': len(ply), 'native_extents_xyz': scale[1:].tolist(),
                     'class_training_objects': len(same_class)}
            for column, name in enumerate(FIELDS):
                entry.update({name: source_label[column], f'{name}_is_q4': bool(top[column]),
                              f'{name}_class_train_max': float(same_class[:, column].max()),
                              f'{name}_above_class_train_max': bool(source_label[column] > same_class[:, column].max()),
                              f'{name}_mae': float(np.abs(err[:, column]).mean()), f'{name}_bias': float(err[:, column].mean())})
            draw.text((x + 5, y + 121), f'{source_label[0]:.1f} mL   {source_label[1]:.1f} kcal', font=font, fill='#37475a')
            audit_rows.append(entry)

    tail = {}
    for index, name in enumerate(FIELDS):
        group = [row for row in audit_rows if row[f'{name}_is_q4']]
        tail[name] = {'train_q75': float(thresholds[-1, index]), 'validation_objects': len(group),
                      'above_same_class_train_max': sum(row[f'{name}_above_class_train_max'] for row in group),
                      'mae': float(np.mean([row[f'{name}_mae'] for row in group])),
                      'bias': float(np.mean([row[f'{name}_bias'] for row in group]))}
        tail[name]['coverage_breakdown'] = {
            label: {'count': len(rows), 'mae': float(np.mean([row[f'{name}_mae'] for row in rows])),
                    'bias': float(np.mean([row[f'{name}_bias'] for row in rows]))}
            for label, rows in [('within_training_max', [row for row in group if not row[f'{name}_above_class_train_max']]),
                                ('over_training_max', [row for row in group if row[f'{name}_above_class_train_max']])]
            if rows
        }
    sheet.save(study / 'upper-quartile-audit.png')
    atomic_json(study / 'upper-quartile-audit.json', {'dataset_fingerprint': data['fingerprint'], 'workbook_sha256': workbook_sha,
                'workbook_columns': headers, 'checked_objects': len(audit_rows), 'tail': tail, 'objects': audit_rows})
    save_csv(study / 'upper-quartile-audit.csv', [{key: value for key, value in row.items()
                                                  if key not in ('workbook_values', 'rgb_members', 'native_extents_xyz')} for row in audit_rows])
    print(f'Source labels, RGB members, and point/extent cache checked for {len(audit_rows)} validation objects.', flush=True)
    for name, group in tail.items():
        print(name, group, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=PREPARED)
    parser.add_argument('--study', type=Path, default=STUDY)
    args = parser.parse_args()
    audit(args.data, args.study)
