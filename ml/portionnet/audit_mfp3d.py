"""Audit the author's public MetaFood3D H5 subset without changing its data.

Run with: python -m ml.portionnet.audit_mfp3d --raw data/raw/metafood3d-mfp3d
Class/object names are inferred from stored original image paths, not annotations.
No coordinate unit is inferred from numeric magnitudes.
"""
import argparse
import hashlib
from collections import Counter
from pathlib import Path, PurePosixPath

import h5py
import numpy as np

from .common import atomic_json, sha256

LABELS = ('volume', 'energy', 'weight', 'protein', 'fat', 'carb')
SOURCES = {
    'repository': 'https://github.com/jingema99/MFP3D',
    'folder': 'https://drive.google.com/drive/folders/1GKkS69KkgK3n4s-zma4dVKvbTFDyld2-',
    'train_file_id': '1lDNEed_zuLQkznbA_nN2Vo5RgKZmgZLV',
    'test_file_id': '1DHqmNkbJTtH5BGL86vR_63AEp8sFundB',
}


def numeric_summary(array):
    finite = np.isfinite(array)
    values = array[finite]
    return {
        'nonfinite_values': int((~finite).sum()),
        'finite_min': float(values.min()) if values.size else None,
        'finite_max': float(values.max()) if values.size else None,
    }


def audit_file(path):
    with h5py.File(path, 'r') as handle:
        required = {'data', 'image', 'image_path', *LABELS}
        if not required.issubset(handle.keys()):
            raise ValueError(f'{path}: missing fields {required - set(handle.keys())}')
        paths = [value.decode('utf-8') if isinstance(value, bytes) else str(value)
                 for value in handle['image_path'][:]]
        count = len(paths)
        if any(len(handle[key]) != count for key in required):
            raise ValueError(f'{path}: inconsistent sample counts')
        identities = []
        for value in paths:
            parts = PurePosixPath(value).parts
            if len(parts) < 4 or parts[-2] != 'rgb':
                raise ValueError(f'Unexpected image path: {value}')
            identities.append((parts[-4], '/'.join(parts[-4:-2])))
        objects = [obj for _, obj in identities]
        classes = Counter(category for category, _ in identities)
        invalid_core = np.zeros(count, dtype=bool)
        label_report = {}
        for key in LABELS:
            values = handle[key][:]
            if values.shape != (count,):
                raise ValueError(f'{key}: expected one scalar per sample')
            invalid = ~np.isfinite(values) | (values <= 0 if key == 'volume' else values < 0)
            if key in ('volume', 'energy'):
                invalid_core |= invalid
            label_report[key] = {
                **numeric_summary(values),
                'invalid_rows': [
                    {'index': int(i), 'object_id': objects[i],
                     'value': float(values[i]) if np.isfinite(values[i]) else None}
                    for i in np.flatnonzero(invalid)
                ],
            }
        images, points = handle['image'][:], handle['data'][:]
        if images.shape != (count, 3, 224, 224) or points.shape != (count, 1024, 3):
            raise ValueError(f'{path}: unexpected image or cloud shape')
        invalid_visual = (~np.isfinite(images).all(axis=(1, 2, 3)) |
                          ~np.isfinite(points).all(axis=(1, 2)) |
                          (np.ptp(points, axis=1) <= 0).any(axis=1))
        invalid_core |= invalid_visual
        digests = {hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest() for im in images}
        report = {
            'file': path.name, 'bytes': path.stat().st_size, 'sha256': sha256(path),
            'count': count, 'objects': len(set(objects)), 'classes': len(classes),
            'class_counts': dict(sorted(classes.items())),
            'duplicate_object_rows': count - len(set(objects)),
            'core_valid_rows': int((~invalid_core).sum()),
            'invalid_visual_rows': np.flatnonzero(invalid_visual).tolist(),
            'fields': {key: {'shape': list(handle[key].shape), 'dtype': str(handle[key].dtype),
                             'attributes': {k: repr(v) for k, v in handle[key].attrs.items()}}
                       for key in sorted(required)},
            'file_attributes': {key: repr(value) for key, value in handle.attrs.items()},
            'images': numeric_summary(images), 'points': numeric_summary(points),
            'coordinate_unit': 'unverified; no unit is assumed', 'labels': label_report,
        }
        return report, set(objects), set(classes), digests


def audit(raw):
    train, tr_objects, tr_classes, tr_images = audit_file(raw / 'train.h5')
    test, te_objects, te_classes, te_images = audit_file(raw / 'test.h5')
    return {
        'schema_version': 1, 'sources': SOURCES,
        'class_identity_policy': 'case-sensitive names inferred from original image paths',
        'train': train, 'test': test,
        'total_objects': len(tr_objects | te_objects),
        'total_classes': len(tr_classes | te_classes),
        'overlapping_objects': sorted(tr_objects & te_objects),
        'identical_images_across_splits': len(tr_images & te_images),
        'test_only_classes': sorted(te_classes - tr_classes),
        'notes': [
            'Preprocessed subset, not the complete MetaFood3D or a PortionNet reproduction.',
            'Core validity checks volume > 0, energy >= 0 and finite nondegenerate visuals.',
            'H5 field names alone do not establish units or a license.',
            'Original source files remain unchanged; invalid records are only reported.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.raw.resolve())
    output = args.output or args.raw / 'audit.json'
    atomic_json(output, result)
    print(f"Audited {result['total_objects']} objects / {result['total_classes']} path categories -> {output}")
    print(f"Valid core targets: train={result['train']['core_valid_rows']}, test={result['test']['core_valid_rows']}")


if __name__ == '__main__':
    main()
