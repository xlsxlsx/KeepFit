"""Extract an auxiliary RGB view only for matched original training specimens."""

import csv
from pathlib import Path
from pathlib import PurePosixPath

import h5py
import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .dinov2_rgb import META_NAME, MODEL_DIR, WIDTH, load_encoder
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/metafood3d-v2-phase4-support-mfp-v1')
SOURCE = Path('data/raw/metafood3d-mfp3d/train.h5')
MFP_LEDGER = Path('research/portionnet/data-readiness-20261117/label-ledger.csv')
WEIGHTS = MODEL_DIR / META_NAME
SEED = 7


def matched(data):
    ids = {data.objects[i]['object_id'].casefold(): int(i) for i in data.train}
    with MFP_LEDGER.open(encoding='utf-8', newline='') as source:
        rows = [(int(row['h5_index']), row['object_id'], ids[row['object_id'].casefold()])
                for row in csv.DictReader(source) if row['object_id'].casefold() in ids]
    if len(rows) != 287 or len({row[2] for row in rows}) != len(rows):
        raise ValueError('Original training-only MFP3D specimen coverage changed.')
    return rows


@torch.inference_mode()
def run():
    torch.set_num_threads(5)
    data = Development.load(PREPARED)
    rows = matched(data)
    source_digest = sha256(SOURCE)
    if source_digest != read_json(SOURCE.with_name('audit.json'))['train']['sha256']:
        raise ValueError('MFP3D source checksum changed.')
    pack = OUTPUT / 'mfp-train-dino-b.npz'
    info = OUTPUT / 'mfp-train-dino-b.json'
    plan = {'dataset': data.fingerprint, 'seed': SEED, 'scope': 'auxiliary RGB from exact original training specimens',
            'original_pairs': [[index, identity, object_id] for index, identity, object_id in rows],
            'source_h5_sha256': source_digest, 'source_ledger_sha256': sha256(MFP_LEDGER),
            'checkpoint_sha256': sha256(WEIGHTS), 'extractor_sha256': sha256(__file__),
            'mfp_amount_labels_used': 0, 'dev_images_extracted': 0, 'test_images_extracted': 0}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if pack.exists() and info.exists():
        if read_json(info) != {**plan, 'feature_sha256': sha256(pack)}:
            raise ValueError('Stored auxiliary RGB embeddings use a different plan.')
        return
    model, _ = load_encoder(WEIGHTS, SEED)
    groups = []
    with h5py.File(SOURCE, 'r') as source:
        for start in range(0, len(rows), 12):
            chunk = rows[start:start + 12]
            h5rows = [row[0] for row in chunk]
            seen = [PurePosixPath(name.decode()).parts for name in source['image_path'][h5rows]]
            if any('/'.join(parts[-4:-2]) != row[1] for parts, row in zip(seen, chunk, strict=True)):
                raise ValueError('Source image identity changed from manifest.')
            raw = source['image'][h5rows]
            if raw.shape[1:] != (3, 224, 224) or not np.isfinite(raw).all() or raw.min() < 0. or raw.max() > 1.:
                raise ValueError('Unexpected source RGB encoding.')
            rgb = torch.from_numpy((255. * raw.transpose(0, 2, 3, 1)).round().astype(np.uint8))
            groups.append(model(rgb)[:, :WIDTH].numpy())
            if start % 60 == 0 or start + len(chunk) == len(rows):
                print(f'Encoded original-only matched MFP RGB {start + len(chunk)}/{len(rows)}.', flush=True)
    values = np.concatenate(groups)
    if values.shape != (len(rows), WIDTH) or not np.isfinite(values).all():
        raise ValueError('Invalid auxiliary feature bank.')
    np.savez_compressed(pack, ids=[row[2] for row in rows], dino=values)
    atomic_json(info, {**plan, 'feature_sha256': sha256(pack)})


if __name__ == '__main__':
    run()
