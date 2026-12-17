"""Verify a small FoodKit frame and mask sample from the official split ZIP64 directory."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
import struct
import subprocess
from tempfile import TemporaryDirectory
import zlib

import numpy as np
from PIL import Image

from .common import atomic_json, read_json, sha256


RAW = Path('data/raw/foodkit-figshare-v1')
OUTPUT = Path('research/portionnet/foodkit-source-20261123')
CDN = 'https://ndownloader.figshare.com/files/61402003'
ARCHIVE_SIZE = 9401102652
DIRECTORY_START = 9395737105
MEMBERS = 41296
MAX_SELECTED_BYTES = 6000000
PAPER_TABLE = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12979669/#Tab2'
CENTRAL = struct.Struct('<4s6H3I5H2I')
LOCAL = struct.Struct('<4s5H3I2H')
ZIP64_END = struct.Struct('<4sQ2H2I4Q')
FOLDERS = {
    'aguacate': ('Avocado', 'exact', 125, 85),
    'banana': ('Banana', 'exact', 250, 150),
    'capsicum': ('Bell Pepper', 'exact', 250, 320),
    'donut': ('Doughnut', 'exact', 175, 245),
    'falafel': ('Falafel', 'exact', 75, 48),
    'apple_pie': ('Pie', 'specific subtype', 100, 135),
    'chocolate_cake': ('Cake', 'specific subtype', 175, 195),
    'chocolate_croissant': ('Croissant', 'specific subtype', 150, 275),
    'french_bread': ('Yeast_bread', 'specific subtype', 75, 163),
}


@dataclass(frozen=True)
class Member:
    name: str
    offset: int
    compressed: int
    size: int
    method: int
    crc32: int


def zip64_offset(extra):
    offset = 0
    while offset < len(extra):
        kind, count = struct.unpack_from('<HH', extra, offset)
        offset += 4
        if kind == 1 and count >= 8:
            return struct.unpack_from('<Q', extra, offset)[0]
        offset += count
    raise ValueError('Expected an absolute ZIP64 offset in the central record.')


def directory(path):
    payload = path.read_bytes()
    if len(payload) != ARCHIVE_SIZE - DIRECTORY_START:
        raise ValueError('Expected the immutable original directory-plus-trailer range.')
    out, off = {}, 0
    while payload[off:off + 4] == b'PK\x01\x02':
        h = CENTRAL.unpack_from(payload, off)
        name_len, extra_len, comment_len = h[10:13]
        first = off + CENTRAL.size
        name = payload[first:first + name_len].decode('utf-8')
        extra = payload[first + name_len:first + name_len + extra_len]
        off = first + name_len + extra_len + comment_len
        if h[8] == 0xffffffff or h[9] == 0xffffffff:
            raise ValueError(f'Unexpected ZIP64 member length for {name}.')
        start = zip64_offset(extra) if h[-1] == 0xffffffff else h[-1]
        if name in out or name.split('/')[0] != 'FoodKit_dataset' or h[4] not in (0, 8):
            raise ValueError(f'Unexpected member {name}.')
        out[name] = Member(name, start, h[8], h[9], h[4], h[7])
    end = ZIP64_END.unpack_from(payload, off)
    if end[0] != b'PK\x06\x06' or end[5:8] != (0, MEMBERS, MEMBERS) or end[8:] != (off, DIRECTORY_START):
        raise ValueError('ZIP64 trailer differs from the pinned central directory.')
    if len(out) != MEMBERS or len({m.offset for m in out.values()}) != len(out):
        raise ValueError('Unexpected directory lengths or duplicate member offsets.')
    ordered = sorted(out.values(), key=lambda m: m.offset)
    ends = dict(zip((m.offset for m in ordered), [m.offset for m in ordered[1:]] + [DIRECTORY_START], strict=True))
    return out, ends


def plan_members(members, ends):
    chosen = []
    for food in FOLDERS:
        root = f'FoodKit_dataset/{food}'
        matches = [name for name in members if name.startswith(f'{root}/images/') and name.endswith('.png')]
        frames = sorted(int(PurePosixPath(name).stem) for name in matches)
        # The croissant's midpoint segmentation is empty in v1.
        frame = frames[0] if food == 'chocolate_croissant' else frames[len(frames) // 2]
        names = [f'{root}/images/{frame}.png', f'{root}/masks_omvs/{frame}.mask.png']
        if food in ('aguacate', 'donut'):
            names.append(f'{root}/locations.txt')
        for name in names:
            m = members[name]
            end = ends[m.offset] - 1
            if not m.compressed + LOCAL.size <= end - m.offset + 1 <= m.compressed + 400:
                raise ValueError(f'Unexpected local record length for {name}.')
            chosen.append((m, end))
    if sum(end + 1 - m.offset for m, end in chosen) > MAX_SELECTED_BYTES:
        raise ValueError('Sample exceeded the preflight byte budget.')
    return chosen


def decode_record(record, member):
    h = LOCAL.unpack_from(record)
    first = LOCAL.size + h[-2] + h[-1]
    if (h[0] != b'PK\x03\x04' or h[3] != member.method
            or record[LOCAL.size:LOCAL.size + h[-2]].decode('utf-8') != member.name):
        raise ValueError('Local ZIP identity differs from central directory.')
    compressed = record[first:first + member.compressed]
    if len(compressed) != member.compressed:
        raise ValueError('Truncated compressed member.')
    data = compressed if member.method == 0 else zlib.decompress(compressed, -15)
    if len(data) != member.size or zlib.crc32(data) != member.crc32:
        raise ValueError(f'Content CRC mismatch for {member.name}.')
    return data


def fetch(m, end, staging):
    length = end - m.offset + 1
    header = staging / f'{m.offset}.headers'
    args = ['curl.exe', '--silent', '--show-error', '--fail', '--location', '--proto', '=https',
            '--proto-redir', '=https', '--max-time', '25', '--max-filesize', str(length),
            '--range', f'{m.offset}-{end}', '--dump-header', str(header), CDN]
    proc = subprocess.run(args, capture_output=True, timeout=30)
    if proc.returncode or len(proc.stdout) != length or not header.exists():
        raise ValueError(f'Range request failed for {m.name} (curl={proc.returncode}, bytes={len(proc.stdout)}).')
    text = header.read_text(encoding='latin1')
    statuses = re.findall(r'^HTTP/\S+ (\d+)', text, re.MULTILINE)
    expected = f'content-range: bytes {m.offset}-{end}/{ARCHIVE_SIZE}'
    if statuses[-1:] != ['206'] or expected not in text.lower().splitlines():
        raise ValueError(f'Range server did not return the pinned bytes for {m.name}.')
    return decode_record(proc.stdout, m)


def pair_info(image, mask):
    with Image.open(BytesIO(image)) as rgb, Image.open(BytesIO(mask)) as binary:
        colors, alpha = np.asarray(rgb.convert('RGB')), np.asarray(binary.convert('L'))
        if colors.shape[:2] != alpha.shape or set(np.unique(alpha)) - {0, 255}:
            raise ValueError('Expected aligned author RGB and binary segmentation.')
    rows, cols = np.nonzero(alpha)
    if not len(rows) or alpha.mean() == 255:
        raise ValueError('Food mask is empty or covers entire image.')
    return {'height': int(alpha.shape[0]), 'width': int(alpha.shape[1]), 'mask_pixels': int(len(rows)),
            'foreground_bbox_xyxy_exclusive': [int(cols.min()), int(rows.min()), int(cols.max()+1), int(rows.max()+1)],
            'mask_pixel_fraction': float(len(rows) / alpha.size)}


def sample_file(root, name):
    return root.joinpath(*PurePosixPath(name).parts[1:])


def location_info(raw, frame):
    rows = [line.split() for line in raw.decode('utf-8').splitlines() if line.strip()]
    if any(len(row) != 4 for row in rows):
        raise ValueError('Unrecognized per-frame camera positions.')
    xyz = np.array([row[1:] for row in rows], np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError('Non-finite camera position in the official record.')
    return {'rows': len(rows), 'schema': 'frame filename and three coordinates',
            'matches_selected_frame': any(row[0] == frame for row in rows), 'contains_intrinsics': False,
            'contains_orientation': False, 'contains_explicit_units': False, 'contains_object_origin': False}


def run(args):
    release = read_json(RAW / 'release.json')
    if release['doi'] != '10.6084/m9.figshare.31158847.v1' or release['license']['name'] != 'CC BY 4.0':
        raise ValueError('Unexpected official FoodKit release.')
    file = release['files'][0]
    if file['download_url'] != CDN or file['size'] != ARCHIVE_SIZE or file['id'] != 61402003:
        raise ValueError('Unexpected FoodKit archive identity.')
    directory_path = RAW / 'directory.zip'
    members, ends = directory(directory_path)
    chosen = plan_members(members, ends)
    lengths = Counter(PurePosixPath(name).suffix for name in members)
    amount = sum(end + 1 - m.offset for m, end in chosen)
    print(f'{len(members)} directory entries, {dict(lengths)}. Planned {len(chosen)} ranges, {amount:,} bytes.', flush=True)
    if not args.download:
        return
    sample_path = RAW / 'verified-samples'
    payloads, pending = {}, []
    for m, end in chosen:
        path = sample_file(sample_path, m.name)
        cached = path.read_bytes() if path.exists() else b''
        if len(cached) == m.size and zlib.crc32(cached) == m.crc32:
            payloads[m.name] = cached
        else:
            pending.append((m, end))
    with TemporaryDirectory(prefix='range-', dir=RAW) as tmp, ThreadPoolExecutor(max_workers=4) as pool:
        for (m, end), data in zip(pending, pool.map(lambda item: fetch(*item, Path(tmp)), pending), strict=True):
            payloads[m.name] = data
    sample_path.mkdir(exist_ok=True)
    targets, metadata = {}, []
    for m, end in chosen:
        parts = PurePosixPath(m.name).parts
        destination = sample_file(sample_path, m.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payloads[m.name])
        targets.setdefault(parts[1], {})[parts[2]] = m.name
        metadata.append({'member': m.name, 'local_path': str(destination), 'range_inclusive': [m.offset, end],
                         'member_crc32': f'{m.crc32:08x}', 'uncompressed_bytes': m.size, 'sha256': sha256(destination)})
    samples = {}
    for name, (category, match, mass, vol) in FOLDERS.items():
        files = targets[name]
        samples[name] = {'category_candidate': category, 'category_match': match, 'table2_mass_g': mass,
                         'table2_volume_ml': vol, 'table2_density_g_per_ml': mass / vol, 'scene_files': files,
                         **pair_info(payloads[files['images']], payloads[files['masks_omvs']])}
        if 'locations.txt' in files:
            filename = PurePosixPath(files['images']).name
            samples[name]['coordinate_schema'] = location_info(payloads[files['locations.txt']], filename)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'verified-members.json', {'doi': release['doi'], 'license': release['license'],
                'download_url': CDN, 'dataset_release_metadata_sha256': sha256(RAW / 'release.json'),
                'source_sha256': sha256(Path(__file__)), 'directory_sha256': sha256(directory_path),
                'directory_entries': len(members), 'directory_extensions': dict(lengths),
                'archive_size': ARCHIVE_SIZE, 'verified_range_bytes': amount, 'source_table': PAPER_TABLE,
                'downloaded_range_bytes_this_run': sum(end + 1 - m.offset for m, end in pending),
                'reused_members': len(chosen)-len(pending), 'source_frame_policy': 'numerical midpoint, except croissant frame 0 after empty midpoint',
                'suspect_apple_mass_g': {'table_2': 150, 'methods_example': 182.3}, 'members': metadata,
                'samples': samples, 'camera_used_for_model_fitting': False, 'test_evaluations': 0})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download', action='store_true')
    p.add_argument('--output', type=Path, default=OUTPUT)
    run(p.parse_args())
