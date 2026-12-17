"""Extract a dataset ZIP without executing or loading bundled cache files."""
import argparse
import json
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath


def extract(archive, destination):
    destination = Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Destination is not empty; choose a new extraction directory.')
    with zipfile.ZipFile(archive) as z:
        entries, seen, size = [], set(), 0
        for entry in z.infolist():
            name = entry.filename.replace('\\', '/')
            parts = PurePosixPath(name).parts
            if not parts or name.startswith('/') or '..' in parts or any(':' in p for p in parts):
                raise ValueError(f'Unsafe archive path: {name}')
            mode = entry.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f'Symlink in archive: {name}')
            if '__MACOSX' in parts or parts[-1] == '.DS_Store' or parts[-1].endswith('.cache'):
                continue
            target = destination.joinpath(*parts).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Archive path escapes destination.')
            key = str(target).casefold()
            if key in seen:
                raise ValueError(f'Duplicate archive target: {name}')
            seen.add(key)
            size += entry.file_size
            entries.append((entry, target))
        if size > 20_000_000_000 or len(entries) > 200000:
            raise ValueError('Archive exceeds extraction limits.')
        if shutil.disk_usage(destination.parent).free < size + 1_000_000_000:
            raise ValueError('Insufficient disk space.')
        destination.mkdir(parents=True, exist_ok=True)
        count = 0
        for entry, target in entries:
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(entry) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                count += 1
                if count % 5000 == 0:
                    print(json.dumps({'extracted': count}), flush=True)
        print(json.dumps({'files': count, 'bytes': size, 'destination': str(destination)}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    args = p.parse_args()
    extract(args.archive, args.destination)
