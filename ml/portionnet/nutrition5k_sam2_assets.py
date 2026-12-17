"""Download the official SAM 2.1 Tiny assets for local, offline inference."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import urllib.request


ASSETS = Path('.cache/nutrition5k-sam2-assets')
SOURCE = 'https://github.com/facebookresearch/sam2'
WEIGHTS = 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt'
REVISION = '2b90b9f5ceec907a1c18123530e92e794ad901a4'
CHECKPOINT_SHA256 = '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69'


def fetch(url, target, byte_limit, timeout=30):
    request = urllib.request.Request(url, headers={'User-Agent': 'KeepFit local research/1.0'})
    temporary = target.with_suffix(target.suffix + '.part')
    received = 0
    with urllib.request.urlopen(request, timeout=timeout) as response, temporary.open('wb') as stream:
        while block := response.read(1 << 20):
            received += len(block)
            if received > byte_limit:
                raise ValueError(f'Asset exceeds {byte_limit:,} bytes')
            stream.write(block)
    temporary.replace(target)


def download():
    ASSETS.mkdir(parents=True, exist_ok=True)
    manifest = ASSETS / 'sources.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding='utf-8'))
        if previous['commit'] != REVISION or previous['checkpoint_sha256'] != CHECKPOINT_SHA256:
            raise ValueError('Cached SAM2 provenance differs from the experiment revision')
        print(f'SAM2 assets already available at {ASSETS}', flush=True)
        return
    source_folder = ASSETS / 'source'
    checkpoint = ASSETS / 'sam2.1_hiera_tiny.pt'
    source_url = f'https://raw.githubusercontent.com/facebookresearch/sam2/{REVISION}/'
    tree_url = f'https://api.github.com/repos/facebookresearch/sam2/git/trees/{REVISION}?recursive=1'
    tree = ASSETS / 'source-tree.json'

    def download_checkpoint():
        if checkpoint.exists():
            return WEIGHTS
        try:
            fetch(WEIGHTS, checkpoint, 200_000_000, 18)
            url = WEIGHTS
        except OSError as error:
            print(f'Checkpoint CDN unavailable: {error}. Trying official Meta Hugging Face mirror.', flush=True)
            url = 'https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/main/sam2.1_hiera_tiny.pt'
            fetch(url, checkpoint, 200_000_000)
        print(f'Checkpoint downloaded: {checkpoint.stat().st_size:,} bytes', flush=True)
        return url

    def download_source(name):
        relative = PurePosixPath(name).parts
        if not relative or any(part in ('..', '.', '/') or '\\' in part or ':' in part for part in relative):
            raise ValueError('Unsafe source path')
        output = source_folder.joinpath(*relative)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not output.exists():
            fetch(source_url + name, output, 2_000_000)
        with output.open('rb') as stream:
            return name, hashlib.file_digest(stream, 'sha256').hexdigest()

    with ThreadPoolExecutor(max_workers=10) as pool:
        checkpoint_job = pool.submit(download_checkpoint)
        if not tree.exists():
            fetch(tree_url, tree, 2_000_000)
        listing = json.loads(tree.read_text())
        assert not listing['truncated']
        names = [entry['path'] for entry in listing['tree'] if entry['type'] == 'blob' and
                 (entry['path'] == 'LICENSE' or entry['path'].startswith('sam2/') and entry['path'].endswith(('.py', '.yaml')))]
        file_shas = dict(pool.map(download_source, names))
        print(f'Official SAM2 source loaded ({len(file_shas)} files)', flush=True)
        checkpoint_url = checkpoint_job.result()

    with checkpoint.open('rb') as stream:
        checkpoint_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    if checkpoint_sha != CHECKPOINT_SHA256:
        raise ValueError('SAM2 checkpoint differs from the experiment checkpoint')
    result = {'official_repository': SOURCE, 'commit': REVISION, 'source_url': source_url,
              'checkpoint_url': checkpoint_url, 'license': 'Apache-2.0',
              'source_sha256': file_shas,
              'checkpoint_sha256': checkpoint_sha,
              'checkpoint_bytes': checkpoint.stat().st_size}
    manifest.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'SAM2 assets verified at {ASSETS}', flush=True)


if __name__ == '__main__':
    download()
