"""Extract the existing RGB geometry measurements with official MoGe-2 ViT-B."""

import argparse
from pathlib import Path

from . import metafood3d_v2_moge_features as geometry
from .common import sha256


OUTPUT = Path('research/portionnet/metafood3d-v2-moge-base-v1')
WEIGHTS = Path('models/portionnet/pretrained/moge-2-vitb-normal.pt')
WEIGHT_SHA256 = '16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=geometry.PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--dependencies', type=Path, default=geometry.DEPENDENCIES)
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tokens', type=int, default=400)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if sha256(args.weights) != WEIGHT_SHA256:
        raise ValueError('The MoGe-2 ViT-B checkpoint does not match the official SHA-256.')
    archived = geometry.WEIGHT_HASH
    try:
        geometry.WEIGHT_HASH = WEIGHT_SHA256
        geometry.run(args)
    finally:
        geometry.WEIGHT_HASH = archived


if __name__ == '__main__':
    main()
