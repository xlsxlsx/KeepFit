"""Repeat the two MetaFood3D v2 region experiments on the fixed split."""

import argparse
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

from . import metafood3d_v2_regions as pooling
from . import metafood3d_v2_regions_refine as refinement
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/metafood3d-v2-regions-seeds-v1')
REPLICATION_SEEDS = (13, 2023)
ANNOTATIONS = ('region-annotations.json', 'guard-food-only.json')


def original_recipe(prior):
    original = read_json(prior / 'evidence-manifest.json')
    files = {name: prior / name for name in (*ANNOTATIONS, 'results.json', 'refine/results.json')}
    files.update({f'code/{Path(module.__file__).name}': Path(module.__file__) for module in (pooling, refinement)})
    for name, path in files.items():
        if sha256(path) != original[name]['sha256']:
            raise ValueError(f'The seed-7 study changed at {name}.')
    return {name: original[name]['sha256'] for name in files}


def run(args):
    recipe = original_recipe(args.prior)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'replication-protocol.json',
                {'additional_seeds_authorized_by_user': list(REPLICATION_SEEDS),
                 'seeds_in_this_run': args.seeds,
                 'scope': 'Reseed the region classifier, grouped regression folds, and residual heads.',
                 'shared': 'Split, annotations, image encoders, and original calibrated volume and energy reference.',
                 'original_gate': pooling.GATE, 'original_seed': pooling.SCREEN_SEED,
                 'original_study': str(args.prior), 'original_recipe_sha256': recipe,
                 'runner_sha256': sha256(Path(__file__))})
    for seed in args.seeds:
        output = args.output / f'seed-{seed}'
        output.mkdir(parents=True, exist_ok=True)
        for name in ANNOTATIONS:
            copyfile(args.prior / name, output / name)
        print(f'Running seed {seed}: region classification and grouped regression.', flush=True)
        pooling.run(argparse.Namespace(seed=seed, prepared=args.prepared, assets=args.assets,
                                       output=output, annotations=output / ANNOTATIONS[0]))
        print(f'Running seed {seed}: vessel guard and anchored residual fit.', flush=True)
        # The original refinement is pinned for the seed-7 report.
        with patch.object(refinement, 'SCREEN_SEED', seed):
            refinement.run(argparse.Namespace(prepared=args.prepared, assets=args.assets,
                                              study=output, output=output / 'refine'))
        print(f'Completed both region experiments for seed {seed}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=pooling.PREPARED)
    parser.add_argument('--assets', type=Path, default=pooling.ASSETS)
    parser.add_argument('--prior', type=Path, default=pooling.OUTPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--seeds', nargs='+', type=int, choices=REPLICATION_SEEDS, default=list(REPLICATION_SEEDS))
    options = parser.parse_args()
    if len(options.seeds) != len(set(options.seeds)):
        parser.error('Provide each seed once.')
    run(options)
