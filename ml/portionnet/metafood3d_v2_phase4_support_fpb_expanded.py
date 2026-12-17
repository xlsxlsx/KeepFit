"""Replay the same grouped FPB experiment on the expanded author training cohort."""

import argparse

from . import metafood3d_v2_phase4_support_fpb as study
from . import metafood3d_v2_phase4_support_fpb_expand as source


def run(stage):
    # The evaluator and thresholds are identical to the first pilot. Only the signed input
    # cohort changes, and output is kept separate for a reproducible matched comparison.
    original_output, original_classes = study.OUTPUT, study.fpb.CLASSES
    try:
        study.OUTPUT, study.fpb.CLASSES = source.OUTPUT, source.CLASS_MAP
        study.run(argparse.Namespace(stage=stage, output=source.OUTPUT))
    finally:
        study.OUTPUT, study.fpb.CLASSES = original_output, original_classes


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    run(p.parse_args().stage)
