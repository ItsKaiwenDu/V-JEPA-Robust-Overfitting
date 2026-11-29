#!/usr/bin/env python3
"""Prepare staged UCF-101 clips with two deterministic decodes per video."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifests', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--panel',
        choices=('exploration', 'confirmation', 'test'),
        default='exploration',
        help='Which staged panel group to decode (default: exploration = train + exploration_validation).',
    )
    args = parser.parse_args()
    import torch
    from datasets.staged_preparation import prepare_exploration, prepare_panels

    torch.set_num_threads(4)
    if args.panel == 'exploration':
        report = prepare_exploration(ROOT, args.manifests, args.archive, args.output)
    elif args.panel == 'confirmation':
        report = prepare_panels(ROOT, args.manifests, args.archive, args.output, panels=('confirmation_validation',))
    else:
        report = prepare_panels(ROOT, args.manifests, args.archive, args.output, panels=('test',))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
