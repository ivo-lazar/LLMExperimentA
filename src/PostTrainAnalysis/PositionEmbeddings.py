import argparse
from pathlib import Path

import torch

from src.train import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path, help='One .pt checkpoint or directory containing epoch_*.pt')
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, required=True, help='New output directory (must not exist)')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--top-k', type=int, default=10)
    args = p.parse_args()

    checkpoints = sorted(args.checkpoint.glob('epoch_*.pt')) if args.checkpoint.is_dir() else [args.checkpoint]
    if not checkpoints or not all(c.is_file() for c in checkpoints):
        p.error('No checkpoint files found')

    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)

    for checkpoint in checkpoints:
        model, tok = load(checkpoint, device)
