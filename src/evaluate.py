"""Evaluate held-out reasoning probes; never used by training."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import torch
from train import device_for, load
from src.data_utils import read_rows

@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--data', type=Path, default=Path('../data'))
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    model, tok = load(args.checkpoint, device)
    stats = defaultdict(lambda: [0, 0, 0])
    pairs = defaultdict(list)
    rows = read_rows(args.data / 'reasoning_test.jsonl')
    for start in range(0, len(rows), args.batch):
        group = rows[start:start + args.batch]
        ids = torch.stack([tok.encode(r['prompt'], model.config.context) for r in group]).to(device)
        logits = model(ids)
        for i, row in enumerate(group):
            pos = (ids[i] == tok.mask).nonzero().flatten()
            if len(pos) != 1:
                raise ValueError('Expected exactly one mask')
            scores = logits[i, pos.item()]
            choices = [tok.ids[w] for w in row['choices']]
            answer = tok.ids[row['answer']]
            forced = choices[scores[choices].argmax().item()] == answer
            full = scores.argmax().item() == answer
            for key in (row['task'], 'all'):
                stats[key][0] += 1
                stats[key][1] += int(forced)
                stats[key][2] += int(full)
            pairs[(row['task'], row['pair_id'])].append(forced)
    for key, (n, forced, full) in sorted(stats.items()):
        selected = [v for (task, _), v in pairs.items() if key == 'all' or task == key]
        print(json.dumps(dict(task=key, count=n, forced_accuracy=forced/n, full_accuracy=full/n,
                              pair_accuracy=sum(len(v)==2 and all(v) for v in selected)/len(selected))))

if __name__ == '__main__':
    main()
