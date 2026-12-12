"""Experiment A.01: measure positional embedding drift and training exposure.
Run from LLMExperimentA; requires PyTorch and the original data_utils.py.
No training, checkpoint modification or GPU required.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch
from src.data_utils import Tokenizer, read_rows


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints', type=Path, help='Directory containing epoch_*.pt')
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/position_analysis'))
    p.add_argument('--limit', type=int, default=None, help='Training passage limit; defaults to settings.json or all')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 0):
        p.error('threads must be positive and limit nonnegative')
    torch.set_num_threads(args.threads)
    paths = sorted(args.checkpoints.glob('epoch_*.pt'))

    ###Load initial checkpoint
    initial = load_checkpoint(args.checkpoints / 'epoch_000.pt')

    ###Check that we really have an initial checkpoint i.e. 0 epoch checkpoint and do some other validations
    if initial['epoch'] != 0:
        raise ValueError('Initial checkpoint must have epoch 0')
    config = initial['config']
    vocab = initial['vocab']
    if vocab != json.loads((args.data / 'vocab.json').read_text(encoding='utf-8')):
        raise ValueError('Dataset vocabulary differs from checkpoint')
    tok = Tokenizer(vocab)
    context = config['context']
    key = 'position_embedding.weight'
    base = initial['model'][key].double()
    if tuple(base.shape) != (context, config['dim']):
        raise ValueError('Unexpected positional embedding shape')
    settings_path = args.checkpoints / 'settings.json'
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    limit = args.limit if args.limit is not None else settings.get('limit', 0)
    training_data = read_rows(args.data / 'train.jsonl')
    if limit:
        training_data = training_data[:limit]
    if not training_data:
        raise ValueError('Empty training corpus')
    counts = [Counter() for _ in range(context)]
    for row in training_data:
        for pos, idx in enumerate(tok.encode(row['text'], context).tolist()):
            counts[pos][idx] += 1
    coverage = []
    frequencies = []
    for pos, c in enumerate(counts):
        ordinary = sum(n for idx, n in c.items() if idx not in tok.special)
        nonpad = len(training_data) - c[tok.pad]
        coverage.append(dict(position=pos, ordinary_count=ordinary,
                             nonpadding_count=nonpad, padding_count=c[tok.pad],
                             cls_count=c[tok.cls], sep_count=c[tok.sep],
                             unk_count=c[tok.unk], mask_count=c[tok.mask],
                             ordinary_fraction=ordinary / len(training_data),
                             coverage='ordinary' if ordinary else 'special_only' if nonpad else 'padding_only'))
        for idx, n in c.most_common():
            frequencies.append(dict(position=pos, token=vocab[idx], count=n))
    # Inspect evaluation mask positions using the identical tokenizer.
    masks = Counter()
    for row in read_rows(args.data / 'reasoning_test.jsonl'):
        positions = (tok.encode(row['prompt'], context) == tok.mask).nonzero().flatten().tolist()
        if len(positions) != 1:
            raise ValueError('Expected exactly one evaluation mask')
        masks[row['task'], positions[0]] += 1
    mask_rows = [dict(task=task, question_count=n, **coverage[pos])
                 for (task, pos), n in sorted(masks.items())]
    results = []
    summaries = []
    seen = set()
    for path in paths:
        ck = load_checkpoint(path)
        epoch = ck['epoch']
        if epoch in seen or ck['config'] != config or ck['vocab'] != vocab:
            raise ValueError(f'Incompatible or duplicate checkpoint: {path}')
        seen.add(epoch)
        w = ck['model'][key].double()
        if w.shape != base.shape or not torch.isfinite(w).all():
            raise ValueError(f'Invalid embeddings: {path}')
        drift = (w-base).norm(dim=1)
        initial_norm = base.norm(dim=1)
        norm = w.norm(dim=1)
        cosine = torch.nn.functional.cosine_similarity(w, base, dim=1)
        # Original train.py uses AdamW with constant lr and default weight decay.
        # Derive the decay-only reference from recorded optimizer step count,
        # only if all parameter groups agree on step and hyperparameters.
        decay = 1.0 if epoch == 0 else None
        opt = ck.get('optimizer')
        if epoch and opt and len(opt['param_groups']) == 1:
            group = opt['param_groups'][0]
            steps = {float(s['step']) for s in opt['state'].values() if 'step' in s}
            if len(steps) == 1 and 'lr' in group and 'weight_decay' in group:
                decay = (1-group['lr']*group['weight_decay'])**steps.pop()
        adjusted = (w-base*decay).norm(dim=1) if decay is not None else None
        for pos in range(context):
            results.append(dict(epoch=epoch, **coverage[pos], initial_norm=initial_norm[pos].item(),
                                current_norm=norm[pos].item(), l2_change=drift[pos].item(),
                                relative_change=drift[pos].item()/max(initial_norm[pos].item(), 1e-30),
                                cosine_similarity=cosine[pos].item(), decay_factor=decay,
                                decay_only_residual=adjusted[pos].item() if adjusted is not None else None))
        for category in ('ordinary','special_only','padding_only'):
            indices = [r['position'] for r in coverage if r['coverage']==category]
            if indices:
                summaries.append(dict(epoch=epoch, coverage=category, positions=len(indices),
                                      mean_l2_change=drift[indices].mean().item(),
                                      max_l2_change=drift[indices].max().item(),
                                      mean_decay_only_residual=adjusted[indices].mean().item() if adjusted is not None else None))
        print(f'Epoch {epoch:03d}: mean L2 change {drift.mean():.6f}', flush=True)
    if not results:
        raise ValueError('No checkpoints found')
    results.sort(key=lambda r: (r['epoch'],r['position']))
    summaries.sort(key=lambda r: (r['epoch'],r['coverage']))
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / 'position_coverage.csv', coverage)
    write_csv(args.out / 'token_frequencies.csv', frequencies)
    write_csv(args.out / 'evaluation_mask_coverage.csv', mask_rows)
    write_csv(args.out / 'embedding_changes.csv', results)
    write_csv(args.out / 'epoch_summary.csv', summaries)
    (args.out / 'metadata.json').write_text(json.dumps(dict(config=config, training_passages=len(training_data),
        training_limit=limit, epochs=sorted(seen), settings=settings,
        decay_note='Reference assumes constant saved learning rate and weight decay, as in original train.py; FP32 rounding may cause small residuals.',
        coverage_note='Counts are from uncorrupted training inputs; ordinary tokens are eligible for MLM, special nonpadding tokens can receive indirect gradients.'), indent=2), encoding='utf-8')
    print(f'Training passages: {len(training_data):,}; epochs: {sorted(seen)}')
    print('Padding-only positions:', [r['position'] for r in coverage if r['coverage']=='padding_only'])
    print('Results:', args.out)

    # Optional figures. CSV analysis works without matplotlib.
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('Optional charts skipped (install matplotlib to enable).')
        return
    final_epoch = max(seen)
    final = [r for r in results if r['epoch']==final_epoch]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(range(context), [r['l2_change'] for r in final])
    ax.set(xlabel='Zero-based token position', ylabel='L2 change from epoch 0', title=f'Positional embedding drift: epoch {final_epoch}')
    fig.tight_layout(); fig.savefig(args.out / 'final_drift.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(range(context), [r['ordinary_count'] for r in coverage], label='Ordinary tokens')
    ax.plot(range(context), [r['nonpadding_count'] for r in coverage], label='All non-padding tokens')
    ax.set(xlabel='Zero-based token position', ylabel='Training passages', title='Training position coverage'); ax.legend()
    fig.tight_layout(); fig.savefig(args.out / 'coverage.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    for category in ('ordinary','special_only','padding_only'):
        group = [r for r in summaries if r['coverage']==category]
        if group:
            ax.plot([r['epoch'] for r in group], [r['mean_l2_change'] for r in group], marker='o', label=category)
    ax.set(xlabel='Epoch', ylabel='Mean L2 change', title='Embedding drift by exposure'); ax.legend()
    fig.tight_layout(); fig.savefig(args.out / 'epoch_drift.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
