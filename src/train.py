"""Train from random initialization; save every epoch and fixed-mask validation metrics."""
import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from model import Config, Transformer
from src.data_utils import Tokenizer, read_rows, mask_batch


def device_for(name):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)


@torch.no_grad()
def validate(model, fixed, device):
    model.eval()
    loss_sum = correct = count = 0
    for ids, target in fixed:
        ids, target = ids.to(device), target.to(device)
        logits = model(ids)
        loss_sum += F.cross_entropy(logits.flatten(0, 1), target.flatten(),
                                    ignore_index=-100, reduction='sum').item()
        correct += ((logits.argmax(-1) == target) & (target != -100)).sum().item()
        count += (target != -100).sum().item()
    return dict(loss=loss_sum / count, accuracy=correct / count)


def save(path, model, tokenizer, epoch, optimizer=None):
    payload = dict(config=asdict(model.config), vocab=tokenizer.vocab,
                   model=model.state_dict(), epoch=epoch)
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
    torch.save(payload, path)


def load(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    tok = Tokenizer(checkpoint['vocab'])
    model = Transformer(Config(**checkpoint['config']), tok.pad).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval(), tok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('../data'))
    p.add_argument('--out', type=Path, default=Path('runs/random'))
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--ff-dim', type=int, default=512)
    p.add_argument('--context', type=int, default=64)
    p.add_argument('--lr', type=float, default=.0003)
    p.add_argument('--mask', type=float, default=.15)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0, help='Limit examples for smoke testing')
    p.add_argument('--order', choices=['random', 'curriculum'], default='random')
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if not 0 < args.mask <= 1 or min(args.epochs, args.batch, args.threads) < 1:
        p.error('Positive epochs/batch/threads and masking probability in (0,1] required')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = device_for(args.device)
    tok = Tokenizer(json.loads((args.data / 'vocab.json').read_text()))
    c = Config(vocab_size=len(tok.vocab), dim=args.dim, layers=args.layers,
               heads=args.heads, ff_dim=args.ff_dim, context=args.context)
    rows = read_rows(args.data / 'train.jsonl')
    val = read_rows(args.data / 'validation.jsonl')
    if args.limit:
        rows, val = rows[:args.limit], val[:args.limit]
    train_ids = torch.stack([tok.encode(row['text'], c.context) for row in rows])
    val_ids = torch.stack([tok.encode(row['text'], c.context) for row in val])
    fixed_rng = torch.Generator().manual_seed(12345)
    # Fix masks per passage independently of the training batch size.
    fixed_ids, fixed_targets = mask_batch(val_ids, tok, args.mask, fixed_rng)
    fixed = list(DataLoader(torch.utils.data.TensorDataset(fixed_ids, fixed_targets), batch_size=args.batch))
    model = Transformer(c, tok.pad).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'epoch_000.pt').exists():
        raise FileExistsError('Output already contains a run; select another --out directory')
    (args.out / 'settings.json').write_text(json.dumps(vars(args), default=str, indent=2))
    save(args.out / 'epoch_000.pt', model, tok, 0)
    print(f'Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    stages = ('properties', 'spatial', 'comparison', 'movement')
    stage_ids = [torch.tensor([i for i, row in enumerate(rows) if row['stage'] == stage],
                              dtype=torch.long) for stage in stages]
    rng = torch.Generator().manual_seed(args.seed)
    mask_rng = torch.Generator().manual_seed(args.seed + 100)
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        if args.order == 'curriculum':
            order = torch.cat([indices[torch.randperm(len(indices), generator=rng)] for indices in stage_ids])
        else:
            order = torch.randperm(len(rows), generator=rng)
        # Identical per-example corruptions for equal seeds/epochs across training orders.
        masked, targets = mask_batch(train_ids, tok, args.mask, mask_rng)
        total_loss = count = 0
        for step, indices in enumerate(order.split(args.batch), 1):
            ids, target = masked[indices].to(device), targets[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(ids)
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            n = (target != -100).sum().item()
            total_loss += loss.item() * n
            count += n
            if step % 100 == 0:
                print(f'epoch {epoch} step {step}/{(len(rows)+args.batch-1)//args.batch} loss {loss.item():.4f}', flush=True)
        metrics = dict(epoch=epoch, train_loss=total_loss / count,
                       validation=validate(model, fixed, device), seconds=time.perf_counter()-start)
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        save(args.out / f'epoch_{epoch:03d}.pt', model, tok, epoch, optimizer)
        (args.out / 'history.json').write_text(json.dumps(history, indent=2))

if __name__ == '__main__':
    main()
