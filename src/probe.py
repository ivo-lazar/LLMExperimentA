"""Predict masked tokens, save internal tensors and perform head/FFN ablations."""
import argparse
from collections import defaultdict
from pathlib import Path
import torch
from train import device_for, load

@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('text')
    p.add_argument('--trace', type=Path)
    p.add_argument('--disable-head', action='append', default=[], metavar='LAYER:HEAD')
    p.add_argument('--disable-ffn', action='append', type=int, default=[])
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    device = device_for(args.device)
    model, tok = load(args.checkpoint, device)
    disabled = defaultdict(list)
    for value in args.disable_head:
        layer, head = map(int, value.split(':'))
        if not (0 <= layer < model.config.layers and 0 <= head < model.config.heads):
            p.error('Layer/head indexes are zero-based and must be in range')
        disabled[layer].append(head)
    if any(not 0 <= i < model.config.layers for i in args.disable_ffn):
        p.error('FFN indexes must be in range')
    ids = tok.encode(args.text, model.config.context).unsqueeze(0).to(device)
    logits, trace = model(ids, trace=True, disabled_heads=disabled, disabled_ffns=args.disable_ffn)
    for pos in (ids[0] == tok.mask).nonzero().flatten().tolist():
        probabilities = logits[0, pos].softmax(-1)
        values, indices = probabilities.topk(min(10, len(tok.vocab)))
        print(f'Mask at position {pos}:', [(tok.vocab[i], round(prob, 5)) for prob, i in zip(values.tolist(), indices.tolist())])
    if args.trace:
        def cpu(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu()
            if isinstance(value, dict):
                return {k: cpu(v) for k, v in value.items()}
            if isinstance(value, list):
                return [cpu(v) for v in value]
            return value
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cpu(dict(tokens=[tok.vocab[i] for i in ids[0].tolist()], logits=logits,
                            trace=trace, weights=dict(model.named_parameters()))), args.trace)
        print('Saved', args.trace)

if __name__ == '__main__':
    main()
