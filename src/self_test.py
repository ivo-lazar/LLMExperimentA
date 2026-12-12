"""Verify tensor shapes, padding, bidirectionality, masking, gradients and interventions."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from model import Config, Transformer
from src.data_utils import Tokenizer, mask_batch, read_rows

def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tok = Tokenizer(json.loads(Path('../data/vocab.json').read_text()))
    model = Transformer(Config(vocab_size=len(tok.vocab), dropout=0))
    ids = torch.tensor([[tok.cls, 10, 11, tok.mask, tok.sep, tok.pad]])
    logits, trace = model(ids, trace=True)
    assert logits.shape == (1, 6, len(tok.vocab))
    a = trace['layers'][0]['attention']
    assert a.shape == (1, 4, 6, 6)
    assert torch.all(a[..., 5] == 0)
    assert torch.all(a[..., 0, 3] > 0)
    assert torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1)), atol=1e-6)
    loss = F.cross_entropy(logits[:, 3], torch.tensor([12]))
    loss.backward()
    assert model.blocks[0].attention.q.weight.grad is not None
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    optimizer.step()
    _, ablated = model(ids, trace=True, disabled_heads={0: [1]}, disabled_ffns=[1])
    assert torch.all(ablated['layers'][0]['head_outputs'][:, 1] == 0)
    assert torch.all(ablated['layers'][1]['ffn_output'] == 0)
    train = read_rows(Path('../data/train.jsonl'))
    val = read_rows(Path('../data/validation.jsonl'))
    assert not {r['text'] for r in train} & {r['text'] for r in val}
    for row in train + val:
        encoded = tok.encode(row['text'], 64)
        assert tok.unk not in encoded
    for row in read_rows(Path('../data/reasoning_test.jsonl')):
        encoded = tok.encode(row['prompt'], 64)
        assert (encoded == tok.mask).sum() == 1 and tok.unk not in encoded
    original = torch.stack([tok.encode(r['text'], 64) for r in train[:32]])
    corrupted, targets = mask_batch(original, tok, generator=torch.Generator().manual_seed(42))
    assert torch.all(targets[original == tok.pad] == -100)
    assert (targets != -100).any(dim=1).all()
    assert torch.equal(targets[targets != -100], original[targets != -100])
    print('All checks passed. Parameters:', sum(p.numel() for p in model.parameters()))

if __name__ == '__main__':
    main()
