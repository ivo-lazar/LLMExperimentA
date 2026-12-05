"""Word-level tokenization and dynamic MLM corruption."""
import json
import re
import torch

class Tokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.ids = {word: i for i, word in enumerate(vocab)}
        self.pad, self.unk, self.mask, self.cls, self.sep = (
            self.ids[x] for x in ('[PAD]', '[UNK]', '[MASK]', '[CLS]', '[SEP]'))
        self.special = {self.pad, self.unk, self.mask, self.cls, self.sep}

    def encode(self, text, context):
        words = re.findall(r'\[MASK\]|[a-z]+|[^\w\s]', text, flags=re.I)
        ids = [self.cls] + [self.ids.get(w.upper() if w.lower() == '[mask]'
                                        else w.lower(), self.unk) for w in words] + [self.sep]
        if len(ids) > context:
            raise ValueError(f'Passage length {len(ids)} exceeds context {context}')
        return torch.tensor(ids + [self.pad] * (context - len(ids)), dtype=torch.long)


def read_rows(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def mask_batch(ids, tokenizer, probability=.15, generator=None):
    """BERT-style 80% MASK, 10% random token, 10% unchanged, targets only at selected positions."""
    eligible = torch.ones_like(ids, dtype=torch.bool)
    for special in tokenizer.special:
        eligible &= ids != special
    selected = (torch.rand(ids.shape, generator=generator) < probability) & eligible
    # Prevent an empty loss for short passages.
    for i in (~selected.any(dim=1) & eligible.any(dim=1)).nonzero().flatten().tolist():
        candidates = eligible[i].nonzero().flatten()
        selected[i, candidates[torch.randint(len(candidates), (1,), generator=generator)]] = True
    targets = ids.clone()
    targets[~selected] = -100
    corrupted = ids.clone()
    draw = torch.rand(ids.shape, generator=generator)
    corrupted[selected & (draw < .8)] = tokenizer.mask
    ordinary = torch.tensor([i for i in range(len(tokenizer.vocab)) if i not in tokenizer.special])
    replacements = ordinary[torch.randint(len(ordinary), ids.shape, generator=generator)]
    random_mask = selected & (draw >= .8) & (draw < .9)
    corrupted[random_mask] = replacements[random_mask]
    return corrupted, targets
