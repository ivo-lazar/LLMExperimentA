"""Detailed reasoning evaluation for LLMExperimentA. No training or weight changes."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import torch
from src.data_utils import read_rows
from src.train import load, device_for

METRICS = ('forced_accuracy', 'full_accuracy', 'pair_accuracy', 'full_pair_accuracy',
           'mean_margin', 'median_margin', 'mean_rank', 'mean_reciprocal_rank',
           'mean_answer_probability', 'mean_forced_probability')


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_row(file, row):
    file.write(json.dumps(row, allow_nan=False) + '\n')


def summarize(task, records, pairs):
    return dict(task=task, count=len(records), pair_count=len(pairs),
                forced_accuracy=mean(int(r['forced_correct']) for r in records),
                full_accuracy=mean(int(r['full_correct']) for r in records),
                pair_accuracy=mean(int(p['forced_pair_correct']) for p in pairs),
                full_pair_accuracy=mean(int(p['full_pair_correct']) for p in pairs),
                mean_margin=mean(r['margin'] for r in records),
                median_margin=median(r['margin'] for r in records),
                mean_rank=mean(r['answer_rank'] for r in records),
                mean_reciprocal_rank=mean(1/r['answer_rank'] for r in records),
                mean_answer_probability=mean(r['answer_probability'] for r in records),
                mean_forced_probability=mean(r['forced_answer_probability'] for r in records))


@torch.no_grad()
def evaluate(checkpoint, rows, vocab, args, device, destination):
    model, tok = load(checkpoint, device)
    model.eval()
    if list(tok.vocab) != vocab:
        raise ValueError(f'Vocabulary mismatch: {checkpoint}')
    destination.mkdir()
    records, groups = [], defaultdict(list)
    with (destination / 'predictions.jsonl').open('w', encoding='utf-8') as output:
        for start in range(0, len(rows), args.batch):
            batch = rows[start:start + args.batch]
            ids = torch.stack([tok.encode(r['prompt'], model.config.context) for r in batch])
            masks = ids == tok.mask
            if not torch.all(masks.sum(dim=1) == 1):
                raise ValueError('Expected exactly one mask per prompt')
            if (ids == tok.unk).any():
                raise ValueError('Unexpected unknown token in evaluation prompt')
            positions = masks.long().argmax(dim=1)
            logits = model(ids.to(device))[torch.arange(len(batch), device=device), positions.to(device)].cpu()
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite output logits')
            for i, (row, scores) in enumerate(zip(batch, logits)):
                choices = [tok.ids[w] for w in row['choices']]
                answer = tok.ids[row['answer']]
                wrong = next(c for c in choices if c != answer)
                forced = choices[scores[choices].argmax().item()]
                full = scores.argmax().item()
                probs = scores.softmax(dim=-1)
                # Stable sort breaks ties by vocabulary ID, as full argmax does.
                # Forced-choice ties retain the original candidate order.
                order = scores.argsort(descending=True, stable=True).tolist()
                record = dict(row, question_id=start+i, mask_position=positions[i].item(),
                              forced_prediction=tok.vocab[forced], full_prediction=tok.vocab[full],
                              forced_correct=forced == answer, full_correct=full == answer,
                              correct_logit=scores[answer].item(), incorrect_logit=scores[wrong].item(),
                              incorrect_candidate=tok.vocab[wrong],
                              margin=scores[answer].item()-scores[wrong].item(),
                              forced_tie=bool(scores[answer] == scores[wrong]),
                              answer_rank=order.index(answer)+1,
                              answer_probability=probs[answer].item(),
                              forced_answer_probability=scores[choices].softmax(0)[choices.index(answer)].item(),
                              top_predictions=[dict(token=tok.vocab[j], logit=scores[j].item(),
                                                    probability=probs[j].item()) for j in order[:args.top_k]],
                              logits=scores.tolist())
                write_row(output, record)
                compact = {k:v for k,v in record.items() if k not in ('logits','top_predictions','prompt')}
                records.append(compact)
                groups[(row['task'], row['pair_id'])].append(compact)
    pairs = []
    with (destination / 'pairs.jsonl').open('w', encoding='utf-8') as output:
        for (task, pair_id), members in sorted(groups.items()):
            pair = dict(task=task, pair_id=pair_id, question_ids=[r['question_id'] for r in members],
                        forced_pair_correct=all(r['forced_correct'] for r in members),
                        full_pair_correct=all(r['full_correct'] for r in members),
                        margins=[r['margin'] for r in members], answers=[r['answer'] for r in members],
                        forced_predictions=[r['forced_prediction'] for r in members],
                        full_predictions=[r['full_prediction'] for r in members])
            pairs.append(pair)
            write_row(output, pair)
    tasks = sorted({r['task'] for r in records})
    summaries = [summarize(t, [r for r in records if r['task']==t],
                           [p for p in pairs if p['task']==t]) for t in tasks]
    macro = dict(task='macro', count=len(records), pair_count=len(pairs),
                 **{k:mean(s[k] for s in summaries) for k in METRICS})
    summaries += [summarize('all', records, pairs), macro]
    dump(destination / 'summary.json', summaries)
    with (destination / 'confusion.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['task','mode','answer','prediction','count'])
        counts = Counter((r['task'], mode, r['answer'], r[mode+'_prediction'])
                         for r in records for mode in ('forced','full'))
        writer.writerows([*key, count] for key, count in sorted(counts.items()))
    s = summaries[-2]
    print(f'{checkpoint.name}: forced={s["forced_accuracy"]:.4%}, full={s["full_accuracy"]:.4%}, pair={s["pair_accuracy"]:.4%}', flush=True)
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path, help='One .pt checkpoint or directory containing epoch_*.pt')
    p.add_argument('--data', type=Path, default=Path('../data'))
    p.add_argument('--out', type=Path, required=True, help='New output directory (must not exist)')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--device', default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--top-k', type=int, default=10)
    args = p.parse_args()
    if min(args.batch, args.threads, args.top_k) < 1:
        p.error('batch, threads and top-k must be positive')
    if args.out.exists():
        p.error('Output directory already exists; choose a new directory')
    checkpoints = sorted(args.checkpoint.glob('epoch_*.pt')) if args.checkpoint.is_dir() else [args.checkpoint]
    if not checkpoints or not all(c.is_file() for c in checkpoints):
        p.error('No checkpoint files found')
    test_path = args.data / 'reasoning_test.jsonl'
    vocab_path = args.data / 'vocab.json'
    rows = read_rows(test_path)
    vocab = json.loads(vocab_path.read_text(encoding='utf-8'))
    if not rows or len(set(vocab)) != len(vocab):
        p.error('Empty dataset or duplicate vocabulary entries')
    counts = Counter()
    for r in rows:
        if (len(r['choices']) != 2 or len(set(r['choices'])) != 2 or
                r['answer'] not in r['choices'] or not set(r['choices']) <= set(vocab)):
            p.error(f'Invalid candidate answers: {r}')
        if r['task'] in ('all','macro'):
            p.error('Reserved task name')
        counts[(r['task'],r['pair_id'])] += 1
    if any(n != 2 for n in counts.values()):
        p.error('Every task/pair_id must contain exactly two questions')
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    args.out.mkdir(parents=True)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    dump(args.out / 'vocab.json', vocab)
    dump(args.out / 'metadata.json', dict(schema_version=1, device=str(device), torch_version=str(torch.__version__),
                                          batch=args.batch, threads=args.threads, top_k=args.top_k, questions=len(rows),
                                          test_sha256=digest(test_path), vocab_sha256=digest(vocab_path),
                                          checkpoints=[dict(name=c.name, sha256=digest(c)) for c in checkpoints],
                                          logit_order='vocab.json list order', question_id='zero-based row index in reasoning_test.jsonl',
                                          rank_tie_rule='ascending vocabulary ID', forced_tie_rule='first candidate',
                                          macro_definition='unweighted mean of task-level metrics, including task medians'))
    with (args.out / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['checkpoint','task','count','pair_count',*METRICS])
        writer.writeheader()
        for checkpoint in checkpoints:
            summaries = evaluate(checkpoint, rows, vocab, args, device, args.out / checkpoint.stem)
            writer.writerows(dict(checkpoint=checkpoint.name, **s) for s in summaries)
            f.flush()


if __name__ == '__main__':
    main()
