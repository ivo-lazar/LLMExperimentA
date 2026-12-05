# Experiment A — Miniature linguistic world (v0.1)

A synthetic English pretraining corpus for a randomly initialized bidirectional Transformer. Each line is a separate world; properties and relations may change between worlds. Generated with seed 42. No external dependencies.

## Files
- `data/train.jsonl`: shuffled passages with stage labels, for random or curriculum training.
- `data/train.txt`: same training passages, one per line (convenience copy).
- `data/validation.jsonl`: separate passages for masked-language-model validation.
- `data/reasoning_test.jsonl`: masked prompts, expected answer, two candidate words, and counterfactual pair ID. Never train on this file.
- `data/vocab.json`: ordered word vocabulary; list index is token ID.
- `data/stats.json`: generated counts and exact overlap checks.
- `generate.py`: reproducible generator. Run `python generate.py --seed 42 --tokens 1000000 --out data`.

## Tokenization and training
Use `re.findall(r'\[MASK\]|[a-z]+|[^\w\s]', text)` on lowercase ordinary text while preserving the literal uppercase `[MASK]` in test prompts (e.g. split around `[MASK]` before lowercasing). Periods are independent tokens. Add CLS and SEP if desired, pad to 64 tokens, and mask randomly selected non-special tokens (e.g. 15%). Compute loss only on selected positions. Do not mask padding. Do not concatenate separate worlds without boundaries. Train on train.jsonl OR train.txt, not both. For curriculum experiments use the stage order properties, spatial, comparison, movement; compare against shuffled training with matched token exposures, optimizer steps and multiple seeds.

## Evaluation
For each test prompt compare logits at [MASK] for the two choices, and report both forced-choice accuracy and full-vocabulary accuracy. Report pair accuracy (both counterfactuals correct), per task. Chance for balanced two-choice individual accuracy is 50%; independent random pair accuracy is 25%. Fix evaluation masks for validation across checkpoints. Reserve reasoning_test for final evaluation; generate a separate development probe set if tuning on reasoning outcomes.

## Limitations
This is a pilot template-generated corpus, not natural English or a comprehensive world simulator. Validation separates exact passages, not all constituent facts or templates. Test prompts are checked for exact completed-passage overlap, not paraphrase or substring overlap. Three-hop comparisons and two-step moves are absent as full training templates, but shortcuts remain (e.g. copying the last destination or reversing a repeated comparison word). Good test scores alone do not prove reasoning. Add distractors, paraphrases, held-out entity combinations and varied relational structures for stronger tests. World state is implicit in the templates, not a separately stored knowledge graph. Training and evaluation of a model have not yet been performed.
