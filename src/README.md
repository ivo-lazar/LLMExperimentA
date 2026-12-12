# LLMExperimentA

A small, randomly initialized, bidirectional Transformer for controlled language-learning and mechanistic interpretability experiments. Includes the original Experiment A v0.1 dataset and generator. No pretrained weights or external model downloads required.

## Setup (Ubuntu 22.04)

```bash
sudo apt install python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# GTX 1050 Ti (Pascal): use a compatible CUDA 12.6 PyTorch wheel, not CUDA 13.
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")'
```

A compatible NVIDIA driver is required for GPU use. For CPU-only testing, instead install `torch` from `https://download.pytorch.org/whl/cpu`. The exact GPU setup has not been tested on the GTX 1050 Ti. The project was tested with PyTorch 2.10.0 CPU.

## Run

From the project directory:

```bash
python self_test.py
python train.py --epochs 1 --limit 256 --out runs/smoke
python train.py --epochs 10 --out runs/random
python train.py --order curriculum --epochs 10 --out runs/curriculum
python evaluate.py runs/random/epoch_010.pt
python probe.py runs/random/epoch_010.pt 'the ball is red. the ball is [MASK].' --trace runs/probe.pt
python probe.py runs/random/epoch_010.pt 'the ball is red. the ball is [MASK].' --disable-head 0:1 --disable-ffn 2
```

GPU is selected automatically if available; use `--device cpu` or `--device cuda` to force a device. All training is FP32. If CUDA runs out of memory, reduce `--batch` from 32 to 16 or 8. `--limit` is intended only for smoke tests. Every run starts from scratch and refuses to overwrite an existing checkpoint directory. Use separate output paths and multiple seeds (`--seed`) for experiments. Curriculum mode sorts by stage within each epoch and randomizes examples inside each stage; it is not a progressive stage-only schedule. Both orders use identical examples and per-example corruption for matching seeds and epochs. Dropout and optimizer updates naturally differ with order.

## Architecture

83 vocabulary entries, 64 token positions, 128-dimensional embeddings, 4 blocks with 4 attention heads (32 dimensions each), 512-dimensional GELU feed-forward layers, learned positional embeddings, pre-layer normalization, residual additions, dropout 0.1, and tied input/output embeddings. Default parameter count: 812,243. Attention explicitly implements Q/K/V projections and scaled dot-product softmax, masking padding keys only (no causal mask). Each passage is independent. Padding and special tokens are excluded from MLM target selection; ordinary punctuation is eligible. Masking uses the BERT 80/10/10 corruption scheme and approximately 15% selection (at least one target per passage).

`train.py` saves initial weights and one checkpoint per epoch, settings, and loss/accuracy history. Checkpoints include optimizer state after training epochs; automatic resumption is not implemented. Validation uses fixed masks. `evaluate.py` reports forced-choice, full-vocabulary and counterfactual pair accuracy by task. Do not tune on the final reasoning test.

## Inspection

`probe.py` saves weights, logits, tokens, embedding vectors, Q/K/V tensors, attention probabilities, individual head outputs, attention outputs, residual streams, FFN hidden activations and final hidden states. Layer/head indices are zero-based. Head ablation zeros the head output before output projection; FFN ablation zeros the FFN contribution before residual addition. Example:

```python
import torch
p = torch.load('runs/probe.pt', map_location='cpu', weights_only=True)
print(p['tokens'])
print(p['trace']['layers'][0]['attention'].shape)  # [batch, head, query, key]
print(p['weights']['blocks.0.attention.q.weight'].shape)
```

The trace includes padded positions; slice to real token length when plotting. Linear weights use PyTorch's [output, input] convention. Attention probabilities alone do not establish causal importance; compare predictions with ablations.

## Dataset

See DATASET.md for provenance, limitations and split construction. Data is included, so generation is optional:

```bash
python generate.py --seed 42 --tokens 1000000 --out data_new
```

The dataset is a synthetic template pilot, not natural English. Exact train/validation passage separation does not eliminate template shortcuts. Reasoning probes are held out from training. No claim of learned reasoning is made from the smoke test.

## Evaluation
Run detailed evaluation with following script:

```bash
python evaluate_detailed.py runs/v02_random --data ../experiment_a_v02/data --device cuda --out runs/v02_detailed
```

## Verification

CPU self-test passed on all input files, including padding, future-token visibility, gradient and optimizer update, masking, ablation and vocabulary/context checks. A 64-example one-epoch training smoke test, checkpoint loading, trace export, and evaluation of all 2,000 reasoning probes completed. No full training run or GTX 1050 Ti benchmark was performed.
