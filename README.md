# Lolapop: 46.1M-parameter recurrent language model

The model has **46,144,000 parameters**: two prelude GLA layers, three shared
core layers unrolled K times, two feed-forward coda layers and tied GPT-2
embeddings (50,304 rows, width 512, FFN width 1,408, eight attention heads).

The CPU inference engine is accepted. The old 700-900 checkpoints are rejected
for memorization: candidate training loss falls while held-out loss rises.
See [the measured audit](reports/inference_audit.md). Inference features are
frozen until a checkpoint generalizes. There is **no INT8 weight inference path**.
Weights/state are fp32; activation fake quantization matches training.

## One training entry point

**[notebook.ipynb](notebook.ipynb) is the primary, self-contained training file.**
Upload it alone to a Linux CUDA notebook runtime and Run all. It embeds all fixed
model/data/training/audit source, installs dependencies, and prepares the corpus;
no separate repository or ZIP is required. Its configuration is in the first cell.
It materializes and launches the same canonical `src/training/train.py` code,
avoiding a second divergent trainer. Warmup
**updates weights**. CUDA training requires FLA's chunked GLA kernel, with
`g = logsigmoid(-k)` and `scale=1.0`; no Python-scan fallback is allowed.

Install into an existing CUDA PyTorch >=2.7 environment:

```bash
pip install -r requirements-gpu.txt
python -m src.data.dataset --output-dir data/tinystories --train-stories 100000 --validation-stories 2000 --seed 42
python -m src.training.train --manifest data/tinystories/manifest.json --device cuda --backend fla --precision fp32 --max-steps 10000 --eval-interval 100 --checkpoint-interval 50 --checkpoint-dir checkpoints/tinystories_100k --log-dir logs/tinystories_100k
```

Preparation reads TinyStories' `text` column and streams complete stories with
EOS separators. EOS stays a genuine target. Only missing tail labels use -100.
A fixed seed samples 2,000 stories from the official validation split; all
validation text is excluded from training. A fixed training probe measures the
gap. `--full` prepares the entire training split. `manifest.json` records the
immutable source revision, seed, tokenizer, split sizes and content checksums.

The trainer validates fixed K=1 and K=4 every 100 updates (configurable 100-250),
using token-weighted CE. It saves every 50 updates, best per-K checkpoints, and
`best.pt` for the lowest validation CE. Each checkpoint contains config, IF
`if_k`, heads, data hash, seed, optimizer/RNG state and exact resume position.
The LR cosine follows the configured run length; weight decay defaults to 0.1.
The default random-depth range is 1-4 after the initial K=1 depth warmup.

The tied head loss is tiled/checkpointed to avoid retaining B x T x V logits for
backward. Only fp32 training is enabled until mixed precision has separate CE
parity evidence. FLA throughput and utilization must be measured on the GPU;
there is no verified 100k-token/s claim.

## Required GPU checks and acceptance gates

Before retraining, supply checkpoint 900 for the direct comparison:

```bash
python scripts/compare_training_backends.py --checkpoint src/models/lolapop_checkpoints/model_900.pt --data data/tinystories/validation.jsonl --stories 500 --max-tokens 512
```

This checks actual CUDA model/reference recurrence versus CPU scan CE within
0.05 nats, and FLA versus CPU within 0.02, at K=1 and K=4. Missing CUDA produces
an unavailable report and nonzero exit; it never counts as passing.

After training:

```bash
python scripts/audit_training.py --checkpoint checkpoints/tinystories_100k/best.pt --manifest data/tinystories/manifest.json --stories 500 --max-tokens 512 --K 1 2 3 4 --device cuda
```

The audit compares 500 validation and candidate training stories with a 512-token
cap, sweeps K and probes greedy EOS stopping. It requires a train/validation gap
below 0.3 nats and EOS completion on all tested prompts. If K4 fails to beat K1,
use `--depth-mode fixed --fixed-K 1` for a fresh shallow run. A failed gate is
reported, not waived. Detailed commands and evidence are in
[the training guide](docs/training.md) and [current status](STATUS.md).

## Accepted CPU inference

```bash
python infer.py generate --prompt "Once upon a time" --max-new-tokens 80
python infer.py verify --output reports/checkpoint_verification.json
```

State is constant in sequence length (1.75 MiB per sequence at K4), with two
prelude matrices and three independent matrices per tick. Prefill processes
bounded chunks and computes the vocabulary head only at the last position.
Full K is the default. [Inference usage and numerical details](docs/inference.md).

## Local verification

```bash
python -m pytest src/tests -q --basetemp .pytest-tmp
```

CPU development uses explicit small `--smoke` runs; they do not establish GPU
parity or model generalization. CUDA-only tests skip on a CPU host. Optional real
checkpoint regression skips if the rejected weights are absent.
