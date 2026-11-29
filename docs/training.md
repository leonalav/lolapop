# Training on a larger, verified TinyStories corpus

Inference is frozen. Existing checkpoints remain rejected. This workflow prepares
and verifies training locally; the user runs the notebook on a Linux CUDA host.
It does not claim an accepted new checkpoint before retraining.

## Start with the notebook

Upload `notebook.ipynb` alone to Colab, select a Linux CUDA runtime (A100
recommended), and Run all. The notebook is the primary training artifact: it
embeds all 27 required source/configuration files in readable cells, verifies
their hashes, and writes them into the runtime automatically. No repository
clone, separate Python upload or ZIP bundle is required. Dependencies install
and the 100k/2k corpus downloads and packs from inside the notebook.

Edit the first configuration cell for training settings and persistent output
storage. Existing prepared data can be reused after checksum verification. The
older ZIP remains an optional snapshot with prepacked data; its notebook predates
the standalone version, so use the current `notebook.ipynb` as the primary file.

Checkpoint 900 is optional for the historical direct comparison. Set
`OLD_CHECKPOINT` to its path if available; otherwise that historical result is
explicitly unavailable. The mandatory GPU/CPU and FLA preflight still runs on a
newly initialized model before fresh training. Missing old weights never prevent
the standalone training workflow, and initialized-model parity does not establish
historical checkpoint parity or generalization.

Install with `pip install -r requirements-gpu.txt` into an existing CUDA PyTorch
>=2.7 environment. The optional kernel is pinned to `fla-core[cuda]==0.6.0`, which
provides `fla.ops.gla` without a Transformers dependency. The adapter matches
[FLA 0.6's public interface](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/ops/gla/chunk.py):
`[B,T,H,D]`, `g=logsigmoid(-k)`, `scale=1.0`, fp32 initial/final state. The gate
retains its gradient through k. Both training and eval on CUDA use this selected
backend. CPU inference is independent and unchanged.

Run `python -m pytest src/tests/test_training_gla.py -q` on the GPU before a long
run. The actual CUDA test checks raw recurrence output/state and gradients; it is
skipped on a CPU host. End-to-end kernel equivalence is assessed in CE because
small numerical changes can flip hard IF activation rounding. Source inspection
and CPU adapter tests do not substitute for that CUDA check.

## One data pipeline

```bash
python -m src.data.dataset --output-dir data/tinystories --train-stories 100000 --validation-stories 2000 --seed 42
# Optional full training split:
python -m src.data.dataset --output-dir data/tinystories_full --full --validation-stories 2000 --seed 42
```

Data preparation reads `text`, streams whole stories, and appends one EOS token
to each. Exact-text deduplication uses disk-backed SQLite; all official validation
texts are excluded from training. Validation is a seeded reservoir of 2,000 unique
official validation stories; the training probe is a separate fixed 2,000-story
reservoir from the selected training set. The source revision is resolved to an
immutable Hugging Face SHA. Local JSONL pairs are supported with
`--local-train-jsonl` and `--local-validation-jsonl`.

Packed `.bin` files are flat little-endian uint16 token streams. A training window
reads T+1 tokens with stride T. The shared boundary token supplies context for the
next window, so every available real target is scored once; only the stream's
first token has no target. The final partial window uses -100 for missing labels.
**EOS 50256 is never an ignored target.** Across the prepared training stream,
all 100,000 EOS positions remain available as targets.

The manifest records the tokenizer, seed, revision, split sizes, binary checksums,
validation/probe JSONL checksums and a canonical data hash. The trainer checks
these before starting; the scaled audit verifies the same data hash and text
checksums, so replacing audit text does not preserve the original provenance.
Only explicitly marked `--smoke-allow-small` preparation accepts <100k stories.

## Train and validate

```bash
python -m src.training.train --manifest data/tinystories/manifest.json --device cuda --backend fla --precision fp32 --seq-len 512 --batch-size 8 --max-steps 10000 --warmup-steps 100 --eval-interval 100 --checkpoint-interval 50 --checkpoint-dir checkpoints/tinystories_100k --log-dir logs/tinystories_100k
```

`src/training/train.py` is the sole trainer; invoking the file directly also works.
`--prepare-data` calls the same preparation pipeline. Use the data CLI's `--full`
then pass its manifest for a full-corpus run. Defaults are width 512, FFN 1408,
8 heads, IF divisor .5, learning rate .001, weight decay .1, seed 42 and fp32.
Random depth is K1 for the first 20% of updates, then sampled uniformly from 1..4.
LR warmup is separate: its 100 default updates all backpropagate, then cosine LR
uses the actual `--max-steps`. `--depth-mode fixed --fixed-K 1` selects shallow
training. No expected quality improvement from more ticks is assumed.

Validation runs at fixed K=1 and K=4 every 100 updates (configurable 100–250),
covering the complete fixed validation stream, and reports a fixed candidate
training probe for each K. CE sums divide by real token counts, including EOS;
uneven final minibatches are neither duplicated nor equally weighted. The final
step also validates. Training metrics include K, LR, real token count, CE, update
time and measured tokens/s in `logs/.../metrics.jsonl`.

The loss computes the coda once at the final tick. It tiles the tied LM head into
256-token tiles by default, checkpointing each tile's loss during backward instead
of retaining the entire B*T*V tensor. `--head-chunk-size` controls this workspace.
`--gradient-accumulation` normalizes the update over all real targets across its
microbatches. CUDA requires FLA and fails if it is unavailable; there is no silent
slow GPU fallback. Mixed precision is explicitly rejected until separate parity
evidence exists. This fp32 baseline may not meet the suggested 100k tokens/s;
measure it before making a throughput claim or choosing batch size.

Periodic `checkpoint_step_50.pt`, `checkpoint_step_100.pt`, etc. contain weights,
config (including IF k, heads, data hash and seed), optimizer/RNG state and exact
epoch/shuffle/batch position. `best_k1.pt` and `best_k4.pt` retain each depth's
lowest validation CE; `best.pt` selects the lowest validation CE across those
depths. `checkpoint_latest.pt` is resumable. Save formats are compatible with the
accepted strict inference loader's `weights_only=True`.

For exact resume, append `--resume .../checkpoint_latest.pt` to the **same** command.
Configuration, schedule and data identity must match. Changing LR/run horizon
or corpus is a new run; `--init-weights` intentionally starts one without restoring
optimizer/best-state history. The default retraining command does not initialize
from the rejected checkpoints.

## GPU/CPU numerical gate

```bash
python scripts/compare_training_backends.py --checkpoint src/models/lolapop_checkpoints/model_900.pt --data data/tinystories/validation.jsonl --stories 500 --max-tokens 512 --output reports/gpu_cpu_parity.json
```

At K=1 and K=4 this measures plain CUDA model/reference recurrence CE against the
accepted CPU scan (absolute delta <=0.05 nats), then FLA against the CPU scan
(<=0.02). It uses identical document/next-token masks, genuine EOS and fp32 with
TF32 disabled. CPU projection arithmetic remains the previously accepted per-row
convention. Logit identity across GPU arithmetic and hard rounding is not required.
Missing CUDA writes `status: unavailable`, `passed: false` and exits nonzero.
No failed or missing measurement authorizes the long run in the notebook.

## New-checkpoint audit

```bash
python scripts/audit_training.py --checkpoint checkpoints/tinystories_100k/best.pt --manifest data/tinystories/manifest.json --stories 500 --max-tokens 512 --K 1 2 3 4 --device cuda --output reports/retraining_audit.json
```

This uses document-level fresh states, 500 fixed validation stories and 500 fixed
candidate training stories, with up to 512 tokens each. A genuine EOS is appended
before truncation; long truncated stories do not gain a fabricated EOS. Both
probe and validation use the same context policy. Their CE differs in context
policy from the trainer's packed-stream validation; the audit gap uses like-for-like
document scores. Head projection is tiled and evaluation is token weighted.

Pass gates are >=500 held-out stories, absolute train/validation CE gap <0.3 nats
at the validation-selected K, and greedy EOS completion on all eight tested prompts
within 256 new tokens. The report stores completions and limits. This EOS gate
does not prove termination for every possible prompt. If K4 does not beat K1,
`drop_to_shallow` is true; use fixed shallow depth rather than pursuing halting.
Failed gates produce a report and nonzero exit. `--smoke` permits small tool tests
but cannot pass acceptance. The audit refuses checkpoints with a mismatched or
missing training-data hash. Run it on periodic checkpoints as needed to inspect
earlier optima; the trainer's fixed validation already covers the run over time.

The accepted CPU engine is used unchanged for EOS probes. No GPU generation or
new halting/INT8 feature is introduced.
