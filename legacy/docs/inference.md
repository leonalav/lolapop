# CPU inference

From the repository root (PyTorch is required; text prompts additionally use
`tiktoken`, already used by the data pipeline):

```powershell
python infer.py generate --prompt "Once upon a time" --max-new-tokens 80
python infer.py generate --checkpoint src/models/lolapop_checkpoints/model_900.pt --prompt "A little fox" --temperature .8 --top-k 40 --top-p .95 --repetition-penalty 1.1
python infer.py verify --output reports/checkpoint_verification.json
python -m pytest src/tests --basetemp .pytest-tmp -q
```

The default checkpoint directory is `src/models/lolapop_checkpoints`.
Generation selects its latest numbered checkpoint; verification and evaluation
visit every `.pt` file. Loading is strict, on CPU, with `weights_only=True`.
Bare notebook weights and Trainer `model` / `model_state_dict` wrappers work.
No GPU, FLA, Transformers, or datasets package is needed. For offline operation,
pass `--prompt-ids 7454,2402,257,640`; token-ID evaluation needs only PyTorch.
Text operations need a cached GPT-2 encoding or network access for tiktoken's
first use. GPT-2's 47 extra alignment IDs have no text mapping; generation reports
any such IDs explicitly instead of treating them as text.

All parameters and recurrent matrices stay fp32. The engine uses the same
`AdaptiveIFLinear` instances as training, including per-token threshold, rounding,
and clipping. This is training fake quantization; there is no weight-int8 path.
The saved weights cannot identify the number of heads or IF threshold divisor.
Absent saved config, defaults match this source: 8 heads and `k=.5`, **not** the
standalone quantizer constructor's `k=2`. `--num-heads` and `--if-k` make overrides
explicit. Results record the chosen settings.

CPU evaluation uses the same per-row fp32 accumulation for attention and FFN
projections at every batch/sequence shape. Batched matrix/vector products share
the weights without copying them. This matters because the old GEMM/GEMV paths
can differ by one ulp and cross a hard IF rounding boundary. A real 128-token
checkpoint regression exposed a roughly 1.0 logit difference from that effect;
the shared arithmetic fixes it. Full-sequence **CPU eval** forward is the
independent reference for prefill/decode tests. Training and GPU projection paths
retain their original `F.linear` behavior and quantization is unchanged. Bitwise
agreement with an old BLAS training run is not promised.

## State and prefill

`SequenceState` holds two prelude GLA matrices and three core GLA matrices for
each tick, plus a per-row position counter. At model width 512, 8 heads, and K=4,
that is 1,835,016 bytes per sequence (approximately 1.75 MiB), independent of its
length. The output token array is separate and grows with the requested output.
State is mutable and belongs to one ongoing sequence; use a fresh state for each
new document. Concurrent sequences must use separate states or batch rows.

`prefill()` projects bounded chunks, passing `initial_state` and requesting
`output_final_state` from the native CPU GLA kernel. The recurrence is compiled
with TorchScript; it preserves training's update order and avoids unstable prefix
product division. It is a sequential CPU scan with vectorized chunk projections,
not a CUDA/Triton parallel scan. Temporary hidden storage is bounded by
`--chunk-size` (default 32). Only the final hidden position enters the coda/head
during full-depth prefill. `step()` then consumes one token and returns `[B,V]`
logits. Python 3.14 currently emits PyTorch's TorchScript deprecation warning;
the installed PyTorch 2.10 CPU runtime passed the checks here.

```python
import torch
from src.inference.checkpoints import load_checkpoint
from src.inference.engine import InferenceEngine

torch.set_num_threads(1)
model, settings = load_checkpoint("src/models/lolapop_checkpoints/model_900.pt")
engine = InferenceEngine(model, K=4)
out = engine.prefill(torch.tensor([[7454, 2402, 257, 640]]))
next_id = out.logits.argmax(-1)
out = engine.step(next_id, out.state)
```

Batch prompts must be unpadded and equal in length; group unequal prompts by
length or prefill separately. `step(..., active_mask=...)` leaves inactive rows'
states and position counters untouched. Generation uses this for finished rows
and fills their remaining output positions with EOS.

## Halting and scoring

Full K is the default. Enable experiments with `--halt hidden` and
`--halt-threshold`, or the more expensive `--halt kl`. Hidden halting compares
consecutive raw core outputs using `norm(h_m-h_previous)/norm(h_previous)`.
Both policies compare ticks starting at tick 2, choose the current tick's output,
and skip future ticks independently per row. KL uses
`KL(P_current || P_previous)` computed with `log_softmax` in fp64 to avoid
cancellation near small thresholds (weights, hidden values and states stay fp32);
coda and head are
computed at every visited tick. Hidden halting uses coda/head only on exit.
All skipped states are carried unchanged, which creates a different trajectory
from full-depth training. Halting prefill evaluates every token separately to
apply exactly the same policy as decode. Fewer ticks do not guarantee faster CPU
evaluation because chunked full-depth prefill amortizes the matrix products.

```powershell
python infer.py evaluate --data heldout.jsonl --train-data train.jsonl --identity --halt hidden --halt-threshold .1 --output reports/scores.json
python infer.py evaluate --data heldout.jsonl --halt kl --halt-threshold .01
python scripts/audit_checkpoints.py --stories 8 --max-tokens 128
```

The audit script explicitly fetches a small sample of public TinyStories train
and validation rows, caches them under ignored `data/checkpoint_audit`, and writes
source URLs and checksums with its results. It also probes 2048-token EOS padding,
fixed K, and current-token prediction. It does not know the checkpoints' true
training corpus. See `reports/inference_audit.md` for measured findings.

Evaluation reads JSONL records with `text`, or `input_ids` plus optional
`attention_mask`. `.pt` input can be an integer tensor `[N,T]`, or a dict with
`input_ids` and `attention_mask` or `lengths`. Plain text is one document.
Each document starts with fresh recurrent state. Targets shift by one token;
the first token supplies context and is not scored. Only vocabulary tiles of up
to 16 positions are projected at once. CE is summed across tokens before taking
the corpus mean and exponentiating for perplexity. Results include padding loss,
per-document loss, elapsed time and average ticks (work metrics include padding);
`--identity` separately checks
the old current-token objective. Explicit masks retain the genuine EOS target;
`--pad-id 50256` instead reproduces `ignore_index`, excluding **every** EOS target.
`--max-tokens` caps each document (default 512); it is reported in the results.

Sampling applies repetition adjustment, temperature, top-k, and top-p in logit
space before sampling softmax. `--temperature 0` selects greedy decoding.
`--seed` makes sampling reproducible for the same execution setup; only greedy
batch independence is promised. `--threads 1` avoids overhead from small CPU
matrix products; tune it for your machine with identical prompts and settings.
