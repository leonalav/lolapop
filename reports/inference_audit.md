# CPU inference and checkpoint audit — 2026-11-28

The engine is implemented and tested on all five supplied checkpoints in
`src/models/lolapop_checkpoints`. The strongest finding is overfitting: candidate
training loss falls while held-out loss rises. Padding dilution and current-token
copying do not explain these weights' low loss in the probes below.

## Scope and reproducibility

This is a small diagnostic, not a full TinyStories evaluation. It uses public
`roneneldan/TinyStories` train rows 0–7 and validation rows 0–7, capped at 128 GPT-2
tokens per story: 1,016 candidate training targets and 970 validation targets.
The training candidates are inside the notebook's first-1,000-story path, but the
actual training data, run configuration and split identities were not saved with
the weights. There are no exact token-record overlaps between these two samples.

The five checkpoints contain 46,144,000 parameters each. Tests use CPU fp32,
8 heads and the current training factory's IF divisor `k=.5`. Bare weights do
not encode the latter two settings. PyTorch is `2.10.0+cpu`, with one CPU thread.
Source URLs and cached-input checksums are in [checkpoint_audit.json](checkpoint_audit.json);
checkpoint fingerprints are in [checkpoint_sha256.json](checkpoint_sha256.json).

Reproduce from the repository root:

```powershell
python scripts/audit_checkpoints.py --stories 8 --max-tokens 128 --padding-stories 2
python infer.py verify --output reports/checkpoint_verification.json
python -m pytest src/tests -q --basetemp .pytest-tmp
```

The audit explicitly fetches the requested public rows, then caches them under
ignored `data/checkpoint_audit`. Normal generation/evaluation does not implicitly
download a dataset. See [the usage guide](../docs/inference.md).

## 1. Padding is being trained on: contradicted by current code and these probes

The current notebook uses `CrossEntropyLoss(ignore_index=50256)`. Its previous
revision did not exclude padding; commit `c595852` fixed that along with shifting
targets. The visible real-data path pads stories to 512 tokens. The training
function's `seq_len` argument is printed but does not resize that data. Thus a
printed length of 2048 alone does not establish the actual tensor length.

For checkpoint 900, two candidate stories were padded with EOS to 2048 tokens,
with an explicit mask distinguishing real targets from padded copies:

| Targets | Count | Cross-entropy |
|---|---:|---:|
| Real text plus one appended EOS boundary per story | 339 | 0.4734 |
| Padding | 3,755 | 15.4035 |
| All positions, unmasked | 4,094 | 14.1672 |

Padding raises the measured loss dramatically; the weights have not learned a
cheap EOS-after-EOS shortcut. This is strong evidence against padding dilution
for these checkpoints. It cannot establish the exact criterion used in the
screenshot: its launch settings differ from the committed notebook and the
checkpoints have no run metadata. The older unmasked notebook did contain this
risk. Genuine EOS targets are also ignored by the current notebook; explicit
length masks can preserve them in a future training fix.

## 2. Memorization: strongly supported on the sampled training candidates

Every row below uses fixed K=4, identical documents and shifted next-token targets;
no padded positions contribute to these losses.

| Checkpoint | Candidate training CE | Held-out CE | Held-out perplexity |
|---|---:|---:|---:|
| 700 | 1.1147 | 3.4008 | 29.99 |
| 750 | 0.8559 | 3.5176 | 33.70 |
| 800 | 0.7145 | 3.6231 | 37.45 |
| 850 | 0.5200 | 3.7157 | 41.09 |
| 900 | 0.4117 | 3.8907 | 48.95 |

At step 900, candidate training perplexity is **1.51**, versus **48.95** held out.
The gap widens across checkpoints. This supports memorization/overfitting rather
than a corresponding improvement in general language modeling. With 1,000 stories
and batch size 32, 900 steps is roughly 28–29 passes through the set, accounting
for the smaller final batch. These sampled results do not prove the exact corpus
used by the run. Checkpoint 700 is better held out here; choose a checkpoint using
a larger saved validation set rather than this tiny sample or training loss.

## 3. A remaining leak: none detected by the checks performed

The earlier notebook's current-token target bug was real, but checkpoint 900
scores **12.5474 CE** on current-token reconstruction versus **3.8907 CE** on
next-token prediction. Random-token probes are poor on both objectives
(approximately 16.0060 next-token and 15.9110 identity CE). These weights do not
behave like a model trained merely to copy its input token.

Future-token perturbation produces exactly zero change in earlier logits in the
verification cases for every checkpoint at K=1 and K=4. The IF threshold is
computed independently per token, and the batch/sequence consistency tests pass.
These checks rule out the tested future/batch leakage mechanisms. They do not
rule out all data contamination or near-duplicate train/validation stories:
only the supplied sample records were compared, and original split provenance
is absent.

## 4. Noise: single log points are insufficient, but the trend is not just noise

The notebook prints the current `loss.item()` with a newly sampled K. The two
screenshot points therefore are not a controlled comparison or validation result.
Neither statistical significance nor improved generalization follows from them.

However, the fixed-data K=4 comparison above still improves candidate training
CE from 0.5200 at checkpoint 850 to 0.4117 at checkpoint 900, while held-out CE
worsens. Thus a pure-noise explanation is also unsupported: real fitting of the
candidate training set continues.

At checkpoint 900, depth itself changes the measured result:

| Fixed K | Candidate training CE | Held-out CE |
|---|---:|---:|
| 1 | 0.7868 | 3.7154 |
| 2 | 0.4540 | 3.7929 |
| 3 | 0.4027 | 3.8509 |
| 4 | 0.4117 | 3.8907 |

The raw JSON includes per-story losses and their dispersion. A reliable training
comparison should use the same held-out documents, target mask and fixed K at
each checkpoint, with a token-weighted mean over many batches.

## Halting versus full depth

Checkpoint 900, the same 970 held-out next-token targets, and a fresh state for
each story:

| Policy | Threshold | Mean ticks | CE | Perplexity |
|---|---:|---:|---:|---:|
| Full K=4 | — | 4.000 | 3.8907 | 48.95 |
| Relative hidden change | 0.01 | 4.000 | 3.8907 | 48.95 |
| Relative hidden change | 0.1 | 4.000 | 3.8907 | 48.95 |
| Relative hidden change | 1.0 | 2.000 | 3.7929 | 44.39 |
| KL | 0.01 | 3.548 | 3.8932 | 49.07 |

Tight hidden thresholds save no work here. The loose threshold always selects
tick 2, effectively choosing fixed K=2; its improvement does not demonstrate
that intermittent stale-state halting is safe. KL saves some ticks and slightly
worsens perplexity. It also evaluates the vocabulary head at every tick. Full
K remains the default. Repeat this comparison on substantially more data before
choosing a halting policy. Audit timings include concurrent verification work
and are not a dedicated performance benchmark.

## Correctness and CPU behavior

All **37 tests pass**, including the existing training tests, K=1/K=4 equivalence,
greedy repeat/batch independence, causality, training fake-quant consistency,
constant state storage, mixed-row halting, and a real 128-token checkpoint case.
The five-checkpoint verification's maximum logit difference is about **6.2e-6**,
below the requested 1e-4 tolerance; see [the results](checkpoint_verification.json).

Two numerical failures were found and fixed before completion:

- Shape-dependent CPU GEMM/GEMV accumulation could cross an IF rounding boundary.
  At token 94 in the saved regression, normalized values −0.49999985 and
  −0.50000012 rounded to different spikes and caused a 1.0064 logit difference.
  CPU evaluation now uses consistent per-row fp32 projection arithmetic, sharing
  weights without copies. Equivalence uses independent full-sequence **CPU eval**
  forward as its reference. Training/GPU projection arithmetic and the actual
  fake-quant equations remain unchanged.
- Float32 KL cancellation could make a sequence halt at different ticks depending
  on batch size near a 1e-6 threshold. Only the KL decision signal now uses fp64
  `log_softmax`; weights, hidden values and recurrent state remain fp32.

The native CPU chunk scan carries two prelude matrices plus three matrices per
tick. At K=4 its sequence state is **1,835,016 bytes (1.75 MiB)**, independent of
sequence length. Generation prefill projects only the last position through the
coda/head. Evaluation projects vocabulary tiles of at most 16 positions. Output
token storage is separate from recurrent state. No weight-int8 approximation or
GPU-only dependency is introduced.

A separate warm, one-thread benchmark of checkpoint 900 measured median
**162 prefill tokens/s** for a 128-token prompt and **28 decode tokens/s** for
16 greedy steps over three repetitions. These are local measurements, not
hardware-independent guarantees; [the timing records](cpu_benchmark.json) include
the protocol. A generation smoke test produced:

> Once upon a time, there was a little girl named Lily. She was very

The current Python 3.14/PyTorch combination emits a TorchScript deprecation
warning; the installed CPU runtime completed all checks successfully.
