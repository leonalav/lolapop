# Current checkpoint inspection — 2026-11-30

The current weights are structurally healthy, but none has evidence sufficient for the documented model acceptance. Fresh small-sample measurements strongly suggest overfitting: candidate-training CE improves while held-out CE worsens. All four also fail the eight-prompt EOS stopping probe at K=1. Checkpoint 600 is best among the four on the diagnostic sample; this is not a statistically reliable deployment selection.

## What was examined

Only `src/models/lolapop_checkpoints/model_{600,700,750,800}.pt` were evaluated. The separate `checkpoints/training_smoke` files are small tooling examples, not replacement trained models. No model weights, training code, or historical reports were changed.

Each current checkpoint is a bare state dictionary: 55 tensors, 46,144,000 parameters, all FP32, 184,597,816 bytes, with no NaNs or infinities. Architecture loading is strict: vocabulary 50,304, width 512, FFN width 1,408. No saved config, training step metadata, optimizer, corpus identity/data hash, or validation history is present. Step numbers are inferred only from filenames. Eight heads and IF divisor 0.5 are source defaults, not facts recoverable from these weights; see [the inference guide](../docs/inference.md#L24).

**All three overlapping filenames (700, 750, 800) have SHA-256 values different from `checkpoint_sha256.json`.** These are not byte-identical to the old audited artifacts. Byte hashes alone cannot distinguish serialization differences from weight differences; however, the newly measured CEs also differ on the same cached inputs and CPU evaluation convention. Therefore the historical table cannot be reused for these files. Current file and tensor fingerprints are preserved in the raw inspection JSON. Checkpoints 850 and 900 are absent.

## Applicable performance thresholds

| Source | Target | Meaning for these files |
|---|---|---|
| [docs/training.md](../docs/training.md#L134), [assessment.py](../src/training/assessment.py#L148) | At least 500 held-out stories with a 512-token cap; absolute train/validation CE gap **<0.3 nats** at validation-selected K; greedy EOS on **8/8** prompts within **256** new tokens | This is the current documented acceptance protocol. These bare files lack the data hash required by the provenance-checked audit. Our eight-story diagnostic cannot certify the 500-story requirement. |
| Same guide | Sweep K=1/2/3/4; if K4 does not beat K1, select a fresh fixed-K1 training run | K4 is worse than K1 on every checkpoint in this diagnostic. K2/3 were not measured here. |
| [docs/training.md](../docs/training.md#L122) | GPU/reference versus CPU CE delta <=0.05 nats; FLA versus CPU <=0.02, at K1/K4 | Backend correctness gates, not model-quality cutoffs. This host has PyTorch 2.10.0 CPU only; CUDA/FLA agreement is unmeasured. |
| [docs/training.md](../docs/training.md#L99), [README](../README.md#L49) | Suggested 100,000 training tokens/s | Explicitly unverified throughput suggestion, not established performance. Screenshot reports about 2,979 tokens/s at step 800, roughly 3% of that suggestion; hardware/workload differ and actual tensor length is unknown. |
| [IMPLEMENTATION_SUMMARY.md](../IMPLEMENTATION_SUMMARY.md#L218), marked historical | Validation CE within 0.15 nats of a FP32 baseline; K4 perplexity 5–15% better than K1 | Older aspirational targets. No paired unquantized baseline is supplied; FP32 stored weights still use activation fake quantization. K4 instead has 5.4–8.2% worse held-out perplexity here. |
| [FIXES_REQUIRED.md](../FIXES_REQUIRED.md#L228), [CODE_REVIEW_RESPONSE.md](../CODE_REVIEW_RESPONSE.md#L118), marked historical | Single-batch training loss from about 10.8 to <1.0 | Learning/overfitting sanity check, not generalization or production acceptance. Screenshot loss 0.6886 does not establish model quality. |

There is no current absolute validation-CE/perplexity cutoff, external language-model benchmark target, or guarantee that a small train/validation gap alone means useful quality. A small gap is only one part of this project's protocol. IF quantizer thresholds and inference halting thresholds are runtime settings, not quality acceptance thresholds.

## Fresh next-token diagnostic

CPU fp32, PyTorch 2.10.0+cpu, one thread, eight heads, IF divisor 0.5, full fixed K with no halting, fresh recurrent state per document. Inputs are cached public TinyStories train rows 0–7 and validation rows 0–7, capped at 128 GPT-2 tokens. There are 1,016 candidate-training and 970 validation next-token targets; losses are token weighted and exclude padding. The two supplied samples have no exact token-record overlap. This reproduces the old diagnostic context policy, without appending EOS, so EOS behavior is assessed separately.

“Candidate training” is deliberate: original training membership was not recorded, so the CE difference is a diagnostic candidate/held-out gap, not a provenance-verified train/validation statistic. It strongly supports overfitting if the original run used the first-1,000-story path, but does not establish that corpus identity.

| Checkpoint | K1 candidate CE | K1 held-out CE | K1 gap | K4 candidate CE | K4 held-out CE | K4 gap | K4 held-out perplexity |
|---|---:|---:|---:|---:|---:|---:|---:|
| model_600 | 1.7488 | 3.1833 | 1.4346 | 1.4782 | 3.2625 | 1.7843 | 26.11 |
| model_700 | 1.3729 | 3.2691 | 1.8963 | 1.0545 | 3.3283 | 2.2738 | 27.89 |
| model_750 | 1.1370 | 3.4564 | 2.3195 | 0.7263 | 3.5126 | 2.7864 | 33.54 |
| model_800 | 0.9983 | 3.5180 | 2.5197 | 0.6383 | 3.5706 | 2.9323 | 35.54 |

Every measured gap is far above 0.3 nats. K1 has lower held-out CE than K4 on all four files. From 600 to 800, K4 candidate CE drops from 1.4782 to 0.6383 while held-out CE rises from 3.2625 to 3.5706. More updates and more ticks are not improving held-out performance in this sample. Do not choose step 800 simply because its displayed training loss is lowest.

## EOS and numerical checks

EOS generation uses eight fixed stories from the prepared 2,000-story official validation sample, with the JSONL SHA-256 verified against its manifest. Each prompt is its first 12 tokens. Greedy generation uses K1 (best of the tested depths), EOS 50256 and a 256-new-token cap. This is the documented EOS probe shape, but the checkpoint's original training split remains unknown.

| Checkpoint | EOS completions | Outcome |
|---|---:|---|
| model_600 | 0/8 | All continuations hit the 256-token cap |
| model_700 | 0/8 | All continuations hit the 256-token cap |
| model_750 | 0/8 | All continuations hit the 256-token cap |
| model_800 | 0/8 | All continuations hit the 256-token cap |

The existing independent full-sequence versus prefill/decode verifier passes for every file at K1 and K4: maximum logit difference 5.2452087e-06 (tolerance 1e-4), zero measured causality error, repeated and batched greedy outputs agree, and recurrent-state allocation stays constant. These are engine correctness checks; they do not imply generalization.

## Interpreting the screenshot

The image shows training loss falling from 10.8098 at initialization to 0.6886 at step 800. The 10.8 initial CE is consistent with near-uniform prediction over 50,304 IDs. Logged points use different batches and different K (step 750: K4, step 800: K2), so they are not a controlled checkpoint comparison. The image has no held-out loss, corpus hash, genuine-EOS score, or confirmation that printed sequence length 2048 matches actual tensors. Its settings differ from the current canonical notebook; it cannot prove which source revision trained these weights. Falling training loss is compatible with the overfitting measured above.

## Decision and next evidence

None of these files can be accepted under the current documented protocol. They fail the sampled gap comparison and all tested K1 EOS probes; the full provenance-checked >=500-story audit is additionally unavailable because training metadata is absent. Checkpoint 600/K1 is the best local diagnostic candidate, not an accepted generalizing checkpoint.

For a defensible acceptance decision, use the documented fresh training workflow with saved corpus/config provenance, validation-selected checkpoints, genuine EOS targets, and the >=500-story K1/2/3/4 audit. Additional evaluation on 500 official validation stories could characterize these legacy weights, but substituting a new corpus's random train probe would not recover their true training-set gap. GPU parity/throughput require actual CUDA hardware. No retraining or source edits were performed for this inspection.

Raw evidence: [checkpoint inspection](current_checkpoint_inspection.json), [EOS completions and token IDs](current_checkpoint_eos.json). Historical reports were retained unchanged.

Reproduce the sampled loss comparison with the existing CLI (repeat for K=1 and K=4):

```powershell
python infer.py evaluate --checkpoint src/models/lolapop_checkpoints --data data/checkpoint_audit/validation_8.jsonl --train-data data/checkpoint_audit/train_8.jsonl --max-tokens 128 --K 4 --halt none --output reports/current_k4_recheck.json
python infer.py verify --checkpoint src/models/lolapop_checkpoints --output reports/current_verify_recheck.json
```
