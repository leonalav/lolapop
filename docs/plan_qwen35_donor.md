# Implementation plan: Qwen3.5-0.8B as the donor (A100)

Written 2026-12-15 at the end of the L40S session, for the agent that continues on an A100.
Read `STATUS.md` ("Exact decoding", "Full-depth retrofit and the donor decision") first.

## 1. Decision and why

**Replace the donor (SmolLM2-135M) with Qwen3.5-0.8B-Base, and distil from a larger Qwen3.5
(same tokenizer).** Goal of the next research phase: recurrent state instead of a growing KV
cache, plus useful recurrent depth (iterating a shared core).

What today's measurements showed (FineWeb-Edu val, details in STATUS.md):

| finding | number |
|---|---|
| Cutting SmolLM2-135M to the 84M layer map (0-5, 20-21, 24-29), no training | CE 7.31 (donor 2.68), flat by position |
| The old yz wrapper at init (3 core passes + inject/f norms) | CE 13.7 |
| Converted delta rule vs the donor's softmax in prelude/coda (40M tokens) | 7.40 vs 7.05 (0.36 nats) |
| Trained core as an equilibrium | not contractive (top gain 1.03-1.20), best CE at 2-3 iterations |
| Full-depth, function-preserving retrofit (feedback core mode) | starts exactly at the donor (2.6557) |

So: depth must be kept, the recurrent wrapper must start as a no-op, and *converted* linear
mixers cost a lot. Qwen3.5-0.8B already has natively trained Gated DeltaNet layers (3 of every 4),
so the recurrent-state part does not have to come from conversion.

Do **not** use a Qwen teacher with a SmolLM2 student: the vocabularies differ (49,152 vs
~248K), token-level KL is impossible and the trainer refuses mismatched vocabularies.

## 2. Where things are

- Branches (GitHub `leonalav/lolapop`):
  - `exact-decoding` → PR #11 (open): exact decoding, `--backend`, CUDA sampling fix.
  - `softmax-mixer` (pushed, builds on `exact-decoding`, no PR yet): softmax-attention blocks
    (`EQConfig.attention_blocks`, `KVCache`, RoPE), `core_mode='feedback'`, full-depth conversion,
    mixer comparison scripts, `scripts/position_ce.py`, this plan.
  - Merge order: #11, then a PR for `softmax-mixer`.
- Checkpoints are on the Modal volume only (not the Hub):
  `checkpoints/mixer_ab/{A,B,C}_*` (A paused at step 81, resumable), `checkpoints/fulldepth/F_attn_feedback`
  (stage 2 interrupted by the shutdown at ~step 180/306, resumable with `bash scripts/fulldepth.sh`),
  `checkpoints/l40s_6h_grow84m_ce0.5/stage2/final.pt` (84M, val 5.579).
- Memory notes for agents: `~/.claude/.../memory/lolapop-quality-bottlenecks.md` (home resets; the
  numbers are also in STATUS.md).

## 3. A100 setup (home directory resets; the volume persists)

```bash
cd /workspace/lolapop
printf 'torch==2.15.0\ntriton==3.9.0\n' > /tmp/pin.txt
pip install -r requirements-gpu.txt -c /tmp/pin.txt
hf auth login                      # leonidas123; Qwen3.5 models are public
# gh: download the release binary to ~/.local/bin, then: gh auth login && gh auth setup-git
```

A100-specific:
- `src/training/distill.py` hard-codes `PEAK_FLOPS['L40S']` for MFU: add `'A100': 312e12` and pick by
  `torch.cuda.get_device_name()`. Logging only.
- Re-measure `micro_batch` / `kl_chunk` with `scripts/throughput_probe.py` (tuned on L40S 48 GB).
- `checkpoints/.cache/{inductor,triton}` are per-GPU and rebuild on first use.
- Optional: finish `F_attn_feedback` (`bash scripts/fulldepth.sh`) and its no-loop control (same
  config with `lr_scale` freezing `feedback.` and `solve_max: 0`) to see whether the SmolLM2 loop
  helped at all. Low priority once the donor changes.

## 4. Phases

Each phase ends with a test or measurement that must pass before the next starts. Keep every
change behind config flags so the SmolLM2 path and its tests keep working.

### Phase 1 — Study and pin the donor (no training)

1. Download `Qwen/Qwen3.5-0.8B-Base` (config, safetensors, tokenizer); pin the revision.
2. Read the reference implementation in the installed `transformers` (5.27.1; look for the
   `qwen3_5` / `qwen3_next` modeling files) and record the exact layer math:
   - Layer pattern: model card says 24 layers, hidden 1024, 6 × (3 × (Gated DeltaNet → FFN),
     1 × (Gated Attention → FFN)); FFN intermediate 3584.
   - Gated DeltaNet: 16 heads for QK and V, head dim 128; short causal conv (size?) on q/k/v,
     activation, L2 norm on q/k, α (decay, log-space) and β projections, gated RMSNorm on the
     output (`norm(o) * act(gate(x))`), output projection. Confirm conv size, activation, whether
     q/k/v share one conv, A_log / dt_bias parametrisation of the decay.
   - Gated attention: 8 query heads, 2 KV heads, head dim 256, RoPE on 64 of the 256 dims
     (partial rotary), q/k RMSNorm, sigmoid output gate. Confirm the gate's placement and shape.
   - Vocabulary 248,320 (padded) with tied embeddings: ~254M of the ~0.8B parameters are the
     embedding.
   - Check whether the checkpoint carries a vision tower (Qwen3.5 small models may be VL): drop
     those tensors explicitly, the same way the SmolLM2 converter drops unused layers.
3. Write the findings into `docs/qwen35_donor_notes.md` (shapes, parametrisations, file/line
   references into transformers).

Acceptance: a script that runs the HF model on the FineWeb-Edu validation text (re-tokenised, see
Phase 3) and reports CE overall and by position (`scripts/position_ce.py --hf` already does the
latter for HF models with the right tokenizer).

### Phase 2 — Native mixers in `src/models/equilibrium.py`

1. **Full Gated DeltaNet mixer** (`GatedDeltaNetMixer`), matching Qwen3.5's layer exactly:
   short convolution (`fla.modules.ShortConvolution`, available in the installed fla-core), q/k
   L2 norm, α/β, `chunk_gated_delta_rule` for parallel, `fused_recurrent_gated_delta_rule` for
   steps, gated output norm (`fla.modules.FusedRMSNormGated`). Decode state = delta-rule matrix
   state + conv buffer (last `conv_size - 1` inputs), constant in context length.
   Keep the existing `GatedDeltaMixer` for old checkpoints.
2. **Gated attention mixer**: native GQA (store 2 KV heads, `F.scaled_dot_product_attention(...,
   enable_gqa=True)`), partial RoPE, q/k norm, output gate. Also switch the SmolLM2
   `SoftmaxAttentionMixer` to native GQA (3 KV heads instead of expanding to 9: KV cache back to
   the donor's 45 MB for 2048 tokens, -13M redundant parameters).
3. Generalise the per-block mixer choice: replace `attention_blocks` with a per-block mixer type
   map (`'gdn' | 'gated_attn' | 'softmax' | 'delta'`), keeping `attention_blocks` as a
   backwards-compatible alias. Per-block state type via `mix.empty_state()` (already the pattern).
4. Fused/compiled path: the current fused kernels are delta-rule only; new mixers run eagerly at
   first. Do not CUDA-graph cores containing attention (`_graphs_usable`, NaN found today).

Acceptance (CPU fp32 unit tests against the HF reference on a tiny random Qwen3.5 config):
each mixer's output equals the HF layer's; parallel == token-by-token (incl. conv buffer and
chunked prefill); exact decoding works with the new state types.

### Phase 3 — Data with the Qwen tokenizer

- The packed format is `packed-uint16-le-v2`: **token ids ≥ 65,536 do not fit**. Add a
  `packed-uint32-le` format (manifest `format`, `BinaryDataset`, `TrainStream`, `fixed_windows`,
  `scripts/position_ce.py` which currently assumes uint16) and keep uint16 for SmolLM2.
- Re-tokenise the same documents (FineWeb-Edu base manifest selection + the math mix) so that
  validation, probe and `validation_math` splits are the same text as before; record the new data
  hashes. `src/data/mix.py` / `src/data/sources.py` already rebuild deterministically; add a
  `--tokenizer` option.

Acceptance: manifest round trip (decode(encode(doc)) == doc on samples), split documents
identical to the SmolLM2 manifests', HF Qwen3.5-0.8B-Base CE measured on the new validation split
(this is the new donor baseline).

### Phase 4 — Conversion `src/convert/qwen35.py` (function-preserving)

- Map every donor tensor (fail on unknown/missing/mis-shaped, like `smollm2.py`); layer map
  prelude / core / coda over the 24 layers; `core_mode='feedback'` with zero-initialised `W_fb`.
- Choose the core so it is a **group of Gated DeltaNet layers** (constant state; e.g. one
  3×GDN+FFN group, or two GDN layers). Keep the attention layers in prelude/coda at first.
- Teacher: `Qwen/Qwen3.5-2B-Base` (or 4B; same tokenizer — verify vocab and tokenizer files are
  identical before use).

Acceptance: converted model logits == HF donor logits at 1, 3, 8 iterations (CPU fp32 tight; GPU
bf16 CE equal to 4 decimals), in parallel and token-by-token decoding — the same test as
`test_full_depth_feedback_conversion_is_the_donor_at_any_iteration_count`.

### Phase 5 — Training at 248K vocabulary

- Logits are 248K wide: one micro-batch of 4×2048 in bf16 is ~4 GB per logits tensor. Check
  `fused_kl_ce` / `kl_chunk` memory; reduce `kl_chunk`, or precompute teacher top-k logits
  (`train.kd_topk` exists) to disk once and reuse them across runs.
- Embedding is ~250M parameters: consider freezing it (and the tied head) in early runs.
- Recipe to start from: stage 2 only (nothing converted), KL + 0.5 CE, LR ~9e-5 for donor weights,
  10× for `feedback.`, solve 0-8 + 2 grad steps, λ_fp 0.1.
- Replace the Frobenius Jacobian penalty with a **top-gain penalty** (power iteration on the
  damped map, penalise gain above ~0.9) — today's trained cores were not contractive and the
  Frobenius mean does not bound the top direction. Track CE at 1/3/8/16 iterations, residuals, G9
  (`infer.py verify`), and the size of `W_fb`.
- Always run a **no-loop control** (same recipe, `W_fb` frozen at 0, one iteration) so gains from
  distillation are not credited to recurrence.

### Phase 6 — Remove the growing KV cache

With the loop working on the GDN core:
1. Measure each remaining gated-attention layer's cost when converted to GDN (stage-1 style
   attention transfer, then distillation), one layer at a time; and the cost of a sliding window
   (`attention_window`) instead.
2. Target: all layers constant-state, or a few windowed attention layers (bounded memory).
3. Report memory per token and CE by position against the donor.

## 5. Evaluation protocol (every run)

- Val CE on the same validation documents, at 1/3/8 iterations; `scripts/position_ce.py`
  (CE by position bucket) next to the HF donor.
- Generation samples with `infer.py generate --exact` (and default decoding once G9 passes);
  same six prompts as `STATUS.md`.
- G9 parity and exact-decoding check (`infer.py verify`).
- Memory per token of the decoding state.
- Treat differences < 0.02–0.03 nats in short runs as ties.

## 6. Risks and open questions

- Qwen3.5 layer details above are from the model card; the transformers source is authoritative.
- 0.8B training cost on one A100: estimate tokens/s in Phase 5 before planning budgets.
- Whether looping GDN layers helps at all is the research question; the no-loop control decides.
- Exact decoding keeps one state per iteration for the core: K× the core's state (constant in
  context, but not in K). A converged, contractive core makes the default decoder correct again.
