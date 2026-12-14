# Current status — 2026-12-14

**The pipeline is implemented and tested on CPU. GPU preflight measurements exist. The
6-hour training run has not been started**, so no trained Lolapop-EQ checkpoint exists yet
and gates G3–G8 are unmeasured.

Branch `eq-retrofit`; the legacy model is at tag `v0-gla-tinystories` and in `legacy/`.
Machine for every measurement below: 1× NVIDIA L40S (46 GB), torch 2.15.0+cu132,
fla-core 0.6.1, triton 3.9.0.

## Gates

| Gate | Status | Evidence |
|---|---|---|
| G1 FLA parity (≤ 0.02 nats) | **pass** (preflight on converted core-14,15 init) | max ΔCE 0.0046; `reports/eq/smoke_parity.json` |
| G2 bf16 parity (≤ 0.02 nats) | **pass**, close to tolerance | max ΔCE 0.0166; same file. `run_l40s.sh` re-measures on the run's init |
| G3 stage-1 transfer | not run | |
| G4 stage-2 quality | not run | |
| G5 depth is useful | not run | |
| G6 spike cost | not run | |
| G7 generalization gap | not run | |
| G8 recall | not run | baseline 2 (§5.1) is needed for a pass/fail; until then G8 stays provisional |
| G9 inference parity | pass on CPU test models | `test_parallel_fixed_point_equals_token_by_token_inference`, `infer.py verify` |

## Measurements so far

- **Data:** FineWeb-Edu `sample-10BT` at revision `87f09149`, 1.2B training tokens plus
  2,000 validation and 2,000 train-probe documents. Prepared in 592 s on CPU; manifest
  verified (`data/fineweb_edu_1p2b/manifest.json`, not committed).
- **Conversion (core 14,15):** all 272 donor tensors are either mapped or deliberately
  dropped, giving 52,270,764 parameters. The donor residual RMS is 44.4 entering layer 14
  and 51.9 entering layer 28. Per-channel calibration scales go up to 87 (inject) and 558
  (f_norm) on SmolLM2's massive-activation channels.
- **Starting CE** (32 held-out sequences × 512 tokens):

  | Model | CE (nats) |
  |---|---|
  | SmolLM2-135M, unmodified | 2.66 |
  | Same 6 donor layers with softmax attention, undistilled (diagnostic only) | 15.49 |
  | Converted EQ, 1 iteration, before stage 1 | 16.75 |

  Most of the starting loss comes from truncation, not from replacing softmax attention.
  The truncated row is not the §5.1 baseline 2, which is distilled.
- **Throughput (stage 2, bf16, 360M teacher):** about 33k tokens/s at n_solve ≈ 3–7 with
  micro-batch 4×2048, which uses 14 GB and runs at about 17% MFU. Micro-batch 16 runs out of
  memory. The plan's planning figure was about 60k tokens/s, so stage 2's 3.25 h slot covers
  about 390M tokens, not 700M. This still clears the teacher-fallback threshold (≥ 250M
  tokens in 3.5 h), so the 360M teacher stays. `run_l40s.sh` sets the final budgets from its
  own probe.

## Deviations from the implementation plan (deliberate, with reasons)

1. **`src/models/equilibrium.py` was written from plan §9.1.** The plan treats it as an
   existing reference with 10 tests, but it was not in the repository on any branch. The
   same was true of `docs/equilibrium-architecture.md`, `test_equilibrium.py` and
   `scripts/eq_toy_recall.py`. The architecture doc and the toy script were not recreated.
2. **The first iteration from u₀ = 0 is undamped:** u₁ = Φ(0). Damping zero would scale the
   first iterate by a.
3. **Committed recurrent state** is the candidate state from the last Φ evaluation, and the
   last damped iterate is the one decoded. Parallel and recurrent agree at the fixed point
   (tested to 1e-4).
4. **The Jacobian penalty uses a finite-difference JVP**, E‖Jε‖² = ‖J‖²_F, in training. The
   VJP form needs double backward through FLA's Triton kernels, which FLA does not
   implement. A test checks it against the exact JVP and the Hutchinson VJP on CPU.
5. **Calibration is per channel**, not a single scalar, because of SmolLM2's
   massive-activation channels. The norm eps matches the model.
6. **Fused tied-head KL+CE.** Teacher log-probs are computed once per micro-batch, and the
   gradients for the hidden states and head weight are formed in forward, with
   torch.compile on CUDA. This cut the head from 344 ms to 49 ms per 8k tokens. It is exact
   against the reference to 3e-5.
7. **Micro-batch 4** (16 runs out of memory), with gradient accumulation to 131,072 tokens
   per step.
8. **Iteration counts in reports** are total Φ evaluations. G4 "n = 8" means 8 iterations.
9. **Validation split** = the first 2,000 unique documents in FineWeb-Edu's fixed shard order.
   The source has no official validation split, and exact-text dedup keeps them out of train.
10. **G8 recall probes are plain text** (facts → distractors → "Question/Answer:"). The old
    chat-format probes do not suit a base LM. Values come from the held-out probe pools.
11. **The layer sweep uses its own seeded data permutation**, so it does not advance the main
    run's data cursor.
12. **`src/models/cpu_linear.py` stays in `src/`**, because `quantized_linear.py` (KEEP)
    imports it.
13. **Legacy layout:** `legacy/` holds a self-contained snapshot (`legacy/src`, scripts, docs,
    notebook). One legacy GPU test is marked xfail with the measured reason: an 8.5e-4 FLA
    GLA diff under fla-core 0.6.1.
14. **No notebook** (WP9 dropped at the user's request). Training is CLI-only through
    `scripts/run_l40s.sh` / `src.training.distill`.

## Next

Run `bash scripts/run_l40s.sh` on the L40S, about 6 h. The sweep, stages and audit then fill
in G3–G9 in `reports/eq/`. Baselines 2 and 3 (§5.1) need a second session before G4, G5 and
G8 comparisons are final.
