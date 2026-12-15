# Current status — 2026-12-15

## Full-depth retrofit and the donor decision (2026-12-15, end of session)

**Next: replace the donor with Qwen3.5-0.8B-Base (teacher: a larger Qwen3.5, same tokenizer).
Implementation plan for the A100: `docs/plan_qwen35_donor.md`.** Code is on branch
`softmax-mixer` (pushed; builds on PR #11 `exact-decoding`).

Why (FineWeb-Edu val, 16 × 2048 tokens; CE overall, and 0-16 → 1024-2048 by position):

| model | CE | by position |
|---|---|---|
| SmolLM2-135M, all 30 layers | 2.68 | 4.11 → 2.62 |
| SmolLM2-360M (teacher) | 2.43 | 3.75 → 2.38 |
| 84M trained (val 5.58) | 5.62 | 6.19 → 5.57 (flat) |
| donor layers 0-5, 20-21, 24-29 as a plain stack, **no training** | 7.31 | 7.55 → 7.42 (flat) |
| same, core 20-21 run 3× | 8.77 | |
| donor 0-11 + 20-21 + 24-29 / 0-19 + 24-29 / drop only 22-23 | 4.81 / 4.30 / 3.37 | |

- **Layer truncation is the dominant loss**, and the yz wrapper made the start worse (converted
  CE 13.7 vs 7.31 for the plain kept layers).
- **Mixer comparison** (`scripts/mixer_ab.sh`, fresh conversions with the 84M map, 20M stage 1 +
  40M stage 2): softmax prelude/coda + delta core **7.05** (3 it.) vs all delta rule **7.40**; both
  flat by position at this stage. All-softmax (A) diverged to NaN when the attention core's no-grad
  iterations were replayed from CUDA graphs (eager is finite from the same checkpoint); attention
  cores now run eagerly. A was paused at step 81 (resumable).
- **New code:** `EQConfig.attention_blocks` / `attention_window` / `rope_theta`
  (`SoftmaxAttentionMixer`, `KVCache`, exact copy of the donor's attention; tested against HF);
  `core_mode='feedback'`: y ← core(x + W_fb·RMSNorm(y)), W_fb = 0 at init, no inject/f norms.
  Converting all 30 SmolLM2 layers this way (`configs/fulldepth/F_attn_feedback.yaml`) gives a
  148M model equal to the donor at any iteration count (val CE 2.6557 = 2.6557).
- **Full-depth run** (KL to 360M + 0.5 CE, LR 9e-5): val CE 2.700 / 2.698 / 2.697 at 6.6 / 13.1 /
  19.7M tokens (iterations 1/3/8 within 0.001), interrupted by the shutdown at ~step 180 of 306;
  resume with `bash scripts/fulldepth.sh`. Not yet below the donor; a no-loop control is needed
  before crediting any gain to the loop.
- **Known costs:** the softmax blocks expand the donor's 3 K/V heads to 9 (KV cache 135 MB vs the
  donor's 45 MB for 2048 tokens in bf16; 198 MB with exact decoding at K=8; 13M redundant
  parameters) — switch to native GQA (plan, Phase 2). Our `GatedDeltaMixer` lacks Gated DeltaNet's
  short convolution and output gate (plan, Phase 2).
- **Why not a Qwen teacher for SmolLM2:** vocabularies differ (49,152 vs ~248K); token-level KL is
  impossible. Qwen ids also do not fit the uint16 data format (plan, Phase 3).

## Exact decoding (2026-12-15, later session)

Sweep result: `distill/ce0.5` won (val CE 5.701, tied with the 9e-5 control). The 150M-token
continuation of the 84M model finished at val CE **5.579** (1 it. 5.585, math 5.059), 0.11–0.13
below where the 52M fits put that token count; the curve is flattening (about 0.04 per 100M at
the end). Local only: `checkpoints/l40s_6h_grow84m_ce0.5/stage2/final.pt`.

**Trained checkpoints are not equilibrium models, and the default decoder did not compute what
eval measures.** Measured on validation text (84M final, fp32):

- The parallel solve (training, eval) and the fixed-point recurrence (`generate`) agree only at
  a converged fixed point. The parallel solve's iteration k reads the prefix's iteration-k
  states; the recurrence reads the prefix's final states. CE at 1 iteration is identical; from 2
  iterations on, the recurrence is 1.0–1.3 nats worse (4×256 tokens: 5.98 vs 7.31 at k=2, 6.00 vs
  6.99 at k=8). G9 fails on every trained checkpoint (max Δlogit 21–32).
- The trained core is not contractive: the damped map's top gain is 1.03–1.20 (power iteration),
  against 0.63 for the converted init, which converges to residual 3e-7. Training supervises only
  iterations 1–10 (n_solve ∈ U[0,8] + 2 grad steps), λ_fp is 0.1, and the Jacobian penalty bounds
  the mean gain (Frobenius), not the top one.
- The fixed point predicts worse than early iterates: val CE 5.732 / **5.686** / 5.686 / 5.716 /
  5.771 / 5.915 at 1 / 2 / 3 / 8 / 16 / 64 iterations (stage-2 52M: 5.935 at 3 → 6.182 at 64).
  The model is effectively an unrolled 2–3-step network; CE@1 ≈ CE@8 hid the optimum in between.

**Fix (inference): `generate --exact`** keeps one core state per iteration (`EQState.iterations`,
`init_state(..., iterations=K)`) and runs exactly K iterations per token, so decoding equals the
K-iteration parallel solve: max Δlogit 1e-4 on CPU fp32 (`verify` now reports `exact_decoding`),
CE identical on GPU. Cost: core state ×K (84M: 2.65 MB → 4.4 MB at K=3, 8.8 MB at K=8), no
adaptive halting. K defaults to 8; K=3 is best on the current checkpoint. Also: `--backend`
override (trained checkpoints store `fla`, CUDA only) and CUDA sampling no longer crashes
(the CLI passed a CPU generator).

**Open (training):** make the core a real equilibrium so the constant-state recurrence is
correct and more iterations help: penalise the top Jacobian gain (power iteration, target < ~0.9)
instead of the Frobenius mean, supervise deeper solves (16–32) and the converged output, and
track CE at the fixed point and G9 during training. First test: a 20M-token sweep variant.

## Session 2026-12-15: continued pretraining, math mix, depth growth

Hub repo `leonidas123/lolapop-eq` (private) holds every state below; local copies are on the Modal volume.

| Run | Hub path | Result |
|---|---|---|
| Stage 1 (core 20,21) | `stage1/final.pt` | done 12-14 (99.9M tokens) |
| Stage 2 | `stage2/final.pt` (545.1M tokens) | val CE 6.437 → **5.861** (8 iters), residual 0.011, gap 0.004 |
| G2 on the trained stage-2 model | `reports/eq/parity_trained.json` | **pass**: bf16 max ΔCE 0.00086 (G1 0.00027) |
| Stage 3 (spikes), stopped at 78M tokens | `stage3/ckpt_0000596.pt`; local `checkpoints/archive/stage3_on_stage2_545M/` | coda spikes cost ~0.5 nats; **core spikes cost ~4 nats** (val CE 9.84) and iterating then hurt (CE@8 > CE@1, residual 0.053). Paused: stage 2 is the bottleneck |
| Stage 2 extension, stopped at 694.7M tokens | `stage2/ckpt_0005300.pt` (sha256 `1ded1de5…`) | best val CE **5.808** |
| Math mix (30% UltraData-Math), from ckpt 5300 | `math30/stage2/` | 400M tokens; FineWeb val CE 5.805 and math CE 5.794 at step 100 |
| Depth growth 52M → 84M, from the math final | `grow84m/stage2/` | donor layers 2–5 (prelude) + 24–27 (coda); grown logits identical (max abs diff 0.0); starts automatically after the math run |

The training loss is KL(360M teacher) + 0.1·CE. Fitting it across stage 2 gives L ≈ 1.90 + 6.75·T(M tokens)^-0.19,
which reaches 3.5 at about 2B tokens and 2.5 only at about 340B: at 52M parameters the model, not the
token budget, sets the floor, hence the growth. Unmodified SmolLM2-135M scores CE 2.66 on the same eval.

New this session: `src/data/mix.py` and `src/data/sources.py` (UltraData-Math, fresh FineWeb-Edu after a base
manifest, CJK filter), `data.start_fresh` and a math-domain eval in the trainer, per-block
`train.lr_scale`, `src/convert/grow.py` (function-preserving growth), `scripts/extend_stage.sh`
(absolute-budget continuation with restarts), `scripts/grow_and_train.sh`. Also: distillation variants in
the fused head loss (`train.temperature`, `train.kd_topk`; the default stays the original kernel),
`src/training/sweep.py` (resumable sweep runner) and `scripts/sweep_then_train.sh`.

Why the sweep: the val CE fits from 35–51 evals level off at 5.4–5.6 for the 52M recipe, far above what
~24M non-embedding parameters should reach. Val CE at 1 iteration ≈ val CE at 8, so iterating the core adds
almost nothing. The stage-2 peak LR (3e-4, later 9e-5) is low for this size, so the next levers are depth
(growth), LR, and the distillation objective.

### Next session runbook (a fresh VM keeps the Modal volume, not the home directory)

```bash
cd /workspace/lolapop
printf 'torch==2.15.0\ntriton==3.9.0\n' > /tmp/pin.txt
pip install -r requirements-gpu.txt -c /tmp/pin.txt        # numpy, fla-core, transformers, ... (torch is in the image)
hf auth login                                               # write access to leonidas123/lolapop-eq
bash scripts/sweep_then_train.sh >> logs/run_l40s.console 2>&1
```

`sweep_then_train.sh` (about 2 h, then continues training):
1. Takes the newest grow84m checkpoint, from local storage or `grow84m/` on the Hub.
2. Runs 30M-token comparisons from that one checkpoint, on identical data (`configs/sweep_grow84m.yaml`):
   - **LR phase:** peak LR 9e-5 (the current setting), 3e-4, 1e-3 and 2e-3.
   - **Distillation phase,** on the best LR: `lambda_ce` 0.5, KL temperature 2, and top-50 KL.
3. Writes `checkpoints/sweeps/grow84m/summary.md` and `best.yaml`.
4. Continues stage 2 from the same checkpoint with the winning settings. That run uploads under `grow84m_<winner>/`.

To continue the 84M run with its current settings instead, run `bash scripts/grow_and_train.sh`.

`gh` is not in the image: install the release binary to `~/.local/bin`, then `gh auth login` and
`gh auth setup-git`. The repo-local git identity is kept in `.git/config`. If the volume is lost,
`grow_and_train.sh` still resumes from the Hub (`grow84m/stage2/latest.json`), provided
`data/mix_math30_400m` is rebuilt first:
`python -m src.data.mix --base data/fineweb_edu_1p2b/manifest.json --output-dir data/mix_math30_400m
--general-tokens 280M --math L2=50M L3-textbook=25M L3-multistyle=25M L3-qa=20M`. That needs the base
FineWeb-Edu manifest, so rebuild that first, with the README command. A resume needs the same data hash
(`060a9300…` for the mix). Both builds use pinned revisions and a seeded shuffle, but rebuild
determinism is untested, so compare the hash before resuming.

### Architecture work in progress (unmerged, on the volume)

**Sweep status at shutdown:**
- LR phase: 9e-5 won among 9e-5 / 3e-4 / 1e-3 / 2e-3 (5.701 / 5.721 / 5.906 / 6.473), so 5e-5 and 3e-5 were added.
- `ce0.5` is paused at 13.4M tokens and resumes next session.
- T2 and top50 haven't run yet.
- The continuation budget is now 150M tokens.
- Changed settings now force a variant to retrain; the old run is kept aside.

**(3) Layer-wise distillation is implemented and CPU-tested, but not yet run on the GPU.** Turn it on with `train.lambda_hidden` > 0 (default 0, off):
- It matches each prelude and coda block's output to SmolLM2-135M's residual stream after the same donor layer, using the layer map.
- Both streams are RMS-normalised per token, then standardised per channel (`hidden_match_loss`).
- The core is iterated, so it is not matched.
- It costs one 135M donor forward per micro-batch.
- First GPU check: a 20M-token sweep variant with `train.lambda_hidden: 0.1`, against the 9e-5 control.

**(1) Hybrid mixer is planned, not started.** Convert 1–2 prelude/coda blocks to sliding-window softmax attention. It touches:
- `Block`/`GatedDeltaMixer` (a mixer type per block);
- `fused.py`, which needs a non-fused fallback for attention blocks;
- the recurrent inference state, where a W-token KV window replaces the O(1) delta-rule state for those blocks;
- `convert_smollm2.py`, which copies q/k/v/o with RoPE;
- the G9 parity test.

The donor's attention weights are used directly, so those layers start as the original layers within the window. They stay out of the iterated core, which keeps the fixed-point solve unchanged.

**Iterations must stay useful.** Neither dropping nor shrinking the core is an option. Track CE(1 it.) − CE(8 it.): it was 0.00 at the stage-2 end and 0.03 on the grown model.

Open items: G3–G9 audit on the grown model, stage 3 redesign (core spikes need a gentler phase-in or
stay dense), baselines 2 and 3.

## Status as of 2026-12-14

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
| G2 bf16 parity (≤ 0.02 nats) | **pass**, close to tolerance | eager bf16 max ΔCE 0.0166, fused training path 0.0148; same file. `run_l40s.sh` re-measures on the run's init |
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
- **Throughput (stage 2, bf16, 360M teacher, micro-batch 4×2048, n_solve 0–8 + Jacobian every
  4th step):** **46.5k tokens/s, 22% MFU, 9.4 GB peak**, up from 33k tokens/s and 14 GB
  (`reports/eq/throughput_fused.json`). Stage 1 runs at 202k tokens/s. With stage 1 capped at
  its planned 100M tokens (8 minutes) and its spare slot time moved to stage 2, the probe's
  budgets are 100M / 542M / 151M tokens for stages 1/2/3. The plan assumed 700M for stage 2.
  Where the time went, per 8,192-token micro-batch (224 → 166 ms):

  | Change | Effect |
  |---|---|
  | Compiled fused block path (`src/models/fused.py`): one GEMM for q/k/v/β/decay, one for gate/up; RMSNorm, casts, activations and residuals fused | student fwd+bwd 153 → 108 ms; ~7,200 → ~4,000 kernels per step |
  | Teacher targets as bf16 logits + compiled fp32 log-sum-exp (bf16-exact; was a 1.6 GB fp32 log-prob tensor) | teacher stage 69 → 58 ms |
  | No host syncs in the hot loop (residual traces and loss terms stay on device; one sync per optimizer step) | ~5 ms |
  | CUDA-graphed no-grad fixed-point iterations, compiled damping/residual step | ~3 ms per 4 iterations; bit-identical |

  Tried and rejected, with measurements: micro-batch 2/8/16 (38k/46k/39k tokens/s, all
  slower than 4); compiled teacher (59 vs 53 ms eager); FP8 (e4m3, row-wise) teacher
  (98.6 vs 52.6 ms, and KL 0.016 nats from the bf16 teacher). What remains is close to
  hardware limits: student GEMMs run at about 173 TFLOPS against a measured bf16 ceiling of
  190–228, and the fused elementwise kernels run near the 864 GB/s memory bandwidth.
  `G2` now also gates the fused bf16 training path: ΔCE ≤ 0.0148 against fp32
  (`reports/eq/smoke_parity.json`).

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
14. **Compiled fused training path.** CUDA training runs the compiled fused blocks and
    CUDA-graphed no-grad iterations (`train.fused`, `train.cuda_graphs`, both on by default).
    The eager modules in `equilibrium.py` remain the specification, and a GPU test checks the
    fused path against them (graphs bit-identical). The q/k L2 norm is fused by
    `torch.compile`, not FLA's in-kernel option, so the kernel call keeps the §9.1 contract.
15. **Stage-1 budget capped at the plan's 100M tokens**; the rest of its 30-minute slot goes
    to stage 2.
16. **Robust continued training (beyond the plan):**
    - **Checkpointing:** rolling checkpoints that are validated on resume, saved on SIGTERM
      with exit code 75, with up to 5 automatic restarts per stage.
    - **Non-finite steps:** skipped, with a rollback after repeats.
    - **Extension:** `--extend TOKENS` continues a finished stage with a re-warmed schedule.
    - **Hub sync:** to `leonidas123/lolapop-eq` every 30 minutes and at each stage end, with
      resume-from-Hub. Real uploads are untested from this session, which has no `HF_TOKEN`;
      the upload and resume logic is tested against an in-memory fake Hub.
    - **Volume durability:** checkpoint writes are fsynced, but whether the Modal volume
      persists them through a hard container loss is outside the trainer's control. The Hub
      copy is the off-machine backup. `LOLAPOP_AFTER_CHECKPOINT` can run a commit command
      after each save.
17. **G2 is gated on the trained model.**
    - **Preflight result:** in the 2026-12-14 run, preflight G2 failed on the untrained (12,13)
      init, with max ΔCE 0.030 at 9 iterations against a 0.02 tolerance, while CE was about 19
      nats. At 1 iteration the gap was 0.0009.
    - **Why the fallback wasn't taken:** the plan's fallback (fp32, budgets halved) would have
      cut stage 2 from about 545M to about 270M tokens.
    - **Decision:** training stays in bf16, and G2 is re-measured on the trained stage-2
      checkpoint (`reports/eq/parity_trained.json`). That measurement is the gate of record in
      `audit.json`; if it fails, it is reported as failed.
18. **No notebook** (WP9 dropped at the user's request). Training is CLI-only through
    `scripts/run_l40s.sh` / `src.training.distill`.

## Next

Run `bash scripts/run_l40s.sh` on the L40S, about 6 h. The sweep, stages and audit then fill
in G3–G9 in `reports/eq/`. Baselines 2 and 3 (§5.1) need a second session before G4, G5 and
G8 comparisons are final.
