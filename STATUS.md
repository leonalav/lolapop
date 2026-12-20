# Latent world model study: status on 2026-12-20

Paused after A0 at the owner's request. Results are in [reports/jepa_interp/](reports/jepa_interp/), the reasons for every
departure from the plan in [docs/DEVIATIONS.md](docs/DEVIATIONS.md).

| Step | State |
|---|---|
| G0 data | **pass**: 2,000 of 2,000 re-run programs agree, no program in two splits |
| G2 decodability | **pass** with T2 slots at layer 12 (100%); T1 pooled gets 94.5%, 26% on answers not seen in training |
| A0 direct, seed 0 | done: D1 70.6%, D2 53.8%, D3 36.1%, D4 27.4% exact match on test |
| A1 chain of thought | **not started; next.** Needs at least 70% on D3 for G1, since A0 + 15 points is only 51.1% |
| A2, A0+ | written and smoke-tested, not trained. A2 waits for G1 |
| A3 | not written; only needed if A2 fails G4 |

There is no result on the thesis yet. `runs/` and `data/` are not in git. The data is seeded: rebuild it and compare with
`reports/jepa_interp/data_sha256.txt`.

> Everything below is the record of the earlier Lolapop-EQ work, whose open experiments (`fold_m256_kl`) are paused, not
> finished. The repo's purpose changed on 2026-12-20; see [README.md](README.md).

# Current status — 2026-12-20

## Donor switch to Qwen3.5-0.8B (branch `qwen35-donor`, in progress)

The SmolLM2 equilibrium model stopped at val CE 5.58 (84M, `grow84m_ce0.5/stage2/final.pt`, 150M tokens)
against 2.70 for unmodified SmolLM2-135M on the same windows. The likely cause is calibration: `f_norm` gives channel 17
a gain of 236 (median 31) three times per iteration, so three channels carry ~96-100% of the core output.
Capping the gains at their median takes the untrained stage-1 model from CE 13.6 to 11.2; whether a capped
model trains to a better loss was not tested. The work moved to a donor that needs no truncation.

**Donor.** `Qwen/Qwen3.5-0.8B`, commit `2fc06364…`, weights sha256 `04b1c301…` (checked on load). 24 text layers:
18 are already Gated DeltaNet (short convolution, output gate) and 6 are gated attention with 8 query and
2 K/V heads (3, 7, 11, 15, 19, 23). 752,394,048 parameters including the new loop gain.

| Step | State | Evidence |
|---|---|---|
| Exact copies of both layer types, conversion | done | against Transformers in fp32 with the same reference kernel: max logit difference 8e-5. With the FLA kernel 0.047, from the kernel's own ~5e-4 rounding; CE 2.8022 reference / 2.8023 FLA / 2.8025 bf16 (8 sequences) |
| Qwen tokens, uint32 data | done | 300.2M FineWeb-Edu train tokens, revision `87f09149…`; 16-bit manifests still load |
| Attention transfer, 6 mixers, 30M tokens | done | mean held-out error 0.154 (0 = exact, 1 = no output); `reports/qwen35/transfer_evals.jsonl` |
| Sensitivity | done | `reports/qwen35/sensitivity.json` |
| Distillation, 3 variants x 10M tokens | done | `reports/qwen35/distill_evals.jsonl` |
| Loop objective test, 2 runs x 3M tokens | done | same file, `loop_ce` and `loop_ce_control` |
| Long-range recall | done | `reports/qwen35/recall.json` |

Before any distillation (32 x 2,048 held-out tokens, donor CE 2.762): one attention layer replaced costs
0.010-0.019 nats KL; layers 3+7+11 together 0.045; all six 0.142 (CE 2.889). CE on web text does not show
lost long-range recall, hence the separate test.

**Loop.** Core = layers 12-15, `u <- F(x + g (u - x))`, per-channel `g` starting at 0, where every iteration
count equals the donor. `top_gain` penalises the largest singular value of the loop's Jacobian.
`all_noloop` is the control.

**Distillation results** (10M tokens, 32 x 2,048 held-out tokens, donor CE 2.762). One run per variant.

| Variant | KL before | KL after | CE after | Same top token |
|---|---|---|---|---|
| `all_noloop` | 0.142 | 0.102 | 2.837 | 84.9% |
| `all_loop`, 4 passes | 0.142 | 0.102 | 2.837 | 84.9% |
| `keep2_loop` (19 and 23 stay attention), 4 passes | 0.077 | **0.059** | **2.808** | 87.9% |

**Recall is the open problem.** Share of 50 probes with the whole 5-digit code right (4 facts, then filler text):

| Filler tokens | Donor | `keep2_loop` | All six replaced (4 trained models) |
|---|---|---|---|
| 256 | 100% | 76% | 2-4% |
| 1,024 | 100% | 40% | 0% |
| 4,096 | 100% | 2% | 0% |
| 8,192 | 100% | 0% | 0% |

Web-text CE and KL hid this, so recall should be reported for every future run.

**The loop does not help so far.** In `all_loop`, 1 and 4 passes score the same (KL 0.1022 / 0.1021) and the gain settles near
0.013. Probable cause: every pass count was trained towards the donor's one-pass output. `loop_ce` (gain starts at
0.1, real next-token CE on steps with 2+ passes, no layer matching in the core) ends at CE 2.821 with 4 passes
and 2.826 with 1; its control with the same losses and one pass ends at 2.822 (64 sequences, donor 2.785). That is a tie.

**Which attention layers carry recall** (`scripts/recall_layers.py`, raw rows in `reports/qwen35/recall_layers.jsonl`;
untrained models with the transferred mixers, 50 probes per distance):

| Kept | 1,024 | 4,096 | 8,192 | CE | KL |
|---|---|---|---|---|---|
| 3+7+11+15 | 100% | 100% | 100% | 2.791 | 0.038 |
| 7+11+15+19 | 100% | 96% | 98% | 2.787 | 0.027 |
| 3+11+15 | 98% | 94% | 94% | 2.803 | 0.050 |
| 7+11+15 | 100% | 90% | 92% | 2.799 | 0.048 |

Every set at 80% or more at 4,096 keeps one of 3/7, layer 11, and one of 15/19. 19 and 23, kept by `keep2_loop`, are
the two whose removal alone costs no recall. The best pair (7+15) gets 22% at 4,096.

**Bounded K/V caches** (`src/models/retention.py`, `src/training/retention.py`): TRIM-KV retention gates on the kept
layers, gate-only training with lookup data, budgets 64-512 (`ret_m*` in the config). `ret_m256` and `ret_m512` on 3+7+11+15, 5M tokens each
(`reports/qwen35/retention/`; 8 x 8,192 tokens of text, 200 recall probes per distance, read in chunks of 128):

| Kept | CE | KL from full cache | 1,024 | 4,096 | 8,192 |
|---|---|---|---|---|---|
| everything (full cache) | 2.748 | 0 | 99% | 100% | 100% |
| most recent, M = 256 | 3.570 | 0.760 | 0% | 0% | 0% |
| first 4 + most recent (`sink`), M = 256 | 2.817 | 0.073 | 0% | 0% | 0% |
| trained gates, M = 256 | 2.780 | 0.043 | 92% | 47% | 18% |
| most recent, M = 512 | 3.350 | 0.555 | 0% | 0% | 0% |
| first 4 + most recent (`sink`), M = 512 | 2.785 | 0.043 | 0% | 0% | 0% |
| trained gates, M = 512 | 2.766 | 0.027 | 97% | 59% | 26% |

The gates learn to hold facts that both fixed rules lose, but with the training score (t - i) log beta they fade with
distance, and twice the space helps only a little.

**Why they fade (2026-12-19, no training;** `scripts/eviction_study.py`, raw rows `eviction_*.jsonl` in the same folder**).**
Traced on 100 probes per distance with another seed and other filler text. With the asked statement protected from
eviction, recall is 100%. Leaving only layer 15 unprotected brings back nearly all misses (21% / 24% at 8,192 for
M = 256 / 512); leaving only 3, 7 or 11 unprotected costs at most 2 points. In failed probes 97-100% of the code digits in
layer 15 still rank within the top M by log beta: they are lost on age, not on a poor gate.

**Weaker age penalty.** Eviction score log beta * age^p with the newest W tokens always kept (`retention_power`,
`retention_window`; 1 and 0 are the old rule). **p = 0.25, W = 64 is now the rule in `configs/l4_qwen35.yaml`**
(W = 16 and 32 for the unrun M = 64 and 128). The published `ret_m*` files predate these fields, so loading one directly
with `load_hybrid` still gives the old rule; `score` uses the config's. Same trained gates, standard 200 probes and text:

| M | Rule | CE | KL from full cache | 1,024 | 4,096 | 8,192 |
|---|---|---|---|---|---|---|
| 256 | p = 1 (old) | 2.780 | 0.043 | 92% | 47% | 18% |
| 256 | p = 0.25, W = 64 | 2.793 | 0.055 | 98% | 92% | 87% |
| 256 | p = 0, W = 64 | 2.802 | 0.062 | 97% | 96% | 93% |
| 512 | p = 1 (old) | 2.766 | 0.027 | 97% | 59% | 26% |
| 512 | p = 0.25, W = 64 | 2.773 | 0.035 | 99% | 98% | 88% |
| 512 | p = 0, W = 64 | 2.782 | 0.042 | 99% | 99% | 93% |

All four new rows still beat `sink` at the same M on CE, KL and recall. Relaxing the penalty only in layer 15, or in
11 + 15, costs less CE but recalls much less at 8,192 (tuning probes: 42-49% at M = 256, 73-78% at M = 512).
Limits: one training run per budget, one synthetic task, distances up to 8,192.

**Training with the same rule did not help (`ret_m256_p25`).** Fresh gates, same data, seed and 5M tokens, but the soft path
fades by log beta * age^0.25 with the newest 64 tokens unfaded (`fade_power`, `fade_window`) and the bias starts at 5.25,
which gives the same initial fade at 8K. Standard test, M = 256:

| Gates | Evicted with | CE | KL | 1,024 | 4,096 | 8,192 |
|---|---|---|---|---|---|---|
| `ret_m256` (trained at p = 1) | p = 0.25, W = 64 | 2.793 | 0.055 | 98% | 92% | 87% |
| `ret_m256_p25` | p = 0.25, W = 64 | 2.789 | 0.050 | 99% | 64% | 27% |
| `ret_m256` | p = 0, W = 64 | 2.802 | 0.062 | 97% | 96% | 93% |
| `ret_m256_p25` | p = 0, W = 64 | 2.802 | 0.061 | 98% | 97% | 84% |

CE gains 0.004 and recall at 8,192 falls by 60 points. Tracing both under p = 0.25, W = 64 (100 tuning probes: 89% and 26%),
nearly all lost digits are again lost on age: they rank within the budget by log beta but are too close to the tokens
around them. Likely reason, not proven: at p = 1 a token must have log beta very near 0 to last 8K tokens, which forces a
wide gap between facts and filler; at p = 0.25 a small gap already satisfies the loss. One run, one seed.
**Keep the gates trained at p = 1 and evict with p = 0.25, W = 64.**

**GDN fold-in, first run (`fold_m256`; `src/models/fold.py`): better scores, but not memory.** Each K/V head writes evicted
tokens into one 256 x 256 gated-delta state and later queries mix it into attention. Gates frozen from `ret_m256`, 5M tokens,
loss KL + CE. The fp32 state costs as much memory as 256 more stored tokens, so M = 512 is the fair comparison. Standard test:

| | CE | KL | 1,024 | 4,096 | 8,192 |
|---|---|---|---|---|---|
| M = 256, deleted | 2.793 | 0.055 | 98% | 92% | 87% |
| M = 256, fold-in | 2.766 | 0.054 | 99.5% | 97% | 91.5% |
| M = 512, deleted | 2.773 | 0.035 | 99% | 98% | 88% |

`scripts/fold_ablation.py` swaps the state the trained model reads (199 probes at 8,192):

| State | CE | 4,096 | 8,192 |
|---|---|---|---|
| own | 2.766 | 97% | 91.5% |
| of another sequence | 2.766 | 97.5% | 91% |
| empty | 2.791 | 90.5% | 87.4% |
| no fold-in | 2.793 | 91.5% | 86.4% |

Another sequence's state does as well, so the gain is a general correction learned from the CE term, not recall of evicted
tokens. The decays and mixing biases also barely left their initial values at this learning rate. `fold_m256_kl` trains on KL
only and lets them move. **Any fold-in result needs this swap test.**

**Next:** finish `fold_m256_kl` (paused at step 53 of 153; at step 40 KL was 0.050, against 0.054 for `fold_m256` at the same
step) and judge it by the swap test. M = 128 and 64 are configured but were not run. Still
open: a lower peak learning rate for distillation, and distilling on text that needs lookups of earlier facts.

L4 throughput: distillation is fastest at micro-batch 2 (about 4,200 tokens/s, 17.7 GB, at the 72 W power cap).
Micro-batch 4 does not fit without activation recomputation, which is 13-15% slower. Gate training on 8K windows runs
at about 4,000 tokens/s and 17.3 GB without recomputation.

# Status — 2026-12-15 (SmolLM2 donor)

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
