# Build & Run Instructions: JEPA Interpreter Feasibility Study

Read this before touching the code. It's written for whoever implements `docs/PLAN.md`, whether that's a person or a coding agent such as Claude Code (it works fine copied to `CLAUDE.md` at the repo root). The PRD says **what** and **why**, the PLAN says **which files and tests**, and this file covers **how to behave** while building and running.

---

## 1. What you're building, in four sentences

A frozen Qwen reads a short Python program. A small looped "predictor" thinks silently for K steps and predicts the *embedding* of the answer. A LoRA-tuned copy of Qwen (the "interpreter") turns that embedding into the answer text, without ever seeing the program. We compare this against the same Qwen answering directly (A0) and answering after writing a full execution trace (A1, chain of thought).

## 2. Non-negotiable invariants

Breaking any of these invalidates the experiment. If one seems to block progress, stop and ask.

1. **The interpreter never sees program text.** Its input is `[soft tokens] + "\nAnswer:"` and nothing else. `Interpreter.build_inputs` takes only `(S, S_mask)`.
2. **No train/test leakage.** Splits are disjoint under `normalized_hash`. Never tune anything on `test_*`; use `val_*` for model selection.
3. **Gate thresholds in PRD §9 are frozen.** Don't edit them, and don't re-define "pass" after seeing results.
4. **Same backbone, tokenizer, data and LoRA recipe across arms.** The only intended differences are those in PRD §6.
5. **The target encoder is frozen and runs under no_grad.** No gradient ever reaches Qwen's base weights.
6. **Report every run, including failures.** Each gate result goes into `runs/GATES.md` with its date, config hash, seed and numbers.

## 3. Stop-and-ask points

Halt, write a short report (what ran, the numbers, what you propose) and wait for the human at:

- **G1 failure.** Propose a band shift; don't apply it.
- **G2 failure at both layers.**
- **G4 failure after the A3 variant and the A2+CE ablation.**
- **Any config that peaks above 22GB on the L4.**
- **Any need to change the backbone** beyond the documented Qwen3-0.6B fallback.
- **Anything that would add an arm, metric or dataset** not in the PRD.

## 4. Environment (L4, 24GB)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match the machine's CUDA driver
pip install "transformers>=4.57" peft pyyaml numpy matplotlib pytest     # bump transformers if the Qwen3.5 checkpoint needs a newer one
pip install -e .
python scripts/env_check.py --config configs/base.yaml
```

What `env_check` should show on an L4: a bf16 matmul around **70–110 TFLOPS** (dense peak is ~121), the model loading in bf16 with SDPA attention, and peak memory under 4GB for one 256-token forward pass. Much lower matmul throughput usually means a throttled or shared GPU; check `nvidia-smi -q -d CLOCK,POWER`.

**L4 specifics**
- **Memory bandwidth is only 300 GB/s**, so decoding is slow. Batch generation at **64** and never evaluate one example at a time. CoT evaluation is the slowest job; that's expected.
- Use **bf16 autocast** and **gradient checkpointing** for anything that backpropagates through Qwen, including LoRA.
- Use **`attn_implementation="sdpa"`**. Don't install FlashAttention; it isn't needed.
- `torch.compile` is optional. Don't enable it until a run works without it.
- If the Qwen3.5 checkpoint uses custom kernels (e.g. linear-attention layers through Triton or FLA), Task 1 must confirm they run on this GPU. If they don't, use the fallback model and note it in `runs/ENV.md`.

## 5. Order of work

Follow `docs/PLAN.md` Tasks 1→12 in order. Each task is test-first:

1. Write the failing test.
2. See it fail.
3. Implement.
4. See it pass.
5. Commit.

GPU-only tests are marked `@pytest.mark.gpu`. Run `pytest -m "not gpu"` locally, and the full suite on the L4.

**Debug on smoke config first.** Every trainer must run end-to-end with `configs/smoke.yaml` (1k train examples, 50 steps, tiny eval) before any full run. A full run that crashes after an hour is the most expensive mistake on this project.

## 6. Commands cheat sheet

```bash
# data
python -m jepa_interp.data.build --config configs/base.yaml

# baselines
python -m jepa_interp.train.sft --config configs/a0_direct.yaml
python -m jepa_interp.train.sft --config configs/a1_cot.yaml

# G2: interpreter on true targets
python -m jepa_interp.train.interp --config configs/g2_interp.yaml --mode slots --layer l_y
python -m jepa_interp.train.interp --config configs/g2_interp.yaml --mode pool  --layer l_y

# latent
python -m jepa_interp.train.latent --config configs/a2_latent.yaml
python -m jepa_interp.train.latent --config configs/a3_latent_step.yaml --step_supervised   # only if G4 failed for A2

# eval (repeat per split / K)
python -m jepa_interp.eval.evaluate --run runs/a0_direct/seed0 --split test_D3
python -m jepa_interp.eval.evaluate --run runs/a2_latent/seed0 --split test_D3 --k 8

# report
python -m jepa_interp.eval.report
```

## 7. Run hygiene

- **Every run directory contains:** the resolved config (`config.yaml`), git commit hash, seed, `train_log.jsonl` (step, loss, lr, tokens/s, mem), `peak_mem.txt`, and the checkpoints.
- **Checkpoint every 15 minutes** of wall-clock time and support `--resume`. Cloud L4s get preempted.
- **Seeds:** use 0 for everything at first. Run seeds 1 and 2 only for the G4 finalists (PLAN Task 12).
- **Logging:** stdout plus JSONL. Weights & Biases is optional and must never be required.
- **Data files are generated, never edited by hand.** Regenerate with `build.py` if the generator changes, and bump `data/VERSION`.

## 8. Time & budget expectations (one seed, all arms)

| Stage | Expected L4 time |
|---|---|
| Data build (CPU) | 10–30 min |
| A0 + A0+ | ~1.3 h |
| A1 CoT | ~1.4 h |
| G2 | ~15–30 min |
| A2 | ~1.3 h |
| A3 (only if needed) | ~1.8 h |
| Evaluation, all | ~30 min |
| **Total** | **~7–8 h** |

If any stage takes more than **2×** its estimate, stop and profile; check tokens/s in `train_log.jsonl` against the ~45 TFLOPS planning assumption. Don't just let it run.

## 9. What "done" looks like

- `runs/GATES.md`: G0–G4 with numbers, plus the G5 faithfulness gap, and an explicit **PASS / FAIL** for the thesis.
- `runs/pareto_D3.png`: EM vs generated tokens on D3. A0, A0+ and A1 are points; the latent arms are a line over K = 1…16.
- `runs/results_table.md`: arm × level EM, tokens, FLOPs and wall-clock time.
- A short `runs/SUMMARY.md` of no more than one page, covering:
  - the verdict
  - the three most surprising observations
  - what to change at scale

## 10. Don'ts

- Don't feed program text, the query string or any hint to the interpreter.
- Don't select checkpoints, difficulty bands or K values using test splits.
- Don't add CE loss through the latent unless you're running the documented A2+CE ablation.
- Don't "fix" a weak result by quietly enlarging the predictor. Size changes are a new arm and need the human's approval.
- Don't report wall-clock speedups as the main result; tokens and FLOPs are the primary efficiency metrics (PRD §8).
