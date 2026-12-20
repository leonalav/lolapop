# JEPA Interpreter Feasibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Also read `docs/INSTRUCTIONS.md` before starting.

**Goal:** Build and run the gated feasibility study in `docs/PRD.md`: synthetic program-execution data, Direct and CoT baselines, and a JEPA latent model with an LM interpreter, all on one 24GB L4. The output is a Pareto plot of accuracy against generated tokens, plus a filled-in `runs/GATES.md`.

**Architecture:** A frozen Qwen backbone does three jobs: code encoder (layer L_x), target encoder (layer L_y) and interpreter (with LoRA, reading soft tokens). A small trainable predictor with a looped core turns code features and a query into predicted answer embeddings. The baselines are the same Qwen with LoRA, trained with standard SFT.

**Tech Stack:** Python 3.11, PyTorch ≥ 2.5 (CUDA build that matches the L4 driver), transformers (a version that supports the chosen Qwen checkpoint), peft, pyyaml, numpy, matplotlib, pytest.

**Spec:** `docs/PRD.md`

## Global Constraints

- Hardware: 1× L4, 24GB. Every training config must run at ≤ 22GB peak (`torch.cuda.max_memory_allocated`).
- Precision: bf16 autocast; `attn_implementation="sdpa"`; gradient checkpointing on for all Qwen training.
- Backbone: `MODEL_ID` from `configs/base.yaml`. Default is the Qwen3.5-0.8B HF id, confirmed in Task 1; fallback `Qwen/Qwen3-0.6B`.
- Layers: `L_x = round(0.75 * num_layers)`, `L_y = round(0.5 * num_layers)` (the G2 fallback for L_y is `round(0.75 * num_layers)`).
- Slots: m = 16 (T2). T1 = 1 pooled vector.
- Predictor: d_pred = 512, 8 heads, prelude 2 layers, core 2 layers, train with K ~ Uniform{1..8}, eval K ∈ {1, 2, 4, 8, 16}.
- LoRA: r = 16, alpha = 32, dropout 0.05, target all linear layers. A0+ picks its rank so trainable params are within ±10% of A2's trainable params.
- Loss: `(1 - cos) + 0.1 * mse(layer_norm(pred), layer_norm(target))`, averaged over valid slots.
- Data: value bounds [−999, 999]; lists ≤ 6 elements; constants in [−9, 9]; `range(n)` with n ≤ 6; trace cap 300 tokens; sizes train 120k (40k/level D1–D3), val 1k per level for D1–D3, test 3k per level for D1–D4.
- Difficulty by executed steps: D1 4–8, D2 9–16, D3 17–32, D4 33–64.
- Max lengths: prompt 384 tokens; CoT max_new_tokens 320; Direct and interpreter max_new_tokens 24.
- EM is computed with `ast.literal_eval` on both sides; an unparseable prediction counts as wrong and never crashes.
- Gate thresholds are those in PRD §9, verbatim. Never edit them.
- Seed 0 for screening; seeds 1 and 2 only for G4 finalists.

## Review Focus

1. **Information leak into the interpreter:** if any program token reaches the interpreter's input, the latent result is invalid. Pinned in Task 8 (`test_interpreter_input_has_no_program_tokens`).
2. **Train/test overlap after variable renaming:** the same program with renamed variables in both splits inflates every arm. Pinned in Task 3 (`test_splits_disjoint_under_normalized_hash`).
3. **Answer formatting noise:** `[1,2]`, `[1, 2]` and `-0` vs `0` must score as equal values, and garbage must score as wrong without crashing. Pinned in Task 6 (`test_em_value_equality_and_garbage`).
4. **Unbounded or invalid generated programs:** values out of bounds, list overflow, or exceptions at runtime must be rejected, never silently kept. Pinned in Task 2 (`test_rejects_out_of_bounds_and_errors`).
5. **K extrapolation instability:** at K = 16 the state must stay finite and normalized. Pinned in Task 9 (`test_predictor_finite_at_k16`).

---

## File Structure

```
jepa-interp/
  pyproject.toml
  configs/
    base.yaml            # model id, layers, lengths, paths, seeds
    smoke.yaml           # tiny sizes for end-to-end debugging (1k train, 50 steps)
    a0_direct.yaml  a0p_direct_pm.yaml  a1_cot.yaml
    g2_interp.yaml  a2_latent.yaml  a3_latent_step.yaml
  src/jepa_interp/
    config.py            # load_config(path) -> Config (dataclass, merges base.yaml)
    data/execute.py      # sandboxed execution + trace
    data/generate.py     # random program generator, difficulty
    data/build.py        # CLI: build splits, dedupe, stats -> data/*.jsonl
    data/format.py       # prompt/target templates for each arm
    models/backbone.py   # load frozen Qwen, layer features, LoRA wrapping
    models/target.py     # target encoder T1/T2
    models/predictor.py  # looped JEPA predictor
    models/interpreter.py# soft-token projection + LoRA Qwen decoding
    train/sft.py         # A0, A0+, A1 trainer (CLI)
    train/interp.py      # G2 interpreter pretraining on true targets (CLI)
    train/latent.py      # A2, A3 trainer (CLI)
    eval/metrics.py      # EM, token counts
    eval/flops.py        # analytic inference FLOPs per arm
    eval/evaluate.py     # CLI: run any arm on a split, write results jsonl + summary json
    eval/diagnostics.py  # round-trip, latent-NN EM
    eval/report.py       # CLI: Pareto plot, gates table -> runs/GATES.md
  tests/                 # mirrors src/
  runs/                  # gitignored: checkpoints, logs, results
  data/                  # gitignored: generated jsonl
```

---

### Task 1: Scaffold, config and environment check

**Files:**
- Create: `pyproject.toml`, `configs/base.yaml`, `configs/smoke.yaml`, `src/jepa_interp/config.py`, `scripts/env_check.py`, `.gitignore`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `load_config(path: str) -> Config`, a frozen dataclass with fields `model_id: str, l_x: int | None, l_y: int | None, m_slots: int, d_pred: int, lora_r: int, lora_alpha: int, max_prompt: int, max_new_cot: int, max_new_short: int, seed: int, data_dir: str, run_dir: str` and a nested `train: TrainConfig(lr: float, batch_size: int, grad_accum: int, epochs: int, warmup_ratio: float)`. The arm configs override base via a `defaults: base.yaml` key.

- [ ] **Step 1: Write failing tests**: `test_load_merges_base` (an arm yaml overriding `lora_r` keeps base `model_id`) and `test_missing_key_raises` (an unknown key raises `KeyError`).
- [ ] **Step 2: Run** `pytest tests/test_config.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `load_config`** with yaml and dataclasses. Unknown keys raise.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Write `scripts/env_check.py`.** It prints the GPU name, total memory, a bf16 matmul TFLOPS measurement (8192³, 20 iterations), and `num_layers` and `hidden_size` for `model_id`. It runs one forward pass of the model with `output_hidden_states=True` on a 256-token input under SDPA, and prints the peak memory.
- [ ] **Step 6: Run** `python scripts/env_check.py --config configs/base.yaml` on the L4. Expected: matmul ≥ 70 TFLOPS, forward OK, peak < 4GB. Record the model id, `num_layers` and `hidden_size` in `runs/ENV.md`. If the Qwen3.5 checkpoint fails to load or run, switch `model_id` to `Qwen/Qwen3-0.6B` and note it in ENV.md.
- [ ] **Step 7: Commit** `chore: scaffold, config, env check`.

### Task 2: Sandboxed executor and trace

**Files:**
- Create: `src/jepa_interp/data/execute.py`
- Test: `tests/data/test_execute.py`

**Interfaces:**
- Produces: `execute(src: str, timeout_s: float = 1.0) -> ExecResult` with `ExecResult(ok: bool, final_vars: dict[str, int | list[int]], trace: list[TraceStep], steps: int, error: str | None)` and `TraceStep(line: int, changes: dict[str, int | list[int]])`. Also `format_trace(trace: list[TraceStep], answer) -> str`, which produces `L{line}: a=1, b=[2]` lines plus a final line `Answer: {value}`.

- [ ] **Step 1: Write failing tests:**
  - `test_straight_line`: `"a = 2\nb = a * 3\n"` gives `final_vars == {"a": 2, "b": 6}`, `steps == 2`, `trace[1].changes == {"b": 6}`.
  - `test_loop_counts_iterations`: a `for i in range(3)` loop with one body statement gives `steps == 3`. The counting rule is one step per executed simple statement; loop headers and `if` tests are not counted.
  - `test_list_mutation_recorded`: `"x = [1]\nx.append(2)\n"` gives `trace[1].changes == {"x": [1, 2]}`.
  - `test_rejects_out_of_bounds_and_errors`: `"a = 999\na = a + 1\n"`, `"x=[0]*7\n"` and `"a = 1 // 0\n"` all return `ok is False` with a non-empty `error`.
  - `test_timeout`: an infinite loop source returns `ok is False` within 2 s.
  - `test_format_trace`: exact string for the straight-line case is `"L1: a=2\nL2: b=6\nAnswer: 6"` when the answer is `b`.
- [ ] **Step 2: Run** `pytest tests/data/test_execute.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Use `sys.settrace` line events inside a worker subprocess (`multiprocessing`, `spawn`) with restricted `__builtins__ = {"range": range, "len": len, "sum": sum}`. Snapshot locals after each line to compute changes. Enforce the bounds after every step.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(data): sandboxed executor with traces`.

### Task 3: Program generator, dataset build and Gate G0

**Files:**
- Create: `src/jepa_interp/data/generate.py`, `src/jepa_interp/data/build.py`
- Test: `tests/data/test_generate.py`, `tests/data/test_build.py`

**Interfaces:**
- Consumes: `execute`, `format_trace` (Task 2).
- Produces: `generate_program(rng: random.Random, level: str) -> Example | None`, where `Example(id: str, level: str, src: str, query: str, answer: int | list[int], answer_str: str, trace_str: str, steps: int, nhash: str)` (`answer_str = repr(answer)`). Also `normalized_hash(src: str) -> str` and the CLI `python -m jepa_interp.data.build --config configs/base.yaml`, which writes `data/{train,val_D1,...,test_D4}.jsonl` and `data/stats.json`.
- Level bounds (steps): D1 4–8, D2 9–16, D3 17–32, D4 33–64. Generation samples a program, executes it, and keeps it only if `ok` and `steps` fall in the level's band. The query is a variable that changed at least twice in the trace, so the answer isn't just a literal copied from the code.

- [ ] **Step 1: Write failing tests:**
  - `test_level_bands`: for each level, 200 generated examples all have steps within the band.
  - `test_reexecution_agrees`: for 200 examples, `execute(ex.src).final_vars[ex.query] == ex.answer`.
  - `test_query_changed_twice`: the query variable appears in ≥ 2 trace steps.
  - `test_normalized_hash_rename_invariant`: two programs that differ only in variable names and whitespace have equal `normalized_hash`.
  - `test_splits_disjoint_under_normalized_hash`: build with `configs/smoke.yaml`; no `nhash` appears in more than one split.
  - `test_trace_token_cap`: under the Qwen tokenizer, every D3 example's `trace_str` is ≤ 300 tokens. Examples over the cap are dropped at build time and counted in stats.
- [ ] **Step 2: Run tests.** Expected: FAIL.
- [ ] **Step 3: Implement the generator.** Draw identifiers from a pool of ≥ 40 realistic names, shuffled per program. Draw statement types by weighted choice (assign/arith 50%, list op 20%, if/else 15%, for-loop 15%). Rejection-sample to hit the level band; hitting D3 and D4 needs more and longer loops.
- [ ] **Step 4: Implement `build.py`.** Generate with a multiprocessing pool, dedupe by `nhash`, and assign splits so each `nhash` lands in only one. Write `stats.json` with counts, step histograms, answer-type mix and token-length percentiles per level.
- [ ] **Step 5: Run tests.** Expected: PASS. Then run the full build. Expected: the counts match the Global Constraints.
- [ ] **Step 6: Gate G0.** Re-execute 2,000 random examples across splits and confirm zero overlap. Append the G0 result to `runs/GATES.md`.
- [ ] **Step 7: Commit** `feat(data): generator, splits, G0`.

### Task 4: Backbone wrapper and prompt formats

**Files:**
- Create: `src/jepa_interp/models/backbone.py`, `src/jepa_interp/data/format.py`
- Test: `tests/models/test_backbone.py`, `tests/data/test_format.py`

**Interfaces:**
- Produces:
  - `load_backbone(cfg) -> tuple[PreTrainedModel, PreTrainedTokenizer]`: frozen, bf16, SDPA, eval mode.
  - `layer_features(model, input_ids, attention_mask, layer: int) -> Tensor[B, T, d]`: runs under no_grad and truncates the forward at `layer`, so later layers are not computed.
  - `add_lora(model, r: int, alpha: int) -> PeftModel`.
  - `count_trainable(module) -> int`.
  - `format.py`: `direct_prompt(ex) -> str`, `cot_target(ex) -> str` (= `trace_str`), `direct_target(ex) -> str` (= `"Answer: " + answer_str`), and `query_text(ex) -> str` (= `f"value of {ex.query}"`). The prompt template is fixed: `"### Program\n{src}\n### Question\nWhat is the final value of `{query}`?\n### Response\n"`.

- [ ] **Step 1: Write failing tests:**
  - `test_layer_features_shape`: the shape is `[B, T, hidden_size]` at `layer = l_x`.
  - `test_truncated_equals_full`: equals `output_hidden_states[l_x]` from a full forward pass within atol 1e-2 in bf16.
  - `test_lora_trainable_count`: r=16 gives a count > 0 and every base parameter has `requires_grad=False`.
  - `test_prompt_template_exact`: a golden string for one fixture example.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** For truncation, run the embedding layer and decoder layers `[0, layer)` manually, or register a forward hook that raises a sentinel after `layer`. Pick whichever works for the model's architecture class and document the choice in a docstring.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(models): backbone wrapper and formats`.

### Task 5: SFT trainer for the A0, A0+ and A1 baselines

**Files:**
- Create: `src/jepa_interp/train/sft.py`, `configs/a0_direct.yaml`, `configs/a0p_direct_pm.yaml`, `configs/a1_cot.yaml`
- Test: `tests/train/test_sft.py`

**Interfaces:**
- Consumes: `load_backbone`, `add_lora`, the `format.py` functions.
- Produces: CLI `python -m jepa_interp.train.sft --config configs/<arm>.yaml`, which writes `runs/<arm>/seed<k>/adapter/`, `train_log.jsonl` and `peak_mem.txt`. The loss is masked to the target tokens only.
- Config `arm: direct | cot`. A0+ sets `lora_r` to the rank computed in Task 9 Step 6; until then it holds the placeholder `lora_r: auto`, which raises a clear error.

- [ ] **Step 1: Write failing tests:**
  - `test_loss_mask_only_target`: in a collated batch, the labels are −100 on all prompt tokens.
  - `test_smoke_overfit`: with `configs/smoke.yaml` and 64 examples for 60 steps, the train loss falls below 50% of its initial value. Mark it `@pytest.mark.gpu`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Plain PyTorch loop, AdamW (lr 2e-4 for LoRA), cosine schedule with warmup ratio 0.03, gradient checkpointing, checkpoint every 15 minutes of wall-clock time, resume from the latest checkpoint.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Train** A0 and A1 (seed 0) with the configs at full data. Record `peak_mem.txt`; it must be ≤ 22GB.
- [ ] **Step 6: Commit** `feat(train): SFT baselines`.

### Task 6: Metrics, FLOPs, evaluation CLI and Gate G1

**Files:**
- Create: `src/jepa_interp/eval/metrics.py`, `src/jepa_interp/eval/flops.py`, `src/jepa_interp/eval/evaluate.py`
- Test: `tests/eval/test_metrics.py`, `tests/eval/test_flops.py`

**Interfaces:**
- Produces:
  - `parse_answer(text: str) -> int | list[int] | None` takes the text after the last `Answer:`, or the whole text when there is no marker, and runs `ast.literal_eval`.
  - `exact_match(pred_text: str, gold: int | list[int]) -> bool`.
  - `inference_flops(arm: str, n_params: int, prompt_len: int, gen_len: int, *, l_x_frac: float = 1.0, pred_params: int = 0, k: int = 0, m: int = 16) -> float`, where Direct/CoT = `2 * n_params * (prompt_len + gen_len)` and Latent = `2*n_params*l_x_frac*prompt_len + 2*pred_params*k*(m + prompt_len) + 2*n_params*(m + gen_len)`.
  - CLI `python -m jepa_interp.eval.evaluate --run runs/<arm>/seed<k> --split test_D3 [--k 8]` writes `results_<split>[_k<k>].jsonl` (per example: id, pred_text, correct, gen_tokens, flops) and `summary_<split>[_k<k>].json` (em, mean_gen_tokens, mean_flops, wall_s). Greedy decoding with batch size 64.

- [ ] **Step 1: Write failing tests:**
  - `test_em_value_equality_and_garbage`: `exact_match("Answer: [1,2]", [1, 2])` is True, `exact_match("[1, 2]", [1, 2])` is True, `exact_match("Answer: -0", 0)` is True, `exact_match("Answer: 12abc", 12)` is False, and `exact_match("", 3)` is False. None of these raise.
  - `test_cot_without_marker_parses_last_line`: `parse_answer("L1: a=3\n5") == 5`.
  - `test_flops_monotone`: CoT FLOPs exceed Direct FLOPs when `gen_len` is larger.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Evaluate** A0 and A1 on `test_D1`–`test_D4`.
- [ ] **Step 6: Gate G1.** Compute `A1 − A0` on D3 and check A1 ≥ 70%. Append to `runs/GATES.md`. If it fails, **stop and report to the human** with the numbers and a proposed band shift (e.g. D3 → 25–40 steps). Do not change the bands yourself.
- [ ] **Step 7: Commit** `feat(eval): metrics, flops, evaluate; G1`.

### Task 7: Target encoder

**Files:**
- Create: `src/jepa_interp/models/target.py`
- Test: `tests/models/test_target.py`

**Interfaces:**
- Consumes: `layer_features`.
- Produces: `TargetEncoder(model, tok, layer: int, mode: Literal["pool", "slots"], m: int = 16)` with `encode(answer_strs: list[str]) -> tuple[Tensor[B, m_eff, d], Tensor[B, m_eff] mask]`. `mode="pool"` gives `m_eff = 1` (masked mean over the answer tokens). `mode="slots"` gives `m_eff = m` (per-token states, right-padded, mask marks the real tokens; answers longer than m tokens are dropped at build time and counted). Always no_grad. Input is the answer string alone, with no prompt.

- [ ] **Step 1: Write failing tests:**
  - `test_pool_shape_and_mask`: `[B, 1, d]` with the mask all ones.
  - `test_slots_padding`: for answers of different lengths, the mask count equals the token count.
  - `test_deterministic`: encoding twice gives identical tensors.
  - `test_no_grad`: `requires_grad` is False on the output.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(models): target encoder T1/T2`.

### Task 8: Interpreter and Gate G2

**Files:**
- Create: `src/jepa_interp/models/interpreter.py`, `src/jepa_interp/train/interp.py`, `configs/g2_interp.yaml`
- Test: `tests/models/test_interpreter.py`

**Interfaces:**
- Consumes: `TargetEncoder`, `add_lora`, `exact_match`.
- Produces:
  - `Interpreter(model, tok, d: int, lora_r: int = 16)` with:
    - `proj`: Linear(d, d) → GELU → Linear(d, d)
    - `build_inputs(S: Tensor[B, m, d], S_mask) -> (inputs_embeds, attention_mask)`: soft tokens followed by the embedded fixed suffix `"\nAnswer:"`
    - `loss(S, S_mask, answer_strs) -> Tensor`
    - `generate(S, S_mask, max_new_tokens=24) -> list[str]`
  - CLI `python -m jepa_interp.train.interp --config configs/g2_interp.yaml --mode {pool,slots} --layer {l_y,l_y_alt}` trains on true targets from the train split and writes `runs/g2/<mode>_L<layer>/` with the interpreter weights and `summary_val.json` (EM on val D1–D3 pooled).

- [ ] **Step 1: Write failing tests:**
  - `test_interpreter_input_has_no_program_tokens`: for a batch, the input embedding sequence length equals `m + len(tok("\nAnswer:"))`, and `build_inputs` doesn't accept any argument that could carry program text (assert its signature parameters are exactly `S, S_mask`).
  - `test_overfit_tiny_autoencode`: on 32 answers for 200 steps, EM from true targets reaches 100%. Mark `@pytest.mark.gpu`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Gate G2.** Train `pool` and `slots` at `l_y` for 1 epoch. If neither reaches ≥ 98% val EM, retrain both at `l_y_alt`. Append every result to `runs/GATES.md` and record the **selected target config** (mode and layer) in `runs/SELECTED_TARGET.yaml`. If nothing passes, **stop and report to the human**.
- [ ] **Step 6: Commit** `feat(models): interpreter; G2`.

### Task 9: Looped predictor, latent trainer (A2) and the A0+ rank

**Files:**
- Create: `src/jepa_interp/models/predictor.py`, `src/jepa_interp/train/latent.py`, `configs/a2_latent.yaml`
- Test: `tests/models/test_predictor.py`, `tests/train/test_latent.py`

**Interfaces:**
- Consumes: `layer_features`, `TargetEncoder`, `Interpreter`, `runs/SELECTED_TARGET.yaml`.
- Produces:
  - `Predictor(d_ctx: int, d_pred: int = 512, n_heads: int = 8, m: int, d_out: int, prelude_layers: int = 2, core_layers: int = 2)` with `forward(ctx: Tensor[B, T, d_ctx], ctx_mask, k: int, return_all: bool = False) -> Tensor[B, m, d_out] | list[Tensor[B, m, d_out]]`. `return_all=True` returns the readout after each of the k iterations.
  - `jepa_loss(pred, target, mask) -> Tensor` per the Global Constraints.
  - CLI `python -m jepa_interp.train.latent --config configs/a2_latent.yaml`. Stage A trains the predictor only, with the interpreter frozen and loaded from G2. Stage B fine-tunes the interpreter on 50/50 true S_Y and detached Ŝ for 1 epoch. Writes `runs/a2_latent/seed<k>/` (predictor, interpreter, logs).
  - Context: `ctx = concat(proj_c(layer_features(prompt, l_x)), proj_q(embed_tokens(query_text)))`, with the frozen Qwen embedding table for the query.
- The core loop is the one algorithm the tests don't fully determine, so here it is:

```python
x = prelude(ctx)                         # self-attn over context, prelude_layers
s = slot_init.expand(B, m, d_pred)       # learned [m, d_pred]
outs = []
for _ in range(k):
    s = s + slot_init                    # input injection keeps iterations anchored
    for blk in core:                     # shared weights across iterations
        s = blk(s, x, ctx_mask)          # pre-LN: self-attn(s) -> cross-attn(s, x) -> MLP
    s = state_norm(s)                    # LayerNorm keeps K=16 stable
    outs.append(readout(s))              # Linear(d_pred, d_out)
return outs if return_all else outs[-1]
```

- [ ] **Step 1: Write failing tests:**
  - `test_predictor_shapes`: the output is `[B, m, d_out]`, and `return_all` gives a list of length k.
  - `test_predictor_finite_at_k16`: with random init and input, every output at k = 16 is finite and the state norm stays < 10× the k=1 norm.
  - `test_weights_shared_across_k`: the parameter count is independent of k.
  - `test_jepa_loss_zero_on_identity`: `jepa_loss(t, t, mask)` < 1e-5.
  - `test_latent_smoke_loss_decreases`: in smoke config, 100 steps lower the val jepa_loss by ≥ 30%. Mark `@pytest.mark.gpu`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Sample k ~ Uniform{1..8} per batch; AdamW lr 3e-4; batch 64; 3 epochs; checkpoint every 15 minutes.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Train** A2 seed 0 at full data.
- [ ] **Step 6: Compute the A0+ rank.** Use `count_trainable` on A2 (predictor + projections + interpreter LoRA + interpreter proj). Find the smallest LoRA rank whose trainable count is within ±10% of that, write it into `configs/a0p_direct_pm.yaml`, and train A0+ seed 0 with `train.sft`.
- [ ] **Step 7: Commit** `feat(latent): looped predictor, A2, A0+ rank`.

### Task 10: Latent evaluation, diagnostics, and Gates G3 and G4 (A2)

**Files:**
- Create: `src/jepa_interp/eval/diagnostics.py`
- Modify: `src/jepa_interp/eval/evaluate.py` (latent arm support with `--k`)
- Test: `tests/eval/test_diagnostics.py`

**Interfaces:**
- Consumes: Tasks 6–9.
- Produces:
  - `latent_nn_em(S_hat, S_hat_mask, candidates: list[str], target_enc) -> list[str]` returns, for each example, the candidate answer whose target embedding has the highest mean slot cosine.
  - `round_trip_cos(S_hat, mask, decoded: list[str], target_enc) -> Tensor[B]`.
  - The evaluate CLI on latent runs adds `latent_nn_em` and `round_trip_cos_mean` to the summary.

- [ ] **Step 1: Write failing tests:**
  - `test_nn_em_recovers_exact_targets`: with S_hat set to the true targets for 50 answers, NN picks the right candidate for all 50.
  - `test_round_trip_identity`: decoded strings equal the gold answers when S_hat is the true targets, giving cos > 0.99.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Evaluate** A2 on test D1–D4 at K ∈ {1, 2, 4, 8, 16}, and A0+ on D1–D4.
- [ ] **Step 6: Gates G3 and G4 for A2.** Append both to `runs/GATES.md`, along with the G5 faithfulness gap. If G4 passes, skip Task 11 and go to Task 12.
- [ ] **Step 7: Commit** `feat(eval): latent eval and diagnostics; G3/G4 (A2)`.

### Task 11: Step-supervised latent (A3), only if G4 failed for A2

**Files:**
- Modify: `src/jepa_interp/train/latent.py` (`--step_supervised`)
- Create: `configs/a3_latent_step.yaml`
- Test: `tests/train/test_latent_step.py`

**Interfaces:**
- Consumes: `Predictor(..., return_all=True)`, `TargetEncoder`.
- Produces: intermediate targets. For an example with trace lines `t_1..t_n` and sampled k, iteration j (1 ≤ j < k) targets the `TargetEncoder.encode` of the cumulative-state string after trace line `round(j * n / k)`, where the cumulative state is the current values of the variables changed so far, formatted like a trace line. Iteration k targets the final answer as in A2. Total loss = final loss + 0.5 × the mean over the intermediate losses.

- [ ] **Step 1: Write failing tests:**
  - `test_intermediate_target_indices`: for n = 10 and k = 4, the indices are `[2, 5, 8]` (Python's built-in `round`: 2.5 → 2, 7.5 → 8).
  - `test_final_target_unchanged`: the final target equals A2's.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Train** A3 seed 0, evaluate it as in Task 10, and re-run G4 with the best of A2/A3. If G4 still fails, run the A2+CE ablation: add `0.1 ×` the interpreter CE through non-detached Ŝ in Stage A, with a config flag `ce_through_latent: true`. Evaluate it and record the result. Do not run anything beyond that.
- [ ] **Step 6: Commit** `feat(latent): step-supervised A3`.

### Task 12: Report, final seeds and handoff

**Files:**
- Create: `src/jepa_interp/eval/report.py`
- Test: `tests/eval/test_report.py`

**Interfaces:**
- Consumes: every `summary_*.json`.
- Produces: CLI `python -m jepa_interp.eval.report`, which writes:
  - `runs/pareto_D3.png`: x = mean generated tokens (log scale), y = EM. One point per arm; the latent arms are drawn as a line over K.
  - `runs/results_table.md`: arm × level EM, tokens, FLOPs, wall-clock.
  - A regenerated gates summary at the top of `runs/GATES.md`, computed only from the summaries with the PRD thresholds.

- [ ] **Step 1: Write failing test** `test_gate_logic`. Feed synthetic summaries: A0 = 50, A1 = 80, A2_best = 66 → `gap_closed == 0.533` and G4 passes (tokens OK, monotone); with A2_best = 60, G4 fails.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Final seeds.** If G4 passed, train and evaluate seeds 1 and 2 for A0, A1 and the winning latent arm, then regenerate the report with means ± std.
- [ ] **Step 6: Commit** `feat(report): pareto, results, gates`, and hand `runs/GATES.md`, `runs/pareto_D3.png` and `runs/results_table.md` to the human.

---

## Self-review notes

- **PRD coverage:**
  - §4 data → Tasks 2–3
  - §6 arms → Tasks 5, 9, 11
  - §7 decisions → Global Constraints and Tasks 7–9
  - §8 metrics → Tasks 6, 10, 12
  - §9 gates → G0 in Task 3, G1 in Task 6, G2 in Task 8, G3/G4/G5 in Tasks 10–11, the summary in Task 12
  - §11 memory limit → Task 5 Step 5 and the Global Constraints
- **Name consistency:** `layer_features`, `TargetEncoder.encode`, `Interpreter.build_inputs(S, S_mask)`, `Predictor.forward(ctx, ctx_mask, k, return_all)`, `exact_match` and `inference_flops` are used with the same signatures everywhere.
- **Step counting** (difficulty, Task 2): one step per executed simple statement; loop headers and `if` tests are not counted. PRD §4's level bands use this rule.
