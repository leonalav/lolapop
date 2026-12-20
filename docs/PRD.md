# PRD: JEPA World Model with a Language Interpreter (feasibility study)

**Owner:** Leon · **Status:** Draft v1 · **Date:** 2026-12-20
**Hardware for this phase:** 1× NVIDIA L4 (24GB)
**Companion docs:** `docs/PLAN.md` (task-by-task build plan), `docs/INSTRUCTIONS.md` (rules for whoever builds it)

---

## 1. Thesis

A model that **reasons silently in a learned latent space** and **only writes words to report its conclusions** can match chain-of-thought (CoT) accuracy while generating a small fraction of CoT's tokens.

Architecture in one line: a JEPA-style **world model** builds and iterates a latent state, and an existing text model acts as the **interpreter** that turns that state into text. Language is the output layer. It isn't where the thinking happens.

This phase answers one question as cheaply as possible:

> On a task where CoT clearly beats answering directly, does silent latent iteration close most of that gap while emitting only answer tokens?

If yes, we scale. If no, we stop or change the design before spending real money.

## 2. Why this is worth testing (first principles)

- **Token-level losses waste capacity on surface variation.** Next-token training has to model *every* valid wording of an answer. Predicting in embedding space only has to model the meaning.
- **CoT is serial computation that has to be written down.** A reasoning model buys extra depth by emitting tokens. Each one costs a full decode step, and every step adds a chance for a sampling error to feed back into the reasoning.
- **Latent iteration buys the same serial depth without decoding.** Looping a shared block K times adds computation (similar to recurrent-depth models) without emitting anything.
- **Code execution has a real "world" underneath the text.** A program's behavior (its variable states) is exact, cheap to compute, and unambiguous. That gives us ground truth for the latent state, which most language tasks don't have.

## 3. Prior art (what we build on, and how we differ)

| Work | What it does | Our difference |
|---|---|---|
| VL-JEPA (Meta FAIR, ICLR 2026, arXiv 2512.10942) | Predicts text *embeddings* from vision; a light decoder reads them out only when needed | Text/code-only input; adds latent **iteration** (K steps) and measures it against CoT |
| JEPA-Reasoner (arXiv 2512.19171) | Reasons in JEPA latent space, with a separate "Talker" producing text | We use a frozen pretrained LM as encoder, target encoder and interpreter, with tight CoT/direct baselines on one shared backbone |
| Coconut (arXiv 2412.06769) | Feeds the hidden state back as the next input ("continuous thought") | Our iteration happens in a separate predictor, trained with an embedding-space loss, not token cross-entropy |
| Recurrent-depth LMs (e.g. arXiv 2502.05171) | Loop a shared block to scale test-time compute | We borrow the loop and put it inside a JEPA predictor |
| CRUXEval (arXiv 2401.03065) | Benchmark for predicting program outputs | Similar task framing; we generate synthetic programs so we have unlimited data and exact traces |

## 4. Task definition

**Input:** a short, synthetic, deterministic Python program plus a query naming one variable.
**Output:** that variable's final value after execution, e.g. `17` or `[3, 1, 4]`.

```python
# example (difficulty D2)
total = 3
items = [4, 1]
for i in range(3):
    total = total * 2 - i
    items.append(total % 7)
if total > 10:
    total = total - items[1]
```
Query: `total` → Answer: `15`

**Why this task:**
- Exact-match grading, with no judge model needed.
- Difficulty is a dial: the number of *executed steps*.
- Ground-truth execution traces give a perfect CoT baseline and intermediate targets for the latent model.
- Short answers keep the interpreter's job about decoding, not composing text.

**Difficulty levels** (by executed statements, counting loop iterations):

| Level | Executed steps | Use |
|---|---|---|
| D1 | 4–8 | train / test |
| D2 | 9–16 | train / test |
| D3 | 17–32 | train / test (**the thesis is decided here**) |
| D4 | 33–64 | test only: out-of-distribution length generalization |

## 5. System overview

```
                         ┌──────────────────────── frozen Qwen (one copy, shared) ───────────────────────┐
 program + query ──────► │ x-encoder: hidden states at layer L_x            target encoder: layer L_y    │
                         └──────────────┬─────────────────────────────────────────────▲──────────────────┘
                                        │ code features C                              │ (training only)
                                        ▼                                              │ answer text
                           ┌──────────────────────────┐                                │
 query tokens ───────────► │ Predictor P (trainable)  │  S_0 → S_1 → … → S_K           │
                           │ m state slots, shared    │  (silent iteration)            │
                           │ core block looped K×     │                                │
                           └────────────┬─────────────┘                                │
                                        │ Ŝ  (m × d_qwen)                               │
                                        ├──── L_jepa(Ŝ, S_Y) ◄──────── S_Y ─────────────┘
                                        ▼
                           ┌──────────────────────────┐
                           │ Interpreter: frozen Qwen │  input = [proj(Ŝ) as m soft tokens] + "Answer:"
                           │ + LoRA (r=16)            │  NEVER sees the program text
                           └────────────┬─────────────┘
                                        ▼
                                  answer text
```

**Hard invariant:** the interpreter's input contains only the soft tokens plus a fixed suffix. Everything it knows about the program has to come through the latent state. If the program leaks in, the experiment measures nothing.

## 6. Experimental arms

All arms use the **same base LM, same data, same tokenizer, same LoRA recipe** unless noted.

| Arm | What it is | Tokens generated per answer |
|---|---|---|
| **A0 Direct** | Qwen + LoRA r=16: program + query → answer | answer only (~3–10) |
| **A0+ Direct, param-matched** | Same as A0, with LoRA rank raised so trainable params ≈ A2's | answer only |
| **A1 CoT** | Qwen + LoRA r=16: program + query → execution trace → answer | trace + answer (~50–300) |
| **A2 Latent (final-only)** | JEPA predictor looped K steps, trained only against the final-answer embedding | answer only |
| **A3 Latent (step-supervised)** | A2, plus intermediate states S_k trained to predict embeddings of execution-trace prefixes | answer only |

A2 and A3 train once with **K sampled uniformly from {1,…,8}**, then are evaluated at **K ∈ {1, 2, 4, 8, 16}**. K = 16 tests whether more thinking than seen in training still helps.

## 7. Key design decisions (with trade-offs)

| Decision | Choice | Why | Trade-off / revisit when |
|---|---|---|---|
| Backbone | Qwen3.5-0.8B (confirm exact HF id); fallback Qwen3-0.6B | Already in Leon's stack (UROP); small enough for an L4 | A 0.8B model may be too weak at code execution. Revisit at scale |
| Fine-tuning | LoRA for every arm | Fits 24GB with margin; same recipe across arms keeps it fair | Full fine-tuning could raise every arm's ceiling; do it at scale |
| Target encoder | **Frozen** Qwen, layer L_y | A frozen target can't collapse, so no EMA or VICReg machinery is needed | The target space is fixed, not learned. Revisit with a learned target plus SIGReg at scale |
| Target shape | Two candidates, chosen by Gate G2: **T1 pooled** (1 vector) and **T2 slots** (m = 16 per-token vectors) | Pooled is the "true" abstract JEPA target but may lose exact digits; slots keep them | If only T2 passes, the claim narrows from "abstract semantics" to "non-autoregressive embedding prediction". Report it honestly |
| Predictor | ~20M params: 2-layer prelude over context, 2-layer shared core (self-attn over slots + cross-attn to context + MLP) looped K times, LayerNorm on state | Small enough to train quickly; the loop gives serial depth | Capacity ceiling. Scale first if the slope over K is positive but small |
| Loss | `(1 − cos) + 0.1 · MSE(LN(Ŝ), LN(S_Y))` per slot | Cosine handles direction, MSE handles scale | — |
| Interpreter training | Stage 1 on true S_Y (pure autoencoding); Stage 2 on 50/50 true S_Y and detached Ŝ | Separates "can the target space be decoded?" from "is the prediction good?" | No gradient flows from the decoder into the predictor (pure JEPA). Add CE through Ŝ only as a fallback ablation |
| Attention kernels | PyTorch SDPA | Works on Ada (L4) without extra installs | — |

## 8. Metrics

**Primary**
1. **Exact-match accuracy (EM)** per difficulty level. Parse both sides with `ast.literal_eval` and compare values, so formatting like `[1,2]` vs `[1, 2]` can't affect the score.
2. **Generated tokens per answer**, from the model's actual output.
3. **The Pareto plot:** EM on D3 vs mean generated tokens, one point per arm and per K. *This plot is the deliverable.*

**Secondary**
4. **Inference FLOPs per example** (analytic formula, `eval/flops.py`). It's fairer than wall-clock time.
5. **Wall-clock time on the L4** for reference only. L4 decoding is bandwidth-bound at 300 GB/s, which makes CoT look extra slow.
6. **Round-trip consistency:** `cos(T(interpreter(Ŝ)), Ŝ)`.
7. **Interpreter faithfulness:** compare *decoded* EM against *latent* EM. Latent EM picks the candidate answer whose target embedding is nearest to Ŝ, among all distinct answers in the test set. A big gap means the interpreter, not the world model, is the bottleneck.
8. **OOD length (D4)** EM for all arms.

## 9. Go / no-go gates

These run in order. Each gate's result goes into `runs/GATES.md`. **Thresholds are fixed now and must not be tuned after seeing results.**

| Gate | Test | Pass | If it fails |
|---|---|---|---|
| **G0 Data** | Generator correctness, split hygiene | 100% of a 2,000-program re-execution audit agrees; zero normalized-hash overlap between splits | Fix the generator |
| **G1 Headroom** | A1 vs A0 on D3 test | A1 − A0 ≥ **15 EM points** and A1 ≥ **70%** | Gap < 15 → task too easy, raise difficulty. A1 < 70% → task too hard, lower difficulty |
| **G2 Decodability** | Interpreter EM from **true** S_Y, T1 and T2 | Best target ≥ **98%** EM | Try L_y at 3/4 depth. If that also fails, the target space is lossy and we stop to redesign |
| **G3 Sanity** | A2 at K=1 vs A0 on D1 | Within **±5 EM points** | Debug the pipeline before going on |
| **G4 Thesis** | Best of A2/A3 on D3 | Closes ≥ **50%** of the A0→A1 gap, emits ≤ **1.1×** A0's tokens, and EM doesn't decrease from K=1 to K=8 (±1.5 pt noise) | Try the A3 variant if not already done, then the A2+CE ablation. If both are < 25% of the gap, **the thesis fails at this scale**: write up the negative result |
| **G5 Faithfulness** (reported, not a gate) | Latent EM − decoded EM | ≤ 3 points | If larger, the interpreter is the bottleneck and gets the next round of work |

**Strong success:** G4 closes ≥ 80% of the gap.

## 10. Data spec

- **Generator:** a Python subset.
  - Integer variables named from a pool of realistic identifiers (`total`, `count`, `acc`, `x`, …).
  - Operations: `+ - * // %` with constants in [−9, 9].
  - Lists of ≤ 6 ints with `append`, indexing, `len` and `sum`.
  - `if/else`, and `for i in range(n)` with n ≤ 6. No `while` and no recursion.
- **Value bounds:** every intermediate int must stay in [−999, 999], and lists must hold ≤ 6 elements. Programs that break a bound are rejected and resampled.
- **Execution:** a sandboxed `exec` in a subprocess pool, with a 1-second timeout and only `range`, `len` and `sum` exposed.
- **Trace format (CoT target):** one line per executed statement, `L{line}: {var}={value}`, listing only the variables that changed, then `Answer: {value}`. Capped at 300 tokens. Examples over the cap, or whose answer is longer than m = 16 tokens, are dropped at build time and counted in `stats.json`.
- **Sizes:** train 120k (40k each for D1–D3), val 1k per level for D1–D3, test 3k per level for D1–D4.
- **Dedupe:** by a normalized hash (variables alpha-renamed, whitespace stripped). Splits are disjoint under that hash.

## 11. Compute budget (L4)

L4: 24GB, 300 GB/s, 121 TFLOPS dense BF16 (242 with sparsity). Planning assumes **~45 TFLOPS effective** in training.

| Job | Rough FLOPs | L4 time |
|---|---|---|
| A0 Direct, 2 epochs | ~1.0e17 | ~40 min |
| A0+ param-matched, 2 epochs | ~1.0e17 | ~40 min |
| A1 CoT, 2 epochs | ~2.2e17 | ~1.4 h |
| G2 interpreter pretrain (T1 + T2) | ~2e16 | ~15 min |
| A2 Latent, 3 epochs | ~1.7e17 | ~1.3 h |
| A3 Latent step-supervised, 3 epochs | ~2.5e17 | ~1.8 h |
| Evaluation, all arms and K values | — | ~30 min |
| **One seed, all arms** | | **~7–8 L4-hours** |
| Seeds 1 and 2 for the G4 finalists | | +4–5 h |

**Memory:** frozen 0.8B in bf16 is ~1.6GB. LoRA plus activations at sequence length 512 with gradient checkpointing stays well under 24GB. No arm needs a full fine-tune.

## 12. Non-goals, anti-goals, risks

**Non-goals (this phase):** real-world repository code; natural-language reasoning; multi-GPU training; beating any external benchmark leaderboard.

**Anti-goals (the experiment fails if any of these happen, even when the numbers look good):**
- The interpreter can see the program, so information bypasses the latent.
- Programs overlap between train and test after renaming.
- Thresholds or difficulty get changed *after* looking at G4 results.
- The latent arms get more trainable parameters than baselines without the A0+ control.

**Top risks**

| Risk | Signal | Mitigation |
|---|---|---|
| The target space loses exact values | G2 fails on T1 | T2 slots; a deeper L_y |
| The loop doesn't learn serial computation from the final loss alone | EM flat in K | A3 step supervision, the latent analogue of CoT |
| The 0.8B model can't do this even with CoT | A1 < 70% on D3 | Lower the difficulty band; the comparison is what matters, not absolute EM |
| The model learns shortcuts in the predictor | High EM on D1–D3, collapse on D4 | D4 OOD report; randomized identifiers |
| Qwen3.5 checkpoint or kernel problems on the L4 | Load or forward errors in Task 1 | Fall back to Qwen3-0.6B |

## 13. What happens after

- **G4 passes:** go to scale. Use real code with execution traces, a 1–3B interpreter, a learned target encoder with anti-collapse regularization, and an 80GB NVLink node.
- **G4 fails:** publish the negative result with the Pareto plot and diagnostics. That is still a clean finding.

**Revisit at scale:** the frozen target encoder, LoRA instead of a full fine-tune, synthetic-only data, the fixed m = 16 slots, and single-GPU assumptions.
