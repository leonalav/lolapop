# Deviations from the PRD and PLAN

Recorded when made, with what was known at the time. Gate thresholds are never changed.

1. **D4 is exempt from the 300-token trace cap** (2026-12-20, before any model was trained). Qwen writes numbers one
   digit per token, so 96% of 33-64 step programs have longer traces. Applying the cap would leave only those of about
   34 steps (46 without it). D4 is test-only and used by no gate. D1-D3 keep the cap, which drops 8% of D3.
   A1 is also evaluated on D4 with a 320-token limit by default, which cuts most D4 traces; see the results table.
2. **The PRD's worked example is wrong.** The program in section 4 gives `total = 19`, not 15. A test pins 19.
3. **matmul measured 61.5 TFLOPS**, under the PLAN's expected 70. The card is at its 72 W limit; the earlier L4
   config in this repo measured about 55. Time estimates should be read with that in mind.
4. **Layout.** The package is `src/jepa_interp/` in the existing Lolapop repo, next to the Lolapop-EQ modules, and the
   data is in `data/programs/`.
5. **Loop variables appear in traces** with the first statement executed after the loop header sets them.
6. **Training time is above the plan.** The plan assumed 45 TFLOPS. Plain Transformers + PEFT trained A1 at 2,330 tokens/s
   on this L4 because most GPU time went to small elementwise kernels limited by memory bandwidth. `train/fused.py` runs
   the same computation (tested against it, checkpointing on) at 4,560 tokens/s. Two epochs are still about 1.8 h for A0
   and 3.6 h for A1, against 0.7 h and 1.4 h planned.
