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
7. **End slot in T2 targets.** The loss covers valid slots only and Qwen is causal, so 1, 17 and 173 share the same first
   slot and a prediction would not say where the answer stops. T2 therefore has one more valid slot, the state of an
   end-of-text token (none for a full 16-token answer). At test time the interpreter gets all 16 slots and no length.
8. **The interpreter layer-normalizes its input state.** The JEPA loss ignores scale, so the scale of a prediction is
   arbitrary and would differ from that of the true targets the interpreter is trained on.
9. **Predictor size** is 16.3M parameters with the PLAN's dimensions (the PRD says about 20M).
10. **The latent arm and K for G4 and G5 are chosen on val_D3** and then scored once on test_D3 (fixed before any latent
    run). The PRD says "best of A2/A3", and picking K on the test split is not allowed. "EM doesn't decrease from K=1 to
    K=8" is read strictly: at K = 1, 2, 4, 8 no score may be more than 1.5 points below an earlier one.
