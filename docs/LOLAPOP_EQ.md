# Lolapop-EQ: retrofitting SmolLM2-135M into a recurrent-depth equilibrium LM

`lolapop-eq-smol` (52,270,764 parameters) is built from the Apache-2.0
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) by distillation, not
trained from scratch:

```
SmolLM2 embedding (49,152 x 576, tied)
  -> prelude: donor layers 0,1        [gated delta-rule mixer + SwiGLU] -> inject_norm = x
  -> core Φ: donor layers c, c+1, shared, iterated to a fixed point
        z <- f(z+y+x) twice;  y <- f(y+z);  f(h) = f_norm(Block_c+1(Block_c(h)))
        damped iteration u <- (1-a)u + aΦ(u), residual halting
  -> coda: donor layers 28,29         [gated delta-rule mixer + SwiGLU] -> final_norm -> tied head
```

Softmax attention is replaced by a gated delta rule (O(1) state, no RoPE), and FFN inputs
can be integer IF spikes. The model specification is
[`src/models/equilibrium.py`](../src/models/equilibrium.py). Current measurements and gate
status are in [STATUS.md](../STATUS.md). The previous 46.1M GLA/TinyStories model is in
[`legacy/`](../legacy/) and at tag `v0-gla-tinystories`.

## One entry point: the CLI pipeline

```bash
pip install -r requirements-gpu.txt
python -m src.data.dataset --source fineweb_edu --tokens 1.2B --output-dir data/fineweb_edu_1p2b   # CPU, ~10 min
bash scripts/run_l40s.sh
```

`run_l40s.sh` is resumable; each step is skipped once its output exists:

| Step | Command | Output |
|---|---|---|
| Preflight conversion, core (12,13) | `scripts/convert_smollm2.py` | `checkpoints/preflight_init.pt` |
| G1 FLA parity, G2 bf16 parity | `scripts/parity_fla_delta.py` | `reports/eq/parity.json` |
| Throughput probe, stage budgets | `scripts/throughput_probe.py` | `reports/eq/throughput.json`, `configs/l40s_6h.effective.yaml` |
| WP5 core sweep | `scripts/layer_sweep.py` | `reports/eq/layer_sweep.json` |
| Final conversion | `scripts/convert_smollm2.py --core C C+1` | `checkpoints/converted_init.pt`, `reports/eq/conversion.json` |
| Stage 1 attention transfer | `python -m src.training.distill --stage 1` | `checkpoints/l40s_6h/stage1/` |
| Stage 2 distillation + equilibrium | `... --stage 2` | `.../stage2/` |
| Stage 3 IF spikes | `... --stage 3` | `.../stage3/` |
| Audit G4–G9, export | `scripts/audit_eq.py` | `reports/eq/audit.json`, `checkpoints/export/` |

On CUDA the trainer uses compiled fused blocks and CUDA-graphed no-grad iterations
([`src/models/fused.py`](../src/models/fused.py)). Stage 2 measures 46.5k tokens/s on an L40S.

Every stage runs through the single trainer, [`src/training/distill.py`](../src/training/distill.py).
It checkpoints every 15 minutes and at the end of each stage, and `--resume auto`
continues an interrupted stage exactly. Metrics go to JSONL files in `<output_dir>/logs/`:
tokens/s, MFU, each loss term, the residual trace, n_solve, spike rates and GPU memory.

## Checkpoints, resuming and continued training

| What | Default |
|---|---|
| Rolling checkpoint `stage<k>/ckpt_<step>.pt` + `latest.json` pointer | every 15 min (`checkpoint_minutes`); optional `checkpoint_steps`; newest 3 kept |
| End-of-stage state `stage<k>/final.pt` | always |
| Upload to the Hub repo `leonidas123/lolapop-eq` | every 30 min (`hub.upload_every_minutes`) + each `final.pt`; logs too |

Each checkpoint is a full resume state (weights, optimizer, RNG, data cursor, LR schedule),
written atomically with fsync.

- **Resume:** `--resume auto`, the default, continues from the newest checkpoint that loads
  and has finite weights, skipping corrupt ones. If the local stage directory is empty, it
  downloads the newest state from the Hub.
- **Preemption:** SIGTERM or SIGINT saves a checkpoint, uploads it when the Hub is
  configured, and exits with code 75. Rerunning `scripts/run_l40s.sh` continues from there.
- **Crashes:** the script restarts a crashed stage up to `MAX_RESTARTS`=5 times.
- **Non-finite steps:** they're skipped. After 3 in a row, the weights roll back to the last
  valid checkpoint and the bad batches are not replayed.

Continued training past a finished stage:

```bash
python -m src.training.distill --config configs/l40s_6h.effective.yaml --stage 3 --extend 200M
```

This continues from `final.pt`, keeps the old one as `final_<tokens>.pt`, and re-warms the
LR to 0.3× the stage peak (`extend_lr_ratio`) before a cosine decay over the extension.

Hub uploads need a write token: `export HF_TOKEN=...` in the shell that runs the pipeline.
`python -m src.training.hub --config configs/l40s_6h.yaml --check` verifies access, and
`run_l40s.sh` runs that check first. To train without uploads, set `hub.enabled: false` or
`LOLAPOP_NO_HUB=1`.

## Inference (CPU by default)

```bash
python infer.py generate --checkpoint checkpoints/l40s_6h/stage3/final.pt --prompt "Photosynthesis is"
python infer.py verify   --checkpoint checkpoints/l40s_6h/stage3/final.pt     # gate G9
```

Prompts are prefilled in chunks using the parallel fixed-point solve; each new token is one
read-iterate-commit step. The recurrent state is 10 delta-rule matrices per sequence
(2 prelude, 3 slots × 2 core, 2 coda): 1,474,560 bytes (1.41 MiB) at the donor shape, independent of
sequence length and iteration count. Legacy checkpoints are refused by name.

## Tests

```bash
python -m pytest src/tests -q            # 48 tests; CUDA-only checks skip without a GPU
python -m pytest legacy/src/tests -q     # frozen legacy suite
```

## License

Apache-2.0 ([LICENSE](../LICENSE)). Converted weights are a derivative of SmolLM2; see
[NOTICE](../NOTICE). FineWeb-Edu is ODC-By 1.0. Packed `.bin` data is never committed.
