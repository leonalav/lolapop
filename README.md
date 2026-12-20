# Lolapop: a latent world model with a language interpreter

Can a model reason silently in a learned latent space and use words only to report the conclusion? This repo tests that
on one NVIDIA L4, on a task where writing out the reasoning should clearly help: predicting the final value of a
variable in a short Python program.

```
program + query -> frozen Qwen3.5-0.8B, layer 18 -> predictor: 16 state slots, a shared core looped K times
                                                         | trained to match the answer's embedding (layer 12)
                                                         v
                             answer text <- interpreter: Qwen + LoRA, reads only the predicted state
```

| Arm | What it does | What it writes |
|---|---|---|
| A0 | answers directly | the answer |
| A0+ | A0 with as many trainable parameters as A2 | the answer |
| A1 | writes the execution trace first (chain of thought) | trace + answer |
| A2 | iterates the latent state K times, trained on the final answer only | the answer |
| A3 | A2 with step-by-step latent targets; only run if A2 fails gate G4 | the answer |

- [docs/PRD.md](docs/PRD.md): the question, the arms and the go / no-go gates
- [docs/PLAN.md](docs/PLAN.md) and [docs/INSTRUCTIONS.md](docs/INSTRUCTIONS.md): how it is built and run
- [docs/DEVIATIONS.md](docs/DEVIATIONS.md): where the implementation differs from them, and why

## Run it

```bash
pip install -r requirements-gpu.txt && pip install -e .     # into an environment that already has CUDA PyTorch
python scripts/env_check.py --config configs/base.yaml
python -m jepa_interp.data.build --config configs/base.yaml                                # data and gate G0

python -m jepa_interp.train.sft --config configs/a0_direct.yaml                            # A0; a1_cot.yaml for A1
python -m jepa_interp.eval.evaluate --run runs/a0_direct/seed0 --split val_D3 test_D3

python -m jepa_interp.train.interp --config configs/g2_interp.yaml --mode slots --layer l_y       # gate G2
python -m jepa_interp.train.latent --config configs/a2_latent.yaml                         # A2
python -m jepa_interp.eval.evaluate --run runs/a2_latent/seed0 --split val_D3 test_D3 --k 1 2 4 8 16

python -m jepa_interp.eval.report                                                          # plot, table, gates
python -m pytest tests -m "not gpu"                                                        # drop -m on a GPU machine
```

Every trainer resumes from its last checkpoint when rerun. Results go to `runs/`, which git ignores.

## What the earlier Lolapop work contributes

This repo used to retrofit small language models into recurrent-depth ones. That code still works and is described in
[docs/LOLAPOP_EQ.md](docs/LOLAPOP_EQ.md), with its measurements in [STATUS.md](STATUS.md). Three of its results shaped this study:

- **Where the features come from.** The attention-layer scan (`reports/qwen35/recall_layers.jsonl`) found that layers 3, 7,
  11 and 15 carry in-context lookup and that replacing 19 or 23 costs none. Features after layer 18 include all four.
- **Why the K sweep matters.** Looping layers 12-15 gained nothing (4 passes tied with 1). The likely cause was that
  every pass count was trained towards the same one-pass output. A2 also trains every K towards one target, so
  accuracy that stays flat in K is a real risk; A3's step targets are the planned answer.
- **How to train quickly on an L4.** Compiling pure functions around the FLA kernel, as `src/models/hybrid.py` does,
  doubled LoRA training speed (`src/jepa_interp/train/fused.py`).

## License

Apache-2.0 ([LICENSE](LICENSE)). See [NOTICE](NOTICE) for the donor models.
