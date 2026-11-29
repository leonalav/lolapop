# Current status — 2026-11-28

**Inference accepted; old checkpoints rejected.** Inference features are frozen.
The model has 46,144,000 parameters and fp32 weights/states. No INT8 inference
path exists. The old audit remains [historical measured evidence](reports/inference_audit.md).

The primary training artifact is now the self-contained `notebook.ipynb`.
It embeds all 27 required source/config files, installs dependencies and prepares
the corpus automatically; no repository or ZIP upload is required. It writes and
runs the canonical `src/training/train.py`, keeping one training implementation.
The packed pipeline preserves EOS and masks only missing tail labels with -100.
Default data is 100,000 unique train stories, 2,000 seeded official validation
stories, and a fixed 2,000-story train probe with content hashes/revision.
Validation reports token-weighted K1/K4 CE every 100 updates. Checkpoints save
config/provenance and resume state every 50 updates and whenever validation
improves. Warmup performs backprop and optimizer updates.

The FLA CUDA adapter uses logsigmoid(-k), scale 1, and fp32 recurrent state.
It is implemented, but this machine has PyTorch 2.10 CPU only. GPU numerical
parity, GPU throughput, retraining, EOS stopping and the new model's
train/validation gap remain unmeasured here. The user will run the GPU notebook.
The old checkpoint-900 weights are no longer in the workspace and must be
supplied to execute its direct GPU/CPU comparison.

Local verification and real corpus counts are recorded in
[the training preparation report](reports/training_preparation.md).
The notebook requires backend parity before training, then an audit of >=500
held-out stories capped at 512 tokens, K1/2/3/4, gap <0.3 nats and EOS completion.
No new checkpoint is accepted until these measured gates pass.

The standalone notebook passes three dedicated tests, including extraction into
an empty directory followed by real CPU smoke training, validation and strict
checkpoint reload. GPU execution remains for the user's CUDA runtime.

See [training instructions](docs/training.md), [notebook](notebook.ipynb), and
[the single trainer](src/training/train.py). Older implementation/review documents
are retained as historical notes and do not define the current workflow.
