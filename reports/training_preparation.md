# Training preparation — 2026-11-29

Inference features remain frozen. The old checkpoints remain rejected. The
training/data repairs are implemented and verified locally; the user will run
the [GPU notebook](../notebook.ipynb). No new generalizing checkpoint is claimed.

## Prepared real data

The actual public TinyStories corpus was downloaded and packed locally:

| Split | Unique stories | Tokens including EOS |
|---|---:|---:|
| Training | 100,000 | 21,937,723 |
| Fixed validation | 2,000 | 435,791 |
| Fixed candidate training probe | 2,000 | 440,151 |

Seed: **42**. Source: `roneneldan/TinyStories`, immutable revision
`f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`.
Canonical data hash:
`f66e9e4c50a3f82e8c347fb58d9dbafe26f27c7b3a4775b11531a8616d82def7`.

Every story contributes an EOS separator/target. All official validation text is
excluded from training; exact duplicate texts are removed. Validation/probe
selection is seeded. Only missing labels in the last packed window use -100.
All 100,000 training EOS positions remain available as next-token targets.

The manifest verifies binary **and audit JSONL** checksums. Both JSONL files were
independently tokenized again, including EOS; their token hashes exactly matched
the corresponding packed binaries. Recorded EOS counts exactly match story
counts in each split. See [the manifest](training_data_manifest.json) and
[the verification records](training_data_verification.json).

Review caught two preparation issues and they were fixed: audit JSONL sources
now participate in the provenance hash, and staging publishes fresh files with
the destination directory's inherited permissions. The real prepared files are
readable by normal local verification and are included in the portable bundle.

## Code and verification

- One training entry point: `src/training/train.py`; the rewritten notebook calls
  it instead of defining another trainer. README, quick-start and STATUS reflect
  46,144,000 parameters, real warmup backprop and the absent INT8 path.
- Fixed token-weighted validation/probe scores at K1/K4 every 100 updates;
  checkpoints every 50 updates and best per depth/overall, selected by validation.
- New checkpoints include IF divisor, heads, seed, data hash, schedule, kernel,
  precision, optimizer/RNG state and exact data/shuffle position for resume.
- Tiled checkpointed tied-head CE avoids retaining B*T*V logits for backward.
- CUDA training uses optional FLA 0.6 `chunk_gla`, `[B,T,H,D]`,
  `g=logsigmoid(-k)`, `scale=1.0`, fp32 recurrent state and gate gradients.
  Missing CUDA/FLA fails explicitly. CPU inference features remain unchanged.
- Actual CUDA/FLA output/state/gradient tests are provided. End-to-end numerical
  gates compare CE against CPU: <=0.05 nats for the plain GPU model path and
  <=0.02 for FLA, at K1/K4. PyTorch TF32 settings are explicitly disabled in each
  training/comparison process; Triton controls its own arithmetic and is assessed
  through the actual CE gate.
- The new checkpoint audit requires >=500 held-out stories at a 512-token cap,
  includes a K1/2/3/4 sweep, checks the <0.3-nat gap and greedy EOS completion,
  and identifies when K4 does not improve on shallow K1.

Fresh full CPU test run:

```text
python -m pytest src/tests -q --basetemp .pytest-tmp-handoff
73 passed, 2 skipped, 2 warnings in 62.35s
```

The skips are the actual CUDA kernel test and the optional checkpoint-900
regression: CUDA is unavailable and the old checkpoint weights are no longer in
the workspace. Warnings are the existing PyTorch TorchScript deprecation under
Python 3.14. The notebook passes nbformat schema validation; all code cells
compile, have no stale outputs, and define no duplicate training loop.

A three-update CPU smoke run used four actual TinyStories in a tiny model, with
validation after every update and gradient accumulation. It saved checkpoints,
selected by validation, and reloaded through the accepted strict inference loader.
This is tooling verification, **not model acceptance**. The separate smoke audit
correctly failed acceptance for insufficient held-out stories and missing EOS
completion, despite a small measured gap. See [smoke details](training_smoke.json)
and [the failed smoke audit](training_smoke_audit.json).

## Remaining GPU work

The local runtime is PyTorch 2.10.0 CPU only. The direct GPU/CPU report therefore
records `unavailable`, `passed: false`; see [the record](training_gpu_parity.json).
FLA source/interface inspection is not a substitute for GPU execution. Retraining,
GPU throughput, kernel CE parity, scaled new-checkpoint audit and EOS stopping
are still unmeasured. No new checkpoint passes the user's generalization gates yet.

Use the portable `artifacts/gpu_training_bundle.zip`, extract it into `/content`,
and open `lolapop/notebook.ipynb`. It contains the current source and prepared
100k/2k corpus, so it does not rely on uncommitted edits being present in an old
GitHub clone. Supply `model_900.pt` at
`lolapop/src/models/lolapop_checkpoints/model_900.pt` for the requested direct
comparison. The notebook stops if that old checkpoint is missing or parity fails.

After retraining, acceptance requires the recorded scaled audit to pass. If K4
does not beat K1 on validation, the notebook provides a fresh shallow-run command
and strips any resume/initialization arguments from that command.

[Detailed training commands](../docs/training.md).
