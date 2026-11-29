# Training repair and generalization checks

The user's training directive is the accepted specification. Inference features
are frozen. Work stays in the shared checkout to retain the accepted uncommitted
engine and checkpoint audit.

## Interfaces and ownership

1. `src/data/dataset.py` owns one packed uint16 pipeline. `prepare_tinystories`
   writes `manifest.json` with `splits.train`, `splits.validation`, and
   `splits.train_probe`: each has `bin`, `tokens`, `stories`, `sha256`; manifest
   has `data_hash`, `seed`, `eos_token_id`, tokenizer/source/revision provenance.
   Default at least 100,000 train stories and 2,000 validation stories, with a
   fixed seed and exact-text train/validation overlap removal. Each document
   appends EOS. No EOS ID is ignored as padding. Packed `BinaryDataset(path,
   seq_len)` returns `(input_ids, labels)` int64 tensors of length seq_len;
   only tail padding labels use -100. Segments share their boundary context so
   every real next-token target is scored once. Keep validation JSONL for the
   later document-level audit. A small fixed training probe measures the gap.
2. `src/training/train.py` is the sole train entry point. A TrainConfig records
   dimensions, IF k, heads, seed, data hash, schedule, depth, kernel and precision.
   It accepts the data manifest; validates fixed K=1/4 every 100 steps; saves
   every 50 steps and best-by-validation CE, independently per K; logs
   token-weighted CE and training-probe gap. LR cosine uses actual max_steps;
   warmup does backprop. Training never silently falls back to a Python GPU
   recurrence if the requested chunk kernel is missing. CPU smoke runs are
   explicitly small, and never constitute a generalizing checkpoint.
3. `src/models/training_gla.py` owns a differentiable reference and optional
   FLA chunk adapter. CUDA uses `[B,T,H,D]`, `g=logsigmoid(-k)`, `scale=1.0`,
   initial fp32 state and optional final state, matching the existing unscaled
   recurrent equation. CPU behavior and inference engine stay frozen.
4. `scripts/compare_training_backends.py` compares checkpoint CE on identical
   next-token data: GPU reference versus CPU engine (0.05 nats), FLA versus CPU
   scan (0.02 nats), fixed K1/4. It writes a hardware/backend/result record;
   missing CUDA is reported as unavailable, never passing.
5. `scripts/audit_training.py` scores at least 500 fixed held-out stories up to
   512 tokens, K sweep including 1 and 4, candidate training probe CE, EOS
   completion frequency and the requested <0.3-nat gap gate. It records whether
   shallow K outperforms K4. Numerical and statistical gate failures stay visible.
6. README, STATUS, quick-start and notebook describe this single training path.
   The notebook launches the CLI and backend checks instead of defining a
   second trainer. Historical claims in other docs are labeled historical.

## Execution and verification

- Write and observe failing tests for packing, EOS target preservation,
  deterministic validation/provenance, uneven-batch token weighting, LR horizon,
  checkpoint best/config/resume, chunk recurrence output/state/gradients, and
  audit gates before implementing each behavior.
- Independent data and trainer changes can be implemented in parallel using the
  interfaces above; root handles model adapter, comparison/audit tools and docs.
- Run a tiny local end-to-end data/train/validate/save/reload smoke test, all
  CPU tests and accepted inference regressions. Optional CUDA tests skip with
  an explicit reason on this CPU-only host.
- Download and prepare the real 100k/2k corpus if local dependencies and network
  permit; do not substitute the earlier eight-story sample as real training.
- Retrain and run GPU parity only on an actual reachable GPU. This host reports
  torch 2.10.0+cpu, no CUDA; the colab-a100 SSH alias does not resolve. The GPU
  connection question is pending while implementation continues.

Success is a measured new generalizing checkpoint, not simply code passing.
Do not manufacture throughput, GPU agreement, EOS stopping, or a passed
generalization gate when no GPU run has completed.
