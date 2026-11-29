# CPU inference and checkpoint audit

The requested design uses the existing fp32 model and training fake quantization.
Sequence state contains two prelude GLA matrices and three core matrices for each
tick, with no token history. Full-depth prefill runs bounded chunks with explicit
initial/final state; only the last hidden position reaches the vocabulary head.
Decode consumes one token and updates the same state. Full-sequence CPU eval
forward remains the independent reference. Existing generate delegates to the engine.

Halting is opt-in (relative hidden change or log-softmax KL), selects rows
independently, and leaves skipped tick states unchanged. Halting prefill must run
token by token to reproduce decode policy. Evaluation compares it against all K
on identical shifted, masked targets and reports tick usage and elapsed time.

Work and verification:

1. Add failing CPU tests for K=1/4 equivalence, state storage, causality,
   greedy repeat/batch independence, training quantization, masking and sampling.
2. Implement a bounded CPU GLA scan, stateful engine, strict checkpoint loading,
   sampling and existing generate integration without changing weight names.
3. Add a command line for generation, checkpoint verification and streamed
   perplexity (separate real-token and padding losses). Load token IDs offline;
   text uses the existing optional GPT-2 tiktoken dependency.
4. Run the tests and real checkpoints. Audit notebook history, shifted versus
   identity prediction, train-subset versus held-out losses where data is available,
   halting versus full K, and variation across fixed K/batches. Record measured
   results and distinguish evidence from missing provenance.

The CPU scan compiles the sequential recurrence with TorchScript and projects
bounded chunks. It is a native CPU implementation, not the CUDA/Triton FLA kernel;
it preserves the training gate and recurrence rather than substituting attention.
No weight-int8 conversion is enabled: the nine-level activation fake quantization
used by training remains the reference.

Verification exposed a hard-quantization boundary amplified by shape-dependent
CPU GEMM/GEMV accumulation. CPU eval now uses shared per-row fp32 batched
matrix/vector products before quantization, while training/GPU projection paths
retain F.linear. A saved 128-token public-data fixture reproduces the failure.
Only the KL decision signal uses fp64 to prevent cancellation-induced batch
dependence near small thresholds. Model weights, hidden values and caches are fp32.
