# Environment

- GPU: NVIDIA L4, 22.0 GiB
- bf16 matmul (8192^3, 20 iterations): 61.5 TFLOPS
- power draw, power limit, clock, max clock, temperature just after: 32.31 W, 72.00 W, 1095 MHz, 2040 MHz, 49
- torch 2.14.1+cu130, transformers 5.24.1
- model: Qwen/Qwen3.5-0.8B @ 2fc06364715b967f1860aea9cf38778875588b17
- num_layers 24, hidden_size 1024, parameters 752,393,024
- delta-rule kernel: fla.ops.gated_delta_rule.chunk
- 256-token forward with all hidden states: finite = True, peak 1.88 GiB
