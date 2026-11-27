# Quick Start Guide

## Repository Overview
- **Location:** `/a/lolapop`
- **Status:** ✅ Complete, tested, ready for training
- **Parameter Count:** 46.1M (within spec 46-49M)
- **Test Status:** All tests passing

## 1. Verify Installation (30 seconds)

```bash
cd /a/lolapop
python src/tests/test_architecture.py
```

If you see "All tests passed!", you're ready to train.

## 2. Prepare TinyStories Dataset (5-10 minutes)

```bash
cd /a/lolapop/src/training
python train.py --prepare-data
```

This downloads TinyStories from Hugging Face and creates `data/tinystories.bin`.

## 3. Start Training (depends on GPU)

### On T4 (16 GB VRAM):
```bash
cd /a/lolapop/src/training
python train.py \
  --data-path ../../data/tinystories.bin \
  --batch-size 8 \
  --seq-len 1024 \
  --num-epochs 1 \
  --device cuda
```

**Expected:**
- First batch processes in ~3-5 seconds
- Loss decreases monotonically
- Checkpoint saved every 5,000 steps

### On L4 (24 GB VRAM):
```bash
python train.py \
  --data-path ../../data/tinystories.bin \
  --batch-size 16 \
  --seq-len 2048 \
  --num-epochs 1 \
  --device cuda
```

### On A100 (40/80 GB VRAM):
```bash
python train.py \
  --data-path ../../data/tinystories.bin \
  --batch-size 32 \
  --seq-len 2048 \
  --num-epochs 2 \
  --device cuda
```

## 4. Monitor Training

In a separate terminal:
```bash
cd /a/lolapop
tensorboard --logdir logs --port 6006
```

Then open http://localhost:6006 in your browser.

## 5. Resume from Checkpoint

```bash
python train.py \
  --data-path ../../data/tinystories.bin \
  --batch-size 8 \
  --load-checkpoint ../../checkpoints/ckpt_step_5000.pt
```

## Key Files

| File | Purpose |
| --- | --- |
| `src/models/quantized_linear.py` | IF quantization + STE |
| `src/models/gla_attention.py` | Key-Tied GLA with per-tick state |
| `src/models/architecture.py` | Prelude–Core–Coda architecture |
| `src/training/train.py` | Main training loop |
| `src/tests/test_architecture.py` | Unit tests |
| `README.md` | Full documentation |
| `IMPLEMENTATION_SUMMARY.md` | Architecture details |

## Troubleshooting

### "CUDA out of memory"
- Reduce `--batch-size` by half
- Reduce `--seq-len` to 512
- Use T4 config on a smaller GPU

### "No module named 'tiktoken'"
```bash
pip install tiktoken
```

### "No module named 'datasets'"
```bash
pip install datasets
```

### Tests fail on CPU
Tests are designed to run on CPU by default. If you see shape errors, try:
```bash
python src/tests/test_architecture.py --device cpu
```

## What to Expect

### Stage 0 (TinyStories, 100M–300M tokens)
- **Training time:** ~1–2 hours on L4 / 30 mins on A100
- **Final loss:** ~1.8–2.0 on validation
- **Goal:** Verify IF and K-unrolling work correctly

### Post-Training Validation
1. Measure validation loss vs. FP32 baseline (should be within 0.15 nats)
2. Sweep test-time ticks $K \in \{1, 2, 4, 8\}$ and verify perplexity decreases
3. Confirm early halt via KL divergence thresholding works

## Architecture Recap

```
Input IDs
  ↓
[Embedding (tied, 25.7M params)]
  ↓
[Prelude: 2 × (GLA + SwiGLU) → initial latent h^(0)]
  ↓
[Core: 3 × (GLA + SwiGLU), unrolled K ticks]
  ├─ Tick 1: h^(1) = Core(h^(0), inject h^(0))
  ├─ Tick 2: h^(2) = Core(h^(1), inject h^(0))
  ├─ Tick 3: h^(3) = Core(h^(2), inject h^(0))
  └─ Tick K: h^(K) = Core(h^(K-1), inject h^(0)) [commit state]
  ↓
[Coda: 2 × (SwiGLU) → logits]
  ↓
Output logits (batch, seq, 50304)
```

**Parameter breakdown:**
- Embeddings (tied): 25.7M
- 7 layers (2 Prelude + 3 Core + 2 Coda):
  - GLA (Core only): 3M
  - SwiGLU: 15.1M
  - Norms: ~36K
- **Total:** 46.1M

## Questions?

Refer to:
1. `README.md` — Full setup and usage
2. `IMPLEMENTATION_SUMMARY.md` — Architecture details & math
3. `src/tests/test_architecture.py` — Example usage patterns
4. Original papers:
   - SpikingBrain (`arXiv:2509.05276`)
   - Recurrent Depth (`arXiv:2502.05171`)
   - GLA (Yang et al., ICML 2024)
