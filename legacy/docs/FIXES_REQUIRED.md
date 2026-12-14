> Historical implementation/review notes. Current behavior and measured limits are documented in [README](README.md), [STATUS](STATUS.md), and [the training guide](docs/training.md). Older performance, quantization, and production-readiness claims below are not current guarantees.

# Critical Bugs and Fixes Required

Based on detailed empirical analysis using NumPy port of forward pass.

## Severity Ranking

### 🔴 CRITICAL: Loss is Exactly 0

**Root Cause 1: Input = Target (No Shift)**
- **Location**: `notebook.ipynb` line 773
- **Bug**: `loss = criterion(logits.view(-1, 50304), batch.view(-1))`
- **Issue**: Targets should be shifted by 1 for next-token prediction
- **Impact**: Model solves "copy current token" (trivial task) → loss ≈ 0
- **Fix**:
  ```python
  input_ids, target_ids = batch[:, :-1], batch[:, 1:]
  result = model.forward(input_ids, K=K, ...)
  loss = criterion(logits.view(-1, 50304), target_ids.view(-1))
  ```

**Root Cause 2: Copy Shortcut at Initialization**
- **Location**: `src/models/architecture.py` lines 239, 164
- **Bug**: 
  - Embeddings init: `nn.Embedding(vocab_size, d_model)` → N(0,1)
  - Head is tied buffer, no final norm before projection
  - Residual stream carries raw embedding to head
- **Issue**: Logit for input token ≈ e·e = 512, others ≈ N(0, 22²) → softmax nearly one-hot
- **Impact**: Even with correct targets, initial loss ≈ ln(50304) - 512 ≈ -501
- **Fix**:
  ```python
  nn.init.normal_(self.embeddings.weight, std=0.02)  # Match common practice
  self.final_norm = RMSNorm(d_model)                  # Normalize before head
  ```

### 🔴 CRITICAL: Ticks Don't Chain (K recurrence is dead)

- **Location**: `src/models/architecture.py` line 343
- **Bug**: `h_tick = h_initial` reset every tick
- **Issue**: Each tick starts fresh from prelude output, identical computation
- **Impact**: 
  - `max|logits(K=4) - logits(K=1)| = 0`
  - Recurrent depth feature is non-functional
  - Early-halt via KL always sees KL=0
- **Fix**: Chain state across ticks
  ```python
  h = h_initial
  for m in range(K):
      with torch.set_grad_enabled(grad_on and m >= K - n_grad):
          for layer in self.core_layers:
              h, _ = layer(h, h0)  # Use h, not h_initial
  ```

### 🔴 CRITICAL: Warmup Doesn't Backprop (K=1 stays gradient-less)

- **Location**: `src/models/architecture.py` lines 325, 337
- **Bug**: 
  ```python
  warmup_steps = int(0.2 * total_training_steps)
  use_full_backprop = training_step > warmup_steps  # False for first 50 steps
  should_grad = use_full_backprop and (m >= K - ticks_to_backprop)  # False
  ```
- **Issue**: For K=1, `m >= 0`, so should_grad depends entirely on `use_full_backprop`
  - During warmup (steps 0-49), no gradients computed
  - `loss.requires_grad = False` → `if loss.requires_grad:` skips backward
- **Impact**: Weights never update during warmup → no training happens
- **Fix**: Respect outer `no_grad()` context, always backprop through final min(K,4) ticks
  ```python
  grad_on = torch.is_grad_enabled()  # Respect outer no_grad()
  for m in range(K):
      with torch.set_grad_enabled(grad_on and m >= K - n_grad):
  ```

### 🟠 HIGH: Tied Head Not Actually Tied

- **Location**: `src/models/architecture.py` lines 164, 190-193, 250
- **Bug**: 
  ```python
  self.register_buffer('lm_head_weight', embedding_weight)
  if self.lm_head_weight is not None:
      logits = F.linear(x, self.lm_head_weight, None)
  ```
- **Issue**: `register_buffer()` creates a **frozen copy** after `self.to(device)`
  - Embedding updates don't affect head (not tied)
  - Checkpoint stores 25.8M duplicate values
- **Verification needed**: 
  ```python
  assert model.coda.lm_head_weight.data_ptr() == model.embeddings.weight.data_ptr()
  ```
  This will likely fail (pointers differ).
- **Fix**: Compute tie after final norm, not via buffer
  ```python
  # In forward pass, after coda
  logits = F.linear(self.final_norm(x), self.embeddings.weight)
  ```

### 🟠 HIGH: LR Scheduling Wrong Order

- **Location**: `notebook.ipynb` line 807
- **Bug**: LR updated AFTER `optimizer.step()`
- **Impact**: Step 0 runs at peak LR, not warmup value
- **Fix**: Update LR before step
  ```python
  current_lr = get_learning_rate(global_step)
  for param_group in optimizer.param_groups:
      param_group['lr'] = current_lr
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()
  ```

### 🟡 MEDIUM: Quantization Inconsistency

- **Location**: `src/models/quantized_linear.py` line 158, tests
- **Bug**: Factory uses `k=0.5`, docs/tests use `k=2.0`
- **Issue**: 
  - `k=0.5`: 57% of values quantize to 0, relative error 0.46 on Gaussian
  - No single `k` optimal for heavy-tailed SwiGLU outputs
  - STE is 50/50 blend (not "hard mask" as docs claim)
- **Fix**: 
  - Use `k=0.5` throughout (already done)
  - Consider per-layer `k` tuning after model works
  - Add docstring clarifying soft STE

### 🟡 MEDIUM: Memory Blowup Ready to Happen

- **Location**: `src/models/architecture.py` GLA loop (future issue)
- **Issue**: Once gradients flow, autograd keeps ~4.2 MB state per GLA timestep
  - 5 layers × 512 steps × 4.2 MB ≈ 10.7 GB per tick for K=1
  - With K=4: ~43 GB (would OOM on 24GB GPU)
  - Logits buffer: 3.3 GB per tick stored
- **Will need**: `torch.utils.checkpoint` or chunked GLA kernel before large K

### 🟡 MEDIUM: Attention Dead at Init (Gradient Starvation Path)

- **Location**: `src/models/gla_attention.py` initialization
- **Issue**: Xavier init with gain 0.01 on all projections
  - `|attn_out|` RMS ≈ 1e-7 vs residual stream ≈ 1
  - Gradients to q/k/v scaled down by 1e-7
  - Even with backprop, attention can't learn early
- **Fix**: Use standard Xavier init (gain=1.0), scale `o_proj` by 1/√(2·layers)

### 🟡 MEDIUM: set_grad_enabled Overrides Outer no_grad()

- **Location**: `src/models/architecture.py` line 338
- **Bug**: `with torch.set_grad_enabled(should_grad):` can't re-enable inside `torch.no_grad()`
- **Impact**: Step 5000 inference cell builds computation graph silently
- **Fix**: Check outer context first (above)

### 🟢 LOW: LR Scheduler Unused

- **Location**: `notebook.ipynb`
- **Issue**: Scheduler initialized but never called
- **Fix**: Call `scheduler.step()` after `optimizer.step()`

---

## Implementation Priority

**Phase 1 (Must do first)**:
1. Fix input/target shift in notebook
2. Disable copy shortcut: embed init + final norm
3. Chain h across ticks

**Phase 2 (Before training)**:
4. Fix warmup gradient logic
5. Fix LR scheduling order
6. Add gradient asserts

**Phase 3 (Before large K)**:
7. Replace GLA loop with checkpoint
8. Tune attention initialization

**Phase 4 (Verification)**:
9. Add test suite (init loss, overfitting, K diff, causality)

---

## Test Cases (Should All Pass)

```python
# Test 1: Initial loss ≈ ln(vocab_size)
inp, tgt = batch[:, :-1], batch[:, 1:]
logits = model(inp)['logits']
loss_init = F.cross_entropy(logits.view(-1, V), tgt.view(-1))
assert 10.5 < loss_init.item() < 11.1, f"Init loss should be ≈{ln(50304):.2f}, got {loss_init:.2f}"

# Test 2: Causality - changing t+1 doesn't change logits at t
x1 = torch.randint(100, V, (2, 10))
x2 = x1.clone()
x2[0, 5] = 100  # Change token at position 5
logits1 = model(x1)['logits']
logits2 = model(x2)['logits']
assert torch.allclose(logits1[:, :4], logits2[:, :4], atol=1e-5), "Causality violated"

# Test 3: Gradients flow after warmup
inp = torch.randint(100, V, (2, 10))
tgt = torch.randint(100, V, (2, 10))
logits = model(inp, K=1, training_step=100, total_training_steps=100)['logits']
loss = F.cross_entropy(logits.view(-1, V), tgt.view(-1))
loss.backward()
assert any(p.grad is not None for p in model.parameters()), "No gradients computed"

# Test 4: K=4 differs from K=1
x = torch.randint(100, V, (2, 10))
with torch.no_grad():
    logits1 = model(x, K=1)['logits']
    logits2 = model(x, K=4)['logits']
assert not torch.allclose(logits1, logits2, atol=1e-3), "K=4 should differ from K=1"

# Test 5: Head tie (after fixes)
assert model.coda.lm_head_weight.data_ptr() == model.embeddings.weight.data_ptr()

# Test 6: Single batch overfitting
x = torch.randint(100, V, (1, 32))
y = torch.roll(x, -1, dims=1)
y[:, -1] = 100  # Arbitrary last token
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(100):
    logits = model(x[:, :-1])['logits']
    loss = F.cross_entropy(logits.view(-1, V), y[:, :-1].view(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 20 == 0:
        print(f"Step {step}: loss={loss:.4f}")
# Loss should drop from ~10.8 to <1.0
```
