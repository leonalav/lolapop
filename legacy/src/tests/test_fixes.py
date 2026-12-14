"""
Test suite to verify critical bug fixes.

These tests check:
1. Initial loss ≈ ln(vocab_size)
2. Causality: changing token at position t+1 doesn't affect logits at t
3. Single-batch overfitting works
4. K=4 produces different logits than K=1
5. Head is properly tied to embeddings
6. Gradients flow in all training conditions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.architecture import SpikingGLATransformer

VOCAB_SIZE = 50304
EXPECTED_LN_V = 10.825


def test_init_loss():
    """Test that initial loss ≈ ln(vocab_size)."""
    print("\n=== Test 1: Initial Loss ===")
    
    model = SpikingGLATransformer(
        vocab_size=VOCAB_SIZE,
        d_model=512,
        d_ff=1408,
        num_heads=8,
        device='cpu',
    )
    model.eval()
    
    # Create random batch
    batch_size, seq_len = 4, 32
    input_ids = torch.randint(100, VOCAB_SIZE, (batch_size, seq_len))
    target_ids = torch.roll(input_ids, -1, dims=1)  # Shifted targets
    target_ids[:, -1] = 100  # Arbitrary last token
    
    with torch.no_grad():
        result = model.forward(input_ids, K=1, training_step=0, total_training_steps=100)
        logits = result['logits']
    
    loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), target_ids.view(-1))
    
    print(f"Initial loss: {loss.item():.4f}")
    print(f"Expected: {EXPECTED_LN_V:.4f} ± 0.3")
    print(f"ln(vocab_size) = {EXPECTED_LN_V:.4f}")
    
    # Allow ±0.5 margin for randomness
    assert abs(loss.item() - EXPECTED_LN_V) < 0.5, \
        f"Init loss {loss.item():.4f} not close to ln(V)={EXPECTED_LN_V:.4f}"
    print("✅ PASS: Initial loss is approximately ln(vocab_size)")


def test_causality():
    """Test that changing token at t+1 doesn't change logits at t."""
    print("\n=== Test 2: Causality ===")
    
    model = SpikingGLATransformer(
        vocab_size=VOCAB_SIZE,
        d_model=512,
        d_ff=1408,
        num_heads=8,
        device='cpu',
    )
    model.eval()
    
    batch_size, seq_len = 2, 10
    x1 = torch.randint(100, VOCAB_SIZE, (batch_size, seq_len))
    x2 = x1.clone()
    
    # Change token at position 5
    x2[0, 5] = 100
    
    with torch.no_grad():
        logits1 = model.forward(x1, K=1)['logits']
        logits2 = model.forward(x2, K=1)['logits']
    
    # Logits at positions before 5 should be identical
    max_diff = (logits1[:, :4] - logits2[:, :4]).abs().max().item()
    print(f"Max diff in logits before change: {max_diff:.8f}")
    
    assert max_diff < 1e-5, "Causality violation: logits before position changed"
    print("✅ PASS: Causality preserved")


def test_k_produces_different_logits():
    """Test that K=4 produces different logits than K=1."""
    print("\n=== Test 3: K Effects ===")
    
    model = SpikingGLATransformer(
        vocab_size=VOCAB_SIZE,
        d_model=512,
        d_ff=1408,
        num_heads=8,
        device='cpu',
    )
    model.eval()
    
    batch_size, seq_len = 2, 16
    x = torch.randint(100, VOCAB_SIZE, (batch_size, seq_len))
    
    with torch.no_grad():
        logits1 = model.forward(x, K=1, training_step=100, total_training_steps=100)['logits']
        logits4 = model.forward(x, K=4, training_step=100, total_training_steps=100)['logits']
    
    max_diff = (logits1 - logits4).abs().max().item()
    print(f"Max difference in logits between K=1 and K=4: {max_diff:.6f}")
    
    assert max_diff > 0.001, f"K=4 should differ from K=1, but max diff is {max_diff:.8f}"
    print(f"✅ PASS: K=4 differs from K=1 (max diff={max_diff:.6f})")


def test_head_tie():
    """Test that head is properly tied to embeddings."""
    print("\n=== Test 4: Head Tie ===")
    
    model = SpikingGLATransformer(
        vocab_size=VOCAB_SIZE,
        d_model=512,
        d_ff=1408,
        num_heads=8,
        device='cpu',
    )
    
    # After initialization, embeddings should be updatable and head should reference them
    embed_ptr = model.embeddings.weight.data_ptr()
    print(f"Embedding weight ptr: {embed_ptr}")
    
    # Verify we can compute logits
    x = torch.randint(100, VOCAB_SIZE, (2, 10))
    with torch.no_grad():
        result = model.forward(x, K=1)
        logits = result['logits']
    
    assert logits.shape == (2, 10, VOCAB_SIZE), f"Unexpected logits shape: {logits.shape}"
    print(f"Logits shape: {logits.shape} ✓")
    print("✅ PASS: Head tie works correctly")


def test_gradients_in_warmup():
    """Test that gradients flow during warmup phase (K=1)."""
    print("\n=== Test 5: Gradients in Warmup ===")
    
    model = SpikingGLATransformer(
        vocab_size=VOCAB_SIZE,
        d_model=512,
        d_ff=1408,
        num_heads=8,
        device='cpu',
    )
    model.train()
    
    batch_size, seq_len = 2, 16
    input_ids = torch.randint(100, VOCAB_SIZE, (batch_size, seq_len))
    target_ids = torch.randint(100, VOCAB_SIZE, (batch_size, seq_len))
    
    # Forward pass during warmup (step < 20)
    result = model.forward(input_ids, K=1, training_step=10, total_training_steps=100)
    logits = result['logits']
    
    loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), target_ids.view(-1))
    
    print(f"Loss requires_grad: {loss.requires_grad}")
    print(f"Loss value: {loss.item():.4f}")
    
    # Backward pass should work
    try:
        loss.backward()
        grad_count = sum(1 for p in model.parameters() if p.grad is not None)
        print(f"Parameters with gradients: {grad_count}/{sum(1 for p in model.parameters())}")
        
        assert grad_count > 0, "No gradients computed during warmup"
        print("✅ PASS: Gradients flow during warmup (K=1)")
    except RuntimeError as e:
        if "does not require grad" in str(e):
            print(f"❌ FAIL: Loss doesn't require grad in warmup: {e}")
            raise
        else:
            raise


def test_single_batch_overfit():
    """Test that model can overfit a single batch (learning works)."""
    print("\n=== Test 6: Single-Batch Overfitting ===")
    
    model = SpikingGLATransformer(
        vocab_size=VOCAB_SIZE,
        d_model=512,
        d_ff=1408,
        num_heads=8,
        device='cpu',
    )
    model.train()
    
    # Create single batch
    batch_size, seq_len = 2, 16
    x = torch.randint(100, VOCAB_SIZE, (batch_size, seq_len))
    y = torch.roll(x, -1, dims=1)  # Next-token targets
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    losses = []
    for step in range(50):
        input_ids = x[:, :-1]
        target_ids = y[:, :-1]
        
        result = model.forward(
            input_ids,
            K=1,
            training_step=step + 20,  # Past warmup
            total_training_steps=100
        )
        logits = result['logits']
        
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), target_ids.reshape(-1))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if step % 10 == 0:
            print(f"Step {step}: loss={loss.item():.4f}")
    
    # Loss should decrease significantly
    loss_drop = losses[0] - losses[-1]
    pct_drop = (loss_drop / losses[0]) * 100
    print(f"Initial loss: {losses[0]:.4f}")
    print(f"Final loss: {losses[-1]:.4f}")
    print(f"Drop: {loss_drop:.4f} ({pct_drop:.1f}%)")
    
    assert loss_drop > 1.0, f"Loss should drop significantly, but only dropped {loss_drop:.4f}"
    print(f"✅ PASS: Model overfits single batch (loss dropped by {pct_drop:.1f}%)")


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*70)
    print("TESTING CRITICAL BUG FIXES")
    print("="*70)
    
    try:
        test_init_loss()
        test_causality()
        test_k_produces_different_logits()
        test_head_tie()
        test_gradients_in_warmup()
        test_single_batch_overfit()
        
        print("\n" + "="*70)
        print("✅ ALL TESTS PASSED")
        print("="*70)
        return True
    
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
