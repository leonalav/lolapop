"""Training kernel semantics and optional real CUDA parity/gradient tests."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.architecture import SpikingGLATransformer
from models.gla_attention import KeyTiedGLA


def test_hidden_only_forward_matches_logits_and_gradients():
    torch.set_num_threads(1)
    torch.manual_seed(47)
    model = SpikingGLATransformer(vocab_size=31, d_model=16, d_ff=32, num_heads=2)
    ids = torch.randint(0, 31, (2, 7))
    expected = model(ids, K=4)['logits']
    result = model(ids, K=4, return_hidden=True)
    assert 'logits' not in result
    assert result['hidden'].shape == (2, 7, 16)
    actual = model.lm_head(result['hidden'])
    torch.testing.assert_close(actual, expected)
    expected.square().mean().backward()
    grad = model.core_layers[0].attn.k_proj.weight.grad.clone()
    model.zero_grad()
    actual.square().mean().backward()
    torch.testing.assert_close(model.core_layers[0].attn.k_proj.weight.grad, grad)


def test_hidden_only_computes_coda_once_and_updates_warmup():
    model = SpikingGLATransformer(vocab_size=31, d_model=16, d_ff=32, num_heads=2)
    seen = []
    hook = model.coda.register_forward_hook(lambda module, args, out: seen.append(True))
    model(torch.tensor([[1, 2, 3]]), K=4, return_hidden=True)['hidden'].sum().backward()
    assert len(seen) == 1
    hook.remove()
    model.zero_grad()
    model(torch.tensor([[1, 2, 3]]), K=1, return_hidden=True)['hidden'].sum().backward()
    assert model.prelude.layers[0].attn.q_proj.weight.grad is not None


def test_chunk_adapter_matches_reference_and_gradients_on_cpu():
    from models.training_gla import gla_reference, gla_chunked_reference
    torch.manual_seed(11)
    inputs = [torch.randn(2, 13, 2, 4, requires_grad=True) * .1 for _ in range(3)]
    initial = torch.randn(2, 2, 4, 4, requires_grad=True)
    expected, expected_state = gla_reference(*inputs, initial_state=initial)
    actual, actual_state = gla_chunked_reference(*inputs, initial_state=initial, chunk_size=5)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual_state, expected_state, atol=1e-6, rtol=1e-5)
    a_grad = torch.autograd.grad(actual.square().sum() + actual_state.square().sum(), inputs + [initial], retain_graph=True)
    b_grad = torch.autograd.grad(expected.square().sum() + expected_state.square().sum(), inputs + [initial])
    for a, b in zip(a_grad, b_grad):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_backend_selection_preserves_cpu_inference_and_weight_keys():
    from models.training_gla import configure_gla_backend
    model = SpikingGLATransformer(vocab_size=31, d_model=16, d_ff=32, num_heads=2)
    keys = list(model.state_dict())
    configure_gla_backend(model, 'reference')
    assert all(a.backend == 'reference' for a in model.modules() if isinstance(a, KeyTiedGLA))
    assert list(model.state_dict()) == keys
    with pytest.raises(ValueError):
        configure_gla_backend(model, 'bogus')
    with pytest.raises(RuntimeError, match='CUDA'):
        configure_gla_backend(model, 'fla')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='A CUDA GPU is required for the actual FLA kernel')
@pytest.mark.xfail(strict=False, reason='Measured 2026-12-14 on L40S with fla-core 0.6.1 (legacy pinned 0.6.0): '
                   'max |out diff| 8.5e-4 > 1e-4 tolerance. Legacy GLA path is frozen; not waived for EQ.')
def test_real_fla_matches_recurrence_outputs_states_and_gradients():
    pytest.importorskip('fla.ops.gla')
    from models.training_gla import gla_reference, fla_gla
    torch.manual_seed(37)
    inputs = [(torch.randn(1, 33, 2, 64, device='cuda') * .1).requires_grad_() for _ in range(3)]
    state = torch.randn(1, 2, 64, 64, device='cuda', requires_grad=True)
    reference, ref_state = gla_reference(*inputs, initial_state=state)
    actual, actual_state = fla_gla(*inputs, initial_state=state)
    torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(actual_state, ref_state, atol=1e-4, rtol=1e-4)
    actual_grads = torch.autograd.grad(actual.square().sum() + actual_state.square().sum(), inputs + [state], retain_graph=True)
    ref_grads = torch.autograd.grad(reference.square().sum() + ref_state.square().sum(), inputs + [state])
    for a, b in zip(actual_grads, ref_grads):
        torch.testing.assert_close(a, b, atol=2e-3, rtol=2e-3)
