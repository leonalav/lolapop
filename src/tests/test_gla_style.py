"""Checks for attn_style='gla' (decoupled forget gate) and the full-precision IF switch."""
import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.architecture import SpikingGLATransformer  # noqa: E402
from models.gla_attention import KeyTiedGLA  # noqa: E402
from models.quantized_linear import AdaptiveIFLinear  # noqa: E402
from models.training_gla import gla_decay_reference, gla_reference  # noqa: E402


def small(style):
    torch.manual_seed(0)
    return SpikingGLATransformer(vocab_size=97, d_model=32, d_ff=48, num_heads=2, attn_style=style).eval()


def test_legacy_state_dict_keys_unchanged():
    keys = set(small('legacy').state_dict())
    assert not any('gate_down' in k or 'out_norm' in k for k in keys)
    assert {k for k in small('gla').state_dict()} > keys


def test_decay_reference_equals_key_tied_reference_when_gate_is_key_tied():
    torch.manual_seed(1)
    q, k, v = (torch.randn(2, 9, 3, 8) for _ in range(3))
    g = torch.nn.functional.logsigmoid(-k)
    a, sa = gla_reference(q, k, v)
    b, sb = gla_decay_reference(q, k, v, g)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sa, sb, atol=1e-5, rtol=1e-5)


def test_gate_initial_half_lives_span_requested_range():
    attn = KeyTiedGLA(64, num_heads=4, style='gla', half_life_range=(4., 512.))
    x = torch.zeros(1, 1, 64)
    _, _, _, g = attn.project(x)
    half_life = math.log(.5) / g[0, 0, :, 0]
    torch.testing.assert_close(half_life, torch.logspace(math.log10(4), math.log10(512), 4), rtol=1e-3, atol=1e-3)


def test_gla_engine_matches_training_forward():
    from inference.engine import InferenceEngine
    model = small('gla')
    ids = torch.randint(0, 97, (2, 11))
    full = model(ids, K=2)['logits']
    engine = InferenceEngine(model, K=2, chunk_size=4)
    out = engine.prefill(ids[:, :7])
    torch.testing.assert_close(out.logits, full[:, 6], atol=1e-4, rtol=1e-4)
    for t in range(7, 11):
        out = engine.step(ids[:, t], out.state)
        torch.testing.assert_close(out.logits, full[:, t], atol=1e-4, rtol=1e-4)


def test_quantize_switch_is_identity_linear():
    layer = AdaptiveIFLinear(16, 8, bias=False, k=.5)
    x = torch.randn(3, 16)
    layer.quantize = False
    torch.testing.assert_close(layer(x), x @ layer.weight.t())
    layer.quantize = True
    assert not torch.allclose(layer(x), x @ layer.weight.t())


def test_folded_bf16_if_matches_fp32_spikes_and_gradients():
    torch.manual_seed(5)
    layer = AdaptiveIFLinear(64, 32, bias=True, k=.5)
    with torch.no_grad():  # bf16-representable weights isolate the folding from weight rounding
        layer.weight.copy_(layer.weight.bfloat16().float())
        layer.bias.normal_()
    x = torch.randn(10, 64, requires_grad=True)
    ref = layer(x)
    (ref_grad,) = torch.autograd.grad(ref.square().sum(), x)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = layer(x)
    (grad,) = torch.autograd.grad(out.float().square().sum(), x)
    assert out.dtype == torch.float32
    # bf16 GEMM output keeps ~3 significant digits (|diff| ~1e-3); one flipped spike
    # would move an output by |w| * V_th ~ 5e-2, so this tolerance still catches flips.
    torch.testing.assert_close(out, ref, atol=5e-3, rtol=1e-2)
    torch.testing.assert_close(grad, ref_grad, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for FLA')
def test_fla_decay_matches_reference():
    pytest.importorskip('fla.ops.gla')
    from models.training_gla import fla_gla_decay
    torch.manual_seed(3)
    q, k, v = ((torch.randn(1, 70, 2, 64, device='cuda') * .3).requires_grad_() for _ in range(3))
    g = (torch.nn.functional.logsigmoid(torch.randn(1, 70, 2, 64, device='cuda') + 3) / 16).requires_grad_()
    ref, ref_state = gla_decay_reference(q, k, v, g)
    out, state = fla_gla_decay(q, k, v, g)
    # FLA's Triton dots run in TF32 on Ampere+/Ada, so tolerances are TF32-sized.
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=2e-2, rtol=2e-2)
    ga = torch.autograd.grad(out.square().sum(), (q, k, v, g))
    gb = torch.autograd.grad(ref.square().sum(), (q, k, v, g))
    for a, b in zip(ga, gb):
        assert (a - b).norm() / b.norm() < 2e-2
