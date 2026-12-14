"""IF spike quantization (moved from the legacy architecture tests; SpikeLinear builds on it)."""
import torch
import torch.nn.functional as F

from src.models.quantized_linear import AdaptiveIFLinear


def test_if_folding_matches_manual_integer_spikes():
    torch.manual_seed(42)
    layer = AdaptiveIFLinear(512, 512, bias=False, d=4, k=2.0).eval()
    x = torch.randn(4, 8, 512)
    with torch.no_grad():
        y = layer(x)
    flat = x.view(-1, 512)
    v_th = (flat.abs().mean(-1, keepdim=True) / 2.0).clamp(min=1e-6)
    manual = F.linear(torch.clamp(torch.round(flat / v_th), -4, 4) * v_th, layer.weight).view(4, 8, 512)
    assert ((y - manual).abs().max() / manual.abs().max()) < 1e-4


def test_ste_gradients_flow_and_quantize_switch_is_identity_when_off():
    torch.manual_seed(42)
    layer = AdaptiveIFLinear(128, 128, bias=False, d=4, k=2.0)
    x = torch.randn(1, 128, requires_grad=True)
    layer(x).sum().backward()
    assert x.grad is not None and x.grad.abs().max() > 0
    layer.quantize = False
    torch.testing.assert_close(layer(x), F.linear(x, layer.weight))


def test_folded_autocast_path_uses_same_spikes():
    torch.manual_seed(0)
    layer = AdaptiveIFLinear(64, 32, bias=False, d=4, k=.5)
    x = torch.randn(3, 64)
    reference = layer(x)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        folded = layer(x)
    torch.testing.assert_close(folded.float(), reference, atol=5e-2, rtol=5e-2)
