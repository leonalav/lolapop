"""RMSNorm with configurable eps and initial scale (moved out of the legacy architecture)."""
import torch
from torch import nn


class RMSNorm(nn.Module):
    """y = scale * x / sqrt(mean(x^2) + eps), computed in fp32, returned in x.dtype.

    Same arithmetic as the Llama/SmolLM2 ``LlamaRMSNorm`` so copied donor scales
    reproduce the donor function. ``init_scale`` lets calibration (WP3) start a
    stream at the donor's residual RMS instead of unit RMS.
    """

    def __init__(self, d_model: int, eps: float = 1e-5, init_scale: float = 1.0):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.full((d_model,), float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.scale.float() * normed).to(x.dtype)
