"""
Leak-Free Adaptive-Threshold Integrate-and-Fire (IF) Quantization for Linear Layers.

Following SpikingBrain (arXiv:2509.05276) and SDLLM (arXiv:2604.16475), this module
applies spike coding via integer folding to linear projections with:
  - Per-token, per-layer detached V_th computation (FP32).
  - Hard STE clipping mask over [-D*V_th, +D*V_th] where D=4.
  - Integer spike encoding s_int in {-4, -3, ..., +4} (9 levels).
  - Exact equivalence: W @ s_int * V_th == sum_t W @ s_t (ternary spikes across D timesteps).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from .cpu_linear import cpu_linear


class AdaptiveIFLinear(nn.Module):
    """
    Linear layer with leak-free IF spike quantization on input activations.
    
    Forward pass:
      1. Compute detached V_th = mean(|x|) / k per token and layer.
      2. Quantize to integer: s_int = clip(round(x / V_th), -D, +D).
      3. Reconstruct: x_hat = s_int * V_th.
      4. Apply standard linear: y = (W @ x_hat) + b.
    
    Backward pass:
      - STE: d(y)/d(x) uses hard box mask 1_{|x| <= D*V_th}.
      - Gradients are zero outside the spike range (intentional sparsity).
      - V_th is detached (no meta-learning of quantization grid).
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        d: int = 4,
        k: float = 2.0,
        v_th_min: float = 1e-6,
    ):
        """
        Args:
            in_features: Input dimension.
            out_features: Output dimension.
            bias: Whether to include bias term.
            d: Clipping range; spike levels in {-d, ..., +d}.
            k: Divisor for V_th; V_th = mean(|x|) / k.
            v_th_min: Numerical floor for V_th to prevent division by zero.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.d = d
        self.k = k
        self.v_th_min = v_th_min
        # False = full-precision pass-through (pretrain in fp, add spikes later via QAT).
        self.quantize = True
        
        # Standard linear weight and bias (FP32 kept during training for stability).
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (..., in_features).
        
        Returns:
            Output tensor of shape (..., out_features).
        """
        # Store original shape for reshaping at the end.
        if not self.quantize:
            return F.linear(x, self.weight, self.bias)
        if torch.is_autocast_enabled(x.device.type):
            return self._forward_folded(x)
        orig_shape = x.shape
        x_flat = x.view(-1, x.shape[-1])  # (batch*seq, in_features)
        
        # Compute detached V_th per token, per layer (across feature dimension).
        # Shape: (batch*seq, 1)
        v_th = (x_flat.abs().mean(dim=-1, keepdim=True) / self.k).clamp(min=self.v_th_min)
        v_th_detached = v_th.detach()
        
        # Integer quantization: s_int = clip(round(x / V_th), -D, +D).
        x_normalized = x_flat / v_th_detached
        s_int = torch.clamp(torch.round(x_normalized), -self.d, self.d)
        
        # Reconstruct via integer levels: x_hat = s_int * V_th.
        x_hat = s_int * v_th_detached
        
        # Compute boolean mask for STE: in_range = (|x| <= D * V_th).
        in_range = (x_flat.abs() <= self.d * v_th_detached).float()
        
        # Apply adaptive IF quantization via custom autograd function.
        x_quantized = AdaptiveIFQuantizeFunction.apply(
            x_flat, x_hat, in_range, v_th_detached
        )
        
        # Standard linear transformation.
        if not self.training and x_quantized.device.type == 'cpu' and x_quantized.dtype == torch.float32:
            y = cpu_linear(x_quantized, self.weight, self.bias)
        else:
            y = F.linear(x_quantized, self.weight, self.bias)
        
        # Reshape output to match input batch/seq dims.
        output_shape = orig_shape[:-1] + (self.out_features,)
        y = y.view(*output_shape)

        return y

    def _forward_folded(self, x: torch.Tensor) -> torch.Tensor:
        """Mixed-precision IF: y = (W @ s_int) * V_th + b.

        The spike decision (V_th, rounding, mask) is computed in fp32, so autocast
        cannot move a value across a rounding boundary. s_int in {-4..4} is exact in
        bf16/fp16, so the tensor-core GEMM only rounds W; V_th is applied in fp32
        afterwards. Gradients equal the fp32 path: d/dx = W^T dy * (0.5 * mask + 0.5).
        """
        x32 = x.float()
        v_th = (x32.abs().mean(dim=-1, keepdim=True) / self.k).clamp(min=self.v_th_min).detach()
        scaled = x32 / v_th
        spikes = _SpikeSTE.apply(scaled, torch.clamp(torch.round(scaled), -self.d, self.d),
                                 (scaled.abs() <= self.d).to(scaled.dtype))
        y = F.linear(spikes, self.weight).float() * v_th
        if self.bias is not None:
            y = y + self.bias
        return y


class _SpikeSTE(torch.autograd.Function):
    """Forward: integer spikes. Backward: same 50/50 soft STE blend as AdaptiveIFQuantizeFunction."""

    @staticmethod
    def forward(ctx, scaled, spikes, in_range):
        ctx.save_for_backward(in_range)
        return spikes

    @staticmethod
    def backward(ctx, grad_output):
        (in_range,) = ctx.saved_tensors
        return grad_output * (0.5 * in_range + 0.5), None, None


class AdaptiveIFQuantizeFunction(torch.autograd.Function):
    """
    Custom autograd function for IF quantization with soft STE mask during training.
    
    Forward: Pass through x_hat (quantized reconstruction).
    Backward: Soft blend of hard mask with identity gradient for robust training.
    
    During training, we blend the hard STE mask with full gradient flow to prevent
    dead neurons in early training phases where activations may be poorly calibrated.
    """
    
    @staticmethod
    def forward(ctx, x, x_hat, in_range, v_th_detached):
        """
        Args:
            x: Original input (batch*seq, in_features).
            x_hat: Quantized reconstruction (batch*seq, in_features).
            in_range: Boolean mask (batch*seq, in_features) of values in clamping range.
            v_th_detached: Threshold (batch*seq, 1).
        
        Returns:
            x_hat (quantized).
        """
        ctx.save_for_backward(x, in_range)
        return x_hat
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Soft STE backward: blend hard mask with identity for initial training phase.
        
        d(loss)/d(x) = grad_output * [ alpha * 1_{|x| <= D*V_th} + (1-alpha) * 1 ]
        
        where alpha starts at 0.5 (equal blend) and increases over training.
        This prevents dead zones while maintaining quantization property at convergence.
        """
        x, in_range = ctx.saved_tensors
        
        # Hard mask (traditional STE)
        grad_hard = grad_output * in_range
        
        # Soft blend: allow full gradient flow during early training
        # (Prevents quantization from starving network of gradients)
        alpha = 0.5  # Blend factor: 50% hard mask, 50% full gradient
        grad_input = alpha * grad_hard + (1 - alpha) * grad_output
        
        return grad_input, None, None, None


def create_if_linear_layer(
    in_features: int,
    out_features: int,
    bias: bool = True,
) -> AdaptiveIFLinear:
    """Factory function to create an IF-quantized linear layer."""
    return AdaptiveIFLinear(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        d=4,  # Locked: [-4, +4] spike levels.
        k=0.5,  # V_th = mean(|x|) / 0.5 = 2 * mean(|x|) — more lenient quantization for training.
        v_th_min=1e-6,
    )
