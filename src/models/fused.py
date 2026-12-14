"""Fused, compiled CUDA training path for ``Block`` (same math as the eager modules).

A block is split around the FLA kernel into two pure functions of tensors:

    pre(h)     = n1 -> one GEMM for [q | k | v | β | decay] -> L2 norm / sigmoid / logsigmoid
    post(h, o) = per-head out_norm -> o_proj -> residual -> n2 -> one GEMM for [gate | up]
                 -> SiLU·up (optionally IF spikes) -> down -> residual

Weights are arguments, so every block (prelude, core slots, coda) shares one compiled graph
per (shape, grad mode, spikes) instead of one per module instance. ``torch.compile`` fuses the
fp32<->bf16 casts, RMSNorms, activations and residual adds that otherwise run as thousands
of separate elementwise kernels. Spikes use the same forward values and the same 50/50
straight-through gradient as ``AdaptiveIFLinear._forward_folded``.

The eager modules in ``equilibrium.py`` remain the specification; tests compare the two.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_COMPILED = {}


def _rms(x, scale, eps):
    x32 = x.float()
    return (scale.float() * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps))).to(x.dtype)


def _spike_linear(x, weight, k: float, d: int, v_th_min: float):
    """Integer IF spikes on x (fp32 decision), GEMM on the integer levels, rescale by V_th."""
    x32 = x.float()
    v_th = (x32.abs().mean(-1, keepdim=True) / k).clamp(min=v_th_min).detach()
    scaled = x32 / v_th
    levels = torch.clamp(torch.round(scaled), -d, d)
    blend = 0.5 * (scaled.abs() <= d).to(scaled.dtype) + 0.5
    spikes = levels.detach() + (scaled - scaled.detach()) * blend   # value = levels; grad = blend
    return F.linear(spikes, weight).float() * v_th


def block_pre(h, n1_scale, weight, bias, eps: float, d: int, heads: int):
    x = _rms(h, n1_scale, eps)
    projected = F.linear(x, weight, bias)
    q, k, v, beta, decay = projected.split([d, d, d, heads, heads], -1)
    shape = h.shape[:-1] + (heads, d // heads)
    dtype = v.dtype
    q = (F.normalize(q.float().reshape(shape), dim=-1) * (d // heads) ** -0.5).to(dtype)
    k = F.normalize(k.float().reshape(shape), dim=-1).to(dtype)
    return q, k, v.reshape(shape), F.logsigmoid(decay.float()), torch.sigmoid(beta.float())


def block_post(h, o, out_scale, o_weight, n2_scale, gate_up, down, eps: float, spikes: bool,
               spike_k: float, spike_d: int, v_th_min: float):
    h = h + F.linear(_rms(o, out_scale, eps).flatten(-2), o_weight)
    x = _rms(h, n2_scale, eps)
    if spikes:
        gate_up_out = _spike_linear(x, gate_up, spike_k, spike_d, v_th_min)
    else:
        gate_up_out = F.linear(x, gate_up)
    gate, up = gate_up_out.chunk(2, -1)
    hidden = F.silu(gate) * up
    out = _spike_linear(hidden, down, spike_k, spike_d, v_th_min) if spikes else F.linear(hidden, down)
    return h + out


def damped_step(y, z, py, pz, damping: float):
    """u + a(Φ(u) - u) and the per-position relative residual ||Φ(u) - u|| / ||u||."""
    dy, dz = py - y, pz - z
    residual = (torch.sqrt(dy.float().pow(2).sum(-1) + dz.float().pow(2).sum(-1))
                / torch.sqrt(y.float().pow(2).sum(-1) + z.float().pow(2).sum(-1)).clamp_min(1e-12))
    return y + damping * dy, z + damping * dz, residual


def compiled(name):
    """One shared compiled function per name; ``mode`` from LOLAPOP_COMPILE_MODE if set."""
    if name not in _COMPILED:
        import os
        fn = {'pre': block_pre, 'post': block_post, 'damped': damped_step}[name]
        mode = os.environ.get('LOLAPOP_COMPILE_MODE') or None
        _COMPILED[name] = torch.compile(fn, dynamic=False, fullgraph=True, mode=mode)
    return _COMPILED[name]
