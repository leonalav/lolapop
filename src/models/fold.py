"""Fold-in: evicted K/V pairs go into a small Gated DeltaNet state instead of being deleted.

Each K/V head of a gated attention layer owns one state S [K, V] (head_dim x head_dim, fp32). When it evicts tokens,
their cached keys and values are written in order with the gated delta rule; nothing else is stored per token:

    S <- α S;  then per token  S <- S + β κ (v - S^T κ)^T,   κ = unit(W_k k),  β = σ(w·[k, v] + b),  α per head and write

The queries of the following chunks read it and mix it with attention over the kept tokens:

    o = (1 - m) o_kept + m R S^T unit(W_q q),                m = σ(u·q + c) per query head and token

Full attention is such a mixture, with m = the softmax mass on the evicted tokens. ``write`` solves a whole block of
tokens at once, so reading the state once per chunk needs no recurrent kernel.
"""
from __future__ import annotations

import torch
from torch import nn


def _unit(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def delta_write(S, k, v, beta):
    """Delta rule over a block of tokens. S [...,K,V], k [...,N,K], v [...,N,V], beta [...,N] -> S.

    The N sequential updates are S + k^T W, where (I + β ∘ strict_lower(k k^T)) W = β (v - k S)."""
    beta = beta[..., None]
    system = torch.tril(beta * (k @ k.transpose(-1, -2)), -1)
    W = torch.linalg.solve_triangular(system, beta * (v - k @ S), upper=False, unitriangular=True)
    return S + k.transpose(-1, -2) @ W


class FoldIn(nn.Module):
    def __init__(self, heads: int, kv_heads: int, dim: int):
        super().__init__()
        eye = torch.eye(dim)
        self.groups = heads // kv_heads
        self.key = nn.Parameter(eye.repeat(kv_heads, 1, 1))
        self.query = nn.Parameter(eye.repeat(heads, 1, 1))
        self.out = nn.Parameter(eye.repeat(heads, 1, 1))
        self.write_gate = nn.Parameter(torch.zeros(kv_heads, 2 * dim))
        self.write_bias = nn.Parameter(torch.full((kv_heads,), -1.0))
        self.decay = nn.Parameter(torch.full((kv_heads,), -5.0))       # α = exp(-softplus): 0.7% lost per write
        self.mix_gate = nn.Parameter(torch.zeros(heads, dim))
        self.mix_bias = nn.Parameter(torch.full((heads,), -4.0))       # starts 98% plain attention

    def write(self, S, k, v):
        """Fold evicted tokens k, v [B,KV,N,D] (oldest first) into S [B,KV,D,D], or a new state when None."""
        with torch.autocast(k.device.type, enabled=False):
            k, v = k.float(), v.float()
            if S is None:
                S = k.new_zeros(*k.shape[:2], k.shape[-1], v.shape[-1])
            beta = torch.sigmoid(torch.einsum('bhnd,hd->bhn', torch.cat([k, v], -1), self.write_gate.float())
                                 + self.write_bias.float()[:, None])
            alpha = torch.exp(-nn.functional.softplus(self.decay.float()))[:, None, None]
            return delta_write(alpha * S, _unit(k @ self.key.float()), v, beta)

    def read(self, S, q, kept):
        """Mix the state into attention's output. q, kept [B,H,T,D]; S None (nothing evicted yet) changes nothing."""
        if S is None:
            return kept
        with torch.autocast(q.device.type, enabled=False):
            query = q.float()
            found = _unit(query @ self.query.float()) @ S.repeat_interleave(self.groups, 1) @ self.out.float()
            m = torch.sigmoid(torch.einsum('bhtd,hd->bht', query, self.mix_gate.float()) + self.mix_bias.float()[:, None])
            return (kept.float() + m[..., None] * (found - kept.float())).to(kept.dtype)
