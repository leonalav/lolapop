"""Learned K/V eviction for the hybrid's remaining attention layers.

The method is TRIM-KV (arXiv 2512.03324; reference code github.com/ngocbh/trimkv, Apache-2.0), written for this
model's grouped attention. Each K/V head h of a gated layer gives token i a retention β_i = σ(MLP_h(x_i)):

    training    softmax( q_t k_i / sqrt(D) + (t - i) log β_i ) over i <= t     (a token fades as it ages)
    inference   plain attention over the K/V pairs still stored; when a head holds at least budget + buffer
                tokens it keeps the ``budget`` ones with the largest (t - i)^p log β_i
                (the newest ``window`` tokens are always kept)

Training can fade by the same rule as eviction: (t - i)^p log β, and nothing for the newest ``window`` tokens
(``retention_fade_power``, ``retention_fade_window``; 1 and 0 give the formula above).

With β = 1 the training path is the donor's attention. ``capacity_loss`` pushes the soft number of tokens held,
S_t = sum_{i<=t} β_i^((t-i)^p), under the budget. Baselines that show what the gate adds: policy 'recent' keeps the
newest tokens, 'sink' the first SINK tokens and the newest ones (attention often leans on the first tokens).
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

POLICIES = ('gate', 'recent', 'sink')
SINK = 4
# At head size 256 the default backward kernel needs more shared memory than an L4 has. These blocks fit in bf16, not fp32.
KERNEL = {f'bwd_BLOCK_{side}': 32 for side in ('M1', 'N1', 'M2', 'N2')} | {'bwd_num_stages': 1}


class RetentionGate(nn.Module):
    """x [B,T,d] -> log β [B,KV,T] in fp32. Starts near β = 1 (``bias``)."""

    def __init__(self, d_model: int, hidden: int, kv_heads: int, bias: float):
        super().__init__()
        self.linear1 = nn.Linear(d_model, hidden)
        self.linear2 = nn.Linear(hidden, kv_heads, bias=False)
        self.bias = nn.Parameter(torch.full((kv_heads,), float(bias)))
        for layer in (self.linear1, self.linear2):
            nn.init.normal_(layer.weight, std=0.02)
        nn.init.zeros_(self.linear1.bias)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            x = F.silu(F.linear(x.float(), self.linear1.weight.float(), self.linear1.bias.float()))
            return F.logsigmoid(F.linear(x, self.linear2.weight.float()) + self.bias.float()).transpose(1, 2)


def _causal(b, h, q, kv):
    return q >= kv


_FLEX = {}


def _flex(T: int, device):
    """-> (compiled flex attention, causal block mask)."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    if 'call' not in _FLEX:
        _FLEX['call'] = torch.compile(flex_attention, dynamic=False)
    if T not in _FLEX:
        _FLEX[T] = create_block_mask(_causal, None, None, T, T, device=device)
    return _FLEX['call'], _FLEX[T]


def faded_age(age, power: float = 1.0, window: int = 0):
    """What log β is multiplied by at an age >= 0: age^power, and 0 for the newest ``window`` tokens."""
    grown = age if power == 1 else age.float() ** power
    return torch.where(age < window, torch.zeros_like(grown), grown) if window else grown


def retained_attention(q, k, v, log_beta, power: float = 1.0, window: int = 0):
    """Training path. q [B,H,T,D], k/v [B,KV,T,D], log_beta [B,KV,T] -> [B,H,T,D]."""
    groups, T = q.shape[1] // k.shape[1], q.shape[2]
    k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
    if not q.is_cuda:
        age = torch.arange(T, device=q.device)
        age = (age[:, None] - age[None]).float()
        bias = (log_beta.repeat_interleave(groups, 1)[:, :, None] * faded_age(age.clamp_min(0), power, window)).masked_fill(age < 0, -math.inf)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
    attend, blocks = _flex(T, q.device)

    def fade(score, b, h, t, i):
        age = t - i if power == 1 and not window else (t - i).clamp(min=0)
        return score + log_beta[b, h // groups, i] * faded_age(age, power, window)
    return attend(q, k, v, score_mod=fade, block_mask=blocks, kernel_options=KERNEL if q.shape[-1] > 128 else None)


def stored_attention(q, k, v, positions, start: int):
    """Inference path: queries at ``start``.. over stored pairs at ``positions`` [B,KV,N] (N includes the new tokens)."""
    groups, T = q.shape[1] // k.shape[1], q.shape[2]
    asked = torch.arange(start, start + T, device=q.device)
    mask = (positions[:, :, None] <= asked[:, None]).repeat_interleave(groups, 1) if T > 1 else None
    return F.scaled_dot_product_attention(q, k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1),
                                          attn_mask=mask)


def choose(log_beta, positions, seen: int, budget: int, buffer: int = 1, policy: str = 'gate',
           power: float = 1.0, window: int = 0):
    """-> (kept, evicted) indices [B,KV,·] into the stored tokens, in order, or None below budget + buffer.

    Each K/V head keeps its ``budget`` best tokens. ``power`` and ``window`` only apply to the 'gate' policy: score log β * age^power, newest ``window`` tokens kept."""
    if policy not in POLICIES:
        raise ValueError(f'policy must be one of {POLICIES}')
    if power < 0 or window < 0 or 0 < budget <= window:
        raise ValueError('power and window must be >= 0, and window below budget')
    if budget <= 0 or positions.shape[2] < budget + buffer:
        return None
    if policy == 'gate':
        age = seen + 1 - positions
        score = log_beta * (age if power == 1 else age.float() ** power)
        if window:
            score = score.masked_fill(positions >= seen - window, math.inf)
    else:
        score = positions + (seen if policy == 'sink' else 0) * (positions < SINK)
    keep = score.topk(budget, -1).indices.sort(-1).values
    out = torch.ones_like(positions, dtype=torch.bool).scatter(2, keep, False)
    return keep, out.nonzero()[:, -1].view(*out.shape[:2], -1)


def pick(t, index):
    """Tokens ``index`` [B,KV,N] of t [B,KV,T] or [B,KV,T,D]."""
    return t.gather(2, index if t.dim() == 3 else index[..., None].expand(-1, -1, -1, t.shape[-1]))


def evict(k, v, log_beta, positions, seen: int, budget: int, buffer: int = 1, policy: str = 'gate',
          power: float = 1.0, window: int = 0):
    """The stored tokens that stay (see ``choose``)."""
    chosen = choose(log_beta, positions, seen, budget, buffer, policy, power, window)
    stored = (k, v, log_beta, positions)
    return stored if chosen is None else tuple(pick(t, chosen[0]) for t in stored)


@torch.no_grad()
def plan_evictions(log_beta, chunk: int, **rule):
    """The evictions of a whole sequence read ``chunk`` tokens at a time.

    -> (last [B,KV,T]: the last chunk that can read each token, evicted: per chunk the positions [B,KV,N] that leave
    after it, or None). ``rule``: budget, buffer, policy, power, window."""
    B, KV, T = log_beta.shape
    last = torch.full((B, KV, T), (T - 1) // chunk, device=log_beta.device)
    stored, evicted = last.new_zeros(B, KV, 0), []
    for c, new in enumerate(torch.arange(T, device=log_beta.device).split(chunk)):
        stored = torch.cat([stored, new.expand(B, KV, -1)], 2)
        chosen = choose(log_beta.gather(2, stored), stored, int(new[-1]) + 1, **rule)
        if chosen is None:
            evicted.append(None)
            continue
        evicted.append(stored.gather(2, chosen[1]))
        last.scatter_(2, evicted[-1], c)
        stored = stored.gather(2, chosen[0])
    return last, evicted


def evicting_attention(q, k, v, last, chunk: int):
    """Attention of a whole sequence in which each token is only visible up to chunk ``last`` (``plan_evictions``)."""
    groups, T = q.shape[1] // k.shape[1], q.shape[2]
    k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
    if not q.is_cuda:
        t = torch.arange(T, device=q.device)
        mask = (t[:, None] >= t) & ((t // chunk)[:, None] <= last[:, :, None])
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask.repeat_interleave(groups, 1))
    attend, blocks = _flex(T, q.device)

    def visible(score, b, h, t, i):
        return torch.where(t // chunk <= last[b, h // groups, i], score, -math.inf)
    return attend(q, k, v, score_mod=visible, block_mask=blocks, kernel_options=KERNEL if q.shape[-1] > 128 else None)


def _held(log_beta, queries, power, window):
    age = queries[:, None] - torch.arange(log_beta.shape[-1], device=log_beta.device)
    return ((log_beta[:, :, None] * faded_age(age.clamp_min(0), power, window)).exp() * (age >= 0)).sum(-1)


def soft_count(log_beta, stride: int = 1, chunk: int = 256, power: float = 1.0, window: int = 0):
    """S_t = sum_{i<=t} β_i^((t-i)^power), the newest ``window`` tokens counting fully, at every ``stride``-th t (the last one included). -> (S [B,KV,Q], t [Q])."""
    T = log_beta.shape[-1]
    queries = torch.arange(T - 1, -1, -stride, device=log_beta.device).flip(0)
    parts = [checkpoint(_held, log_beta, part, power, window, use_reentrant=False) if log_beta.requires_grad
             else _held(log_beta, part, power, window)
             for part in queries.split(chunk)]
    return torch.cat(parts, -1), queries


def capacity_loss(log_beta, budget: int, stride: int = 1, power: float = 1.0, window: int = 0):
    """Mean over the positions above budget of (S_t - M) / max(t - M, 1); 0 when none is."""
    held, t = soft_count(log_beta, stride, power=power, window=window)
    over = (held - budget).clamp_min(0) / (t - budget).clamp_min(1)
    return over.sum() / (over > 0).sum().clamp_min(1)
