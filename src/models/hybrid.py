"""Full-depth Qwen3.5-style hybrid LM: Gated DeltaNet + gated attention, with an optional looped core.

The two mixers and the block are the donor's (Qwen3.5 text model) with its parameter names and
parametrisation, so converting a donor is a copy and the converted model computes the donor's logits:

    Gated DeltaNet   [q|k|v] = silu(causal depthwise conv4(W_qkv x)),  β = σ(W_b x),
                     log α = -exp(A_log) softplus(W_a x + dt_bias),  q,k L2-normalised, q / sqrt(K)
                     S_t = α_t S_{t-1} + β_t k_t (v_t - (α_t S_{t-1})^T k_t)^T,  o_t = S_t^T q_t
                     out = W_o ( rms_norm(o) · silu(W_z x) )            native groups: V heads / K heads
    Gated attention  q,k RMS-normalised per head, RoPE on the first 25% of each head, grouped K/V heads,
                     out = W_o ( softmax attention · σ(gate) )
    Block            h + mixer(n1(h)), then h + swiglu(n2(h));  norms are zero-centred: (1 + w) x / rms(x)

The delta rule uses the same kernel call and state layout [B, H, K, V] (fp32) as ``equilibrium.py``.

Loop. Layers [loop_start, loop_end) form the core F. With x = the stream entering the core:

    u_1 = F(x),    u_{k+1} = F(x + g ⊙ (u_k - x)),    g = g_max tanh(loop_gain / g_max), |g| < g_max

``loop_gain`` starts at 0, where u_k = F(x) for every k: the converted model equals the donor at any
iteration count and is already at its fixed point. ``loop_gain`` still receives a gradient from the
second iteration on. One iteration never reads g, so the no-loop control is the same model at k = 1.

State. Every layer accepts an initial state and returns the final one, so prefill and one-token steps
are the same code. A delta layer's state is S plus the last conv_kernel-1 pre-convolution inputs
(constant size); an attention layer's is its K/V cache (grows by 2 · kv_heads · head_dim per token).
Layers in ``retention_layers`` have a retention gate (``retention.py``) and keep at most ``retention_budget``
tokens per K/V head between calls (0 = all); their state also holds log β, positions, the tokens seen and,
with ``retention_fold``, the state that evicted tokens are folded into.
Core iterations all read the committed states; the last iteration's states are committed. As in
``equilibrium.py``, parallel and token-by-token runs agree at the loop's fixed point (and always
for one iteration).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .equilibrium import _fla_chunk, _fla_step, delta_rule_reference
from .fold import FoldIn
from .retention import (RetentionGate, choose, evicting_attention, pick, plan_evictions, retained_attention,
                        stored_attention)

DELTA, ATTENTION = 'delta', 'attention'


@dataclass
class HybridConfig:
    vocab_size: int
    d_model: int
    d_ff: int
    layer_types: List[str]
    attn_heads: int = 8
    attn_kv_heads: int = 2
    attn_head_dim: int = 256
    rope_theta: float = 1e7
    rope_fraction: float = 0.25
    delta_k_heads: int = 16
    delta_v_heads: int = 16
    delta_k_dim: int = 128
    delta_v_dim: int = 128
    conv_kernel: int = 4
    norm_eps: float = 1e-6
    loop_start: int = 0
    loop_end: int = 0                 # empty core (no loop parameters) when loop_end == loop_start
    loop_gain_max: float = 0.95
    max_iters: int = 8
    tol: float = 1e-3
    eos_id: int = 0
    backend: str = 'auto'
    retention_layers: List[int] = field(default_factory=list)      # attention layers with a retention gate
    retention_hidden: int = 512
    retention_bias: float = 12.0      # 1 - β = 6e-6 at the start: a token fades by 5% over 8K tokens
    retention_budget: int = 0
    retention_buffer: int = 1         # evict once a head holds budget + buffer tokens
    retention_policy: str = 'gate'
    retention_power: float = 1.0      # eviction score log β * age^power
    retention_window: int = 0         # newest tokens that are never evicted
    retention_fade_power: float = 1.0 # the same two for the fading of the soft training path
    retention_fade_window: int = 0
    retention_fold: bool = False      # evicted tokens go into a Gated DeltaNet state (``fold.py``)
    retention_chunk: int = 128        # with fold: the whole-sequence path replays evictions after every such chunk

    def __post_init__(self):
        self.layer_types = list(self.layer_types)
        if not self.layer_types or any(t not in (DELTA, ATTENTION) for t in self.layer_types):
            raise ValueError(f"layer_types must be a non-empty list of '{DELTA}'/'{ATTENTION}'")
        if self.attn_heads % self.attn_kv_heads or self.delta_v_heads % self.delta_k_heads:
            raise ValueError('attention heads / KV heads and delta V heads / K heads must divide')
        if not 0 <= self.loop_start <= self.loop_end <= len(self.layer_types):
            raise ValueError('the loop must be a range of layers')
        if not 0 < self.loop_gain_max <= 1:
            raise ValueError('loop_gain_max must be in (0, 1]')
        if self.backend not in ('auto', 'fla', 'reference'):
            raise ValueError("backend must be 'auto', 'fla' or 'reference'")
        if any(not 0 <= i < len(self.layer_types) or self.layer_types[i] != ATTENTION for i in self.retention_layers):
            raise ValueError('retention_layers must be attention layers')

    @property
    def has_loop(self):
        return self.loop_end > self.loop_start


# ------------------------------------------------------------------ pure functions (eager or compiled)

def rms_norm(x, weight, eps: float):
    """Zero-centred RMSNorm in fp32: (1 + w) x / rms(x), returned in x.dtype."""
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return (y * (1.0 + weight.float())).to(x.dtype)


def _l2(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def delta_pre(x, qkv_w, z_w, b_w, a_w, conv_w, A_log, dt_bias, past, kh: int, vh: int, kd: int, vd: int):
    """x [B,T,d] (normed), past [B,k-1,C] -> q, k, v, log α, β, z, pre-convolution inputs [B,k-1+T,C]."""
    B, T = x.shape[:2]
    raw = F.linear(x, qkv_w)
    padded = torch.cat([past.to(raw.dtype), raw], 1)
    width = conv_w.shape[-1]
    taps = conv_w.squeeze(1).to(raw.dtype)
    mixed = padded[:, width - 1:] * taps[:, width - 1]
    for j in range(width - 1):                       # depthwise causal convolution as shifted products
        mixed = mixed + padded[:, j:j + T] * taps[:, j]
    q, k, v = F.silu(mixed).split([kh * kd, kh * kd, vh * vd], -1)
    q = (_l2(q.float().reshape(B, T, kh, kd)) * kd ** -0.5).to(raw.dtype)
    k = _l2(k.float().reshape(B, T, kh, kd)).to(raw.dtype)
    g = -A_log.float().exp() * F.softplus(F.linear(x, a_w).float() + dt_bias.float())
    beta = torch.sigmoid(F.linear(x, b_w).float())
    return q, k, v.reshape(B, T, vh, vd), g, beta, F.linear(x, z_w), padded


def delta_post(o, z, norm_w, out_w, eps: float):
    y = o.float()
    y = norm_w.float() * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps))
    y = y * F.silu(z.float()).reshape(y.shape)
    return F.linear(y.flatten(-2).to(z.dtype), out_w)


def swiglu(x, gate_w, up_w, down_w):
    return F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)


def _rotate(x, cos, sin):
    r = cos.shape[-1]
    head, tail = x[..., :r], x[..., r:]
    a, b = head.chunk(2, -1)
    return torch.cat([head * cos + torch.cat([-b, a], -1) * sin, tail], -1)


def attention_pre(x, q_w, k_w, v_w, q_norm, k_norm, cos, sin, heads: int, kv: int, eps: float):
    """-> q [B,H,T,D], k and v [B,KV,T,D], gate [B,T,H*D]."""
    B, T = x.shape[:2]
    q, gate = F.linear(x, q_w).reshape(B, T, heads, -1).chunk(2, -1)
    q = rms_norm(q, q_norm, eps).transpose(1, 2)
    k = rms_norm(F.linear(x, k_w).reshape(B, T, kv, -1), k_norm, eps).transpose(1, 2)
    v = F.linear(x, v_w).reshape(B, T, kv, -1).transpose(1, 2)
    cos, sin = cos.to(q.dtype), sin.to(q.dtype)
    return _rotate(q, cos, sin), _rotate(k, cos, sin), v, gate.flatten(-2)


def attention_post(o, gate, out_w):
    return F.linear(o.transpose(1, 2).flatten(-2) * torch.sigmoid(gate), out_w)


def mlp_residual(h, norm_w, gate_w, up_w, down_w, eps: float):
    return h + swiglu(rms_norm(h, norm_w, eps), gate_w, up_w, down_w)


_FUNCTIONS = {f.__name__: f for f in (rms_norm, delta_pre, delta_post, attention_pre, attention_post, mlp_residual)}
_COMPILED: Dict[str, object] = {}


def _call(name, use_compiled):
    if not use_compiled:
        return _FUNCTIONS[name]
    if name not in _COMPILED:                        # weights are arguments: all layers share one graph
        _COMPILED[name] = torch.compile(_FUNCTIONS[name], dynamic=False, fullgraph=True)
    return _COMPILED[name]


# ------------------------------------------------------------------ modules

class _Weight(nn.Module):
    """Holds one ``weight`` so parameter names match the donor's."""

    def __init__(self, *shape, fill: Optional[float] = None, std: float = 0.02):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(*shape))
        if fill is None:
            nn.init.normal_(self.weight, std=std)
        else:
            nn.init.constant_(self.weight, fill)


class GatedDeltaNet(nn.Module):
    kind = DELTA

    def __init__(self, c: HybridConfig):
        super().__init__()
        self.kh, self.vh, self.kd, self.vd = c.delta_k_heads, c.delta_v_heads, c.delta_k_dim, c.delta_v_dim
        self.eps, self.backend, self.compiled = c.norm_eps, c.backend, False
        self.channels = 2 * self.kh * self.kd + self.vh * self.vd
        self.conv_kernel = c.conv_kernel
        self.in_proj_qkv = _Weight(self.channels, c.d_model)
        self.in_proj_z = _Weight(self.vh * self.vd, c.d_model)
        self.in_proj_b = _Weight(self.vh, c.d_model)
        self.in_proj_a = _Weight(self.vh, c.d_model)
        self.conv1d = _Weight(self.channels, 1, c.conv_kernel, fill=0.0)
        with torch.no_grad():
            self.conv1d.weight[..., -1] = 1.0        # identity convolution
        self.A_log = nn.Parameter(torch.log(torch.linspace(0.01, 16, self.vh)))
        self.dt_bias = nn.Parameter(torch.full((self.vh,), -5.0))
        self.norm = _Weight(self.vd, fill=1.0)
        self.out_proj = _Weight(c.d_model, self.vh * self.vd)

    def _kernel(self, q, k, v, g, beta, S, output_state):
        fla = self.backend == 'fla' or (self.backend == 'auto' and q.is_cuda)
        if not fla:
            if self.vh != self.kh:                   # the reference scan has no native groups
                q, k = (t.repeat_interleave(self.vh // self.kh, 2) for t in (q, k))
            o, S = delta_rule_reference(q, k, v, g, beta, S)
            return o.to(v.dtype), S
        if q.shape[1] == 1 and S is not None and not torch.is_grad_enabled():
            o, S = _fla_step(q[:, 0], k[:, 0], v[:, 0], g[:, 0], beta[:, 0], S)
            return o[:, None], S
        return _fla_chunk(q, k, v, g, beta, S, output_state)

    def forward(self, x, state=None, output_state=False, rope=None):
        past, S = state if state is not None else (x.new_zeros(x.shape[0], self.conv_kernel - 1, self.channels), None)
        q, k, v, g, beta, z, padded = _call('delta_pre', self.compiled)(
            x, self.in_proj_qkv.weight, self.in_proj_z.weight, self.in_proj_b.weight, self.in_proj_a.weight,
            self.conv1d.weight, self.A_log, self.dt_bias, past, self.kh, self.vh, self.kd, self.vd)
        o, S = self._kernel(q, k, v, g, beta, S, output_state)
        out = _call('delta_post', self.compiled)(o, z, self.norm.weight, self.out_proj.weight, self.eps)
        return out, ((padded[:, padded.shape[1] - self.conv_kernel + 1:].clone(), S) if output_state else None)


class GatedAttention(nn.Module):
    kind = ATTENTION

    def __init__(self, c: HybridConfig):
        super().__init__()
        self.heads, self.kv, self.dim, self.eps, self.compiled = (c.attn_heads, c.attn_kv_heads, c.attn_head_dim,
                                                                  c.norm_eps, False)
        self.q_proj = _Weight(2 * self.heads * self.dim, c.d_model)
        self.k_proj = _Weight(self.kv * self.dim, c.d_model)
        self.v_proj = _Weight(self.kv * self.dim, c.d_model)
        self.o_proj = _Weight(c.d_model, self.heads * self.dim)
        self.q_norm = _Weight(self.dim, fill=0.0)
        self.k_norm = _Weight(self.dim, fill=0.0)
        self.retention, self.fold, self.config, self.log_beta = None, None, c, None

    def add_retention(self):
        c = self.config
        self.retention = RetentionGate(c.d_model, c.retention_hidden, c.attn_kv_heads, c.retention_bias)
        if c.retention_fold:
            self.fold = FoldIn(c.attn_heads, c.attn_kv_heads, c.attn_head_dim)

    def _rule(self):
        c = self.config
        return dict(budget=c.retention_budget, buffer=c.retention_buffer, policy=c.retention_policy,
                    power=c.retention_power, window=c.retention_window)

    def _folded(self, q, k, v, log_beta):
        """Whole sequence with the evictions and folds of reading it ``retention_chunk`` tokens at a time."""
        chunk = self.config.retention_chunk
        last, evicted = plan_evictions(log_beta, chunk, **self._rule())
        kept, S, parts = evicting_attention(q, k, v, last, chunk), None, []
        for asked, read, gone in zip(q.split(chunk, 2), kept.split(chunk, 2), evicted):
            parts.append(self.fold.read(S, asked, read))
            if gone is not None:
                S = self.fold.write(S, pick(k, gone), pick(v, gone))
        return torch.cat(parts, 2)

    def _retained(self, x, q, k, v, state, output_state):
        log_beta, c = self.retention(x), self.config
        if state is None and not output_state:           # whole sequence: the soft training path
            self.log_beta = log_beta                     # read by the capacity loss
            if self.fold is not None:
                return self._folded(q, k, v, log_beta), None
            return retained_attention(q, k, v, log_beta, c.retention_fade_power, c.retention_fade_window), None
        T = q.shape[2]
        start = int(state[4]) if state is not None else 0
        positions = torch.arange(start, start + T, device=q.device).expand(*k.shape[:2], T)
        if state is not None:
            k, v = torch.cat([state[0].to(k.dtype), k], 2), torch.cat([state[1].to(v.dtype), v], 2)
            log_beta, positions = torch.cat([state[2], log_beta], 2), torch.cat([state[3], positions], 2)
        o = stored_attention(q, k, v, positions, start)
        S = state[5] if state is not None and len(state) > 5 else None
        if self.fold is not None:
            o = self.fold.read(S, q, o)
        if not output_state:
            return o, None
        stored, chosen = (k, v, log_beta, positions), choose(log_beta, positions, start + T, **self._rule())
        if chosen is not None:
            if self.fold is not None:
                S = self.fold.write(S, pick(k, chosen[1]), pick(v, chosen[1]))
            stored = tuple(pick(t, chosen[0]) for t in stored)
        return o, (*stored, torch.tensor(start + T), *(() if S is None else (S,)))

    def forward(self, x, state=None, output_state=False, rope=None):
        q, k, v, gate = _call('attention_pre', self.compiled)(
            x, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.q_norm.weight, self.k_norm.weight,
            *rope, self.heads, self.kv, self.eps)
        if self.retention is not None:
            o, state = self._retained(x, q, k, v, state, output_state)
            return _call('attention_post', self.compiled)(o, gate, self.o_proj.weight), state
        mask, causal = None, q.shape[2] > 1
        if state is not None and state[0].shape[2]:
            past = state[0].shape[2]
            k, v = torch.cat([state[0].to(k.dtype), k], 2), torch.cat([state[1].to(v.dtype), v], 2)
            if causal:
                mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool, device=q.device).tril(past)
                causal = False
        groups = self.heads // self.kv
        # K/V heads stay grouped in the state; they are only expanded for the softmax.
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1),
                                           attn_mask=mask, is_causal=causal)
        out = _call('attention_post', self.compiled)(o, gate, self.o_proj.weight)
        return out, ((k, v) if output_state else None)


class SwiGLU(nn.Module):
    def __init__(self, c: HybridConfig):
        super().__init__()
        self.gate_proj = _Weight(c.d_ff, c.d_model)
        self.up_proj = _Weight(c.d_ff, c.d_model)
        self.down_proj = _Weight(c.d_model, c.d_ff)


class HybridBlock(nn.Module):
    def __init__(self, c: HybridConfig, kind: str):
        super().__init__()
        self.eps, self.compiled = c.norm_eps, False
        self.input_layernorm = _Weight(c.d_model, fill=0.0)
        self.post_attention_layernorm = _Weight(c.d_model, fill=0.0)
        if kind == DELTA:
            self.linear_attn = GatedDeltaNet(c)
        else:
            self.self_attn = GatedAttention(c)
        self.mlp = SwiGLU(c)

    @property
    def mixer(self):
        return self.linear_attn if hasattr(self, 'linear_attn') else self.self_attn

    def mixer_input(self, h):
        return _call('rms_norm', self.compiled)(h, self.input_layernorm.weight, self.eps)

    def forward(self, h, state=None, output_state=False, rope=None):
        mixed, state = self.mixer(self.mixer_input(h), state, output_state, rope)
        return _call('mlp_residual', self.compiled)(
            h + mixed, self.post_attention_layernorm.weight, self.mlp.gate_proj.weight, self.mlp.up_proj.weight,
            self.mlp.down_proj.weight, self.eps), state


@dataclass
class HybridState:
    """Committed decoding state, one entry per layer (delta: conv buffer + S; attention: K/V cache)."""
    layers: List[tuple]
    position: int = 0

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for layer in self.layers for t in layer)


class HybridLM(nn.Module):
    def __init__(self, config: HybridConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = _Weight(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(HybridBlock(config, kind) for kind in config.layer_types)
        for i in config.retention_layers:
            self.layers[i].mixer.add_retention()
        self.norm = _Weight(config.d_model, fill=0.0)
        if config.has_loop:
            self.loop_gain = nn.Parameter(torch.zeros(config.d_model))
        dims = int(config.attn_head_dim * config.rope_fraction)
        self.register_buffer('inv_freq', 1.0 / config.rope_theta ** (torch.arange(0, dims, 2).float() / dims),
                             persistent=False)
        self.checkpoint_blocks = False

    # -- helpers ---------------------------------------------------------------------
    def set_compiled(self, on: bool = True):
        for module in self.modules():
            if hasattr(module, 'compiled'):
                module.compiled = on

    def set_backend(self, backend: str):
        self.config.backend = backend
        for module in self.modules():
            if isinstance(module, GatedDeltaNet):
                module.backend = backend

    def rope(self, start: int, length: int):
        angles = torch.arange(start, start + length, device=self.inv_freq.device).float()[:, None] * self.inv_freq
        angles = torch.cat([angles, angles], -1)
        return angles.cos(), angles.sin()

    def head(self, hidden):
        return F.linear(hidden, self.embed_tokens.weight)

    def gain(self):
        """Per-channel loop gain g, bounded by loop_gain_max."""
        limit = self.config.loop_gain_max
        return limit * torch.tanh(self.loop_gain / limit)

    def run(self, h, start: int, end: int, rope, states=None, output_state=False, record=None):
        """Layers [start, end) -> (h, their new states). ``record``: dict filled with layer -> output."""
        new = []
        for i in range(start, end):
            state = None if states is None else states[i]
            if self.checkpoint_blocks and torch.is_grad_enabled() and not output_state:
                h, s = checkpoint(self.layers[i], h, state, False, rope, use_reentrant=False)
            else:
                h, s = self.layers[i](h, state, output_state, rope)
            new.append(s)
            if record is not None:
                record[i] = h
        return h, new

    def loop_input(self, x, u):
        return x + self.gain().to(x.dtype) * (u - x)

    # -- forward -----------------------------------------------------------------------
    def forward(self, ids, iters: int = 1, grad_steps: int = 1, state: Optional[HybridState] = None,
                output_state: bool = False, tol: float = 0.0, record: Optional[Dict[int, torch.Tensor]] = None,
                prefix: Optional[tuple] = None):
        """-> dict(hidden, state, iterations, residual, residual_trace, x, u).

        ``iters`` core iterations, the last ``grad_steps`` of them with gradient. ``residual`` is the
        last relative change ||u_k - u_{k-1}|| / ||u_{k-1}|| per position (None after one iteration);
        tol > 0 stops once every position is below it. ``x``/``u``: detached core input and the
        iterate entering the last iteration, for ``top_gain``. ``record`` collects layer outputs.
        ``prefix`` = (i, h): start at layer i from its input h (shared frozen layers in training).
        """
        c = self.config
        if iters < 1 or grad_steps < 1:
            raise ValueError('iters and grad_steps must be at least 1')
        position = state.position if state is not None else 0
        states = state.layers if state is not None else None
        rope = self.rope(position, ids.shape[1])
        first, h = prefix if prefix is not None else (0, F.embedding(ids, self.embed_tokens.weight).float())
        if prefix is not None and (output_state or first > (c.loop_start if c.has_loop else len(self.layers))):
            raise ValueError('prefix needs a start before the loop and no state output')
        if not c.has_loop:
            h, new = self.run(h, first, len(self.layers), rope, states, output_state, record)
            extra = {'iterations': 1, 'residual': None, 'residual_trace': [], 'x': None, 'u': None}
        else:
            x, new = self.run(h, first, c.loop_start, rope, states, output_state, record)
            u, entering, residual, trace, done = x, x, None, [], 0
            for k in range(iters):
                with torch.set_grad_enabled(torch.is_grad_enabled() and k >= iters - grad_steps):
                    entering = u
                    w = x if k == 0 else self.loop_input(x, u)
                    out, core = self.run(w, c.loop_start, c.loop_end, rope, states, output_state, record)
                if k:
                    with torch.no_grad():
                        residual = ((out - u).float().norm(dim=-1) / u.float().norm(dim=-1).clamp_min(1e-6))
                        trace.append(residual.mean())
                u, done = out, k + 1
                if tol > 0 and residual is not None and float(residual.max()) < tol:
                    break
            h, tail = self.run(u, c.loop_end, len(self.layers), rope, states, output_state, record)
            new = new + core + tail
            extra = {'iterations': done, 'residual': residual, 'residual_trace': trace,
                     'x': x.detach(), 'u': entering.detach()}
        hidden = rms_norm(h, self.norm.weight, c.norm_eps)
        committed = HybridState(new, position + ids.shape[1]) if output_state else None
        return {'hidden': hidden, 'state': committed, **extra}

    @torch.no_grad()
    def logits(self, ids, iters: int = 1, **kwargs):
        out = self(ids, iters=iters, **kwargs)
        return self.head(out['hidden']), out

    # -- decoding ------------------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, ids, state=None, max_iters=None, tol=None):
        """Parallel run over a prompt chunk. -> (last-position logits [B,V], new state, info)."""
        c = self.config
        out = self(ids, iters=c.max_iters if max_iters is None else max_iters, state=state, output_state=True,
                   tol=c.tol if tol is None else tol)
        residual = out['residual']
        info = {'iterations': out['iterations'],
                'residual': torch.zeros(ids.shape[0]) if residual is None else residual[:, -1]}
        return self.head(out['hidden'][:, -1]), out['state'], info

    def step(self, token, state, max_iters=None, tol=None, **_):
        """One token [B] -> (logits [B,V], new state, info)."""
        return self.prefill(token[:, None], state, max_iters, tol)

    def init_state(self, batch_size: int, device='cpu'):
        return None


# ------------------------------------------------------------------ top gain of the loop

def top_gain(model: HybridLM, x, u, rounds: int = 2, relative_step: float = 5e-2, generator=None):
    """Largest singular value of the loop map J = d F(x + g (u - x)) / du, per sequence [B].

    A penalty on ||J||_F^2 / dim averages over channels and cannot see one runaway direction; the
    top singular value bounds how fast any perturbation grows, and the loop contracts where it is
    below 1. ``rounds`` power iterations on J^T J find the direction (no gradient); the returned
    ||J v|| at that fixed direction is differentiable. It never exceeds the true value, so it is an
    estimate from below. J v is a central finite difference, because the delta-rule kernel has no
    forward mode; its step is ``relative_step`` of the median token norm at the most-perturbed token.
    Run it in fp32: bf16 rounding is as large as the finite-difference step.
    """
    c = model.config
    x, u = x.detach().float(), u.detach().float()
    rope = model.rope(0, x.shape[1])
    tokens = u.norm(dim=-1).median(dim=-1).values[:, None, None]

    def phi(state):
        return model.run(model.loop_input(x, state), c.loop_start, c.loop_end, rope)[0]

    def unit(t):
        return t / t.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None]

    def jvp(v):
        delta = relative_step * tokens / v.norm(dim=-1).amax(dim=-1)[:, None, None].clamp_min(1e-12)
        return (phi(u + delta * v) - phi(u - delta * v)) / (2 * delta)

    v = unit(torch.randn(u.shape, device=u.device, generator=generator))
    for _ in range(rounds):
        with torch.no_grad():
            image = jvp(v)
        point = u.clone().requires_grad_(True)
        with torch.enable_grad():
            v = torch.autograd.grad(phi(point), point, unit(image))[0]
        v = unit(v.detach())
    return jvp(v).flatten(1).norm(dim=1)


def build_hybrid(config) -> HybridLM:
    return HybridLM(config if isinstance(config, HybridConfig) else HybridConfig(**config))


def hybrid_config_dict(config: HybridConfig) -> Dict:
    return asdict(config)
