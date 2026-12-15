"""Lolapop-EQ: recurrent-depth equilibrium LM with gated delta-rule mixers and IF-spiking FFNs.

This file is the specification (implementation plan §9.1). Layout::

    embed -> prelude blocks -> inject_norm                      = x  (injection)
    core Φ(y, z; x), shared weights, n_inner + 1 call slots:
        z <- f(z + y + x)   (n_inner times)
        y <- f(y + z)
        f(h) = f_norm(Block_{c+n_core-1}(...Block_c(h)))
    damped fixed-point iteration  u_{k+1} = (1 - a) u_k + a Φ(u_k),  u = (y, z), u_0 = 0
        (the first step from u_0 = 0 is undamped: u_1 = Φ(0); 0 is not an iterate)
    coda blocks on y -> final_norm -> tied head

Mixer (per head, q/k L2-normalised, q pre-scaled by D^-1/2, β ∈ (0,1), α = exp(g)):

    S_t = α_t S_{t-1} + β_t k_t (v_t - (α_t S_{t-1})^T k_t)^T      S ∈ R^{K×V}
    o_t = S_t^T q_t

identical to fla-core 0.6.1 ``naive_recurrent_gated_delta_rule``.
Any block named in ``EQConfig.attention_blocks`` instead keeps the donor's causal softmax
attention with RoPE (optionally a sliding window); its state is a KV cache. The CUDA kernel
call is ``chunk_gated_delta_rule(q, k, v, g, beta, scale=1.0, initial_state,
output_final_state)`` with ``g = log α`` (log space), ``beta`` post-sigmoid, q/k
normalised outside the kernel, state layout [N, H, K, V] in fp32 (verified against
the installed fla-core 0.6.1 signature and naive reference; gate G1 measures it).

Training (phantom gradient by damped unrolling): ``n_solve`` iterations without
gradient, detach, then ``grad_steps`` damped iterations with gradient; each grad
step's y is decoded and supervised.

Train = inference: every mixer state is a function of the fixed-point inputs at
earlier positions only, so the parallel causal solve over a sequence and the
token-by-token read-iterate-commit recurrence (``prefill``/``step``) agree at the
joint fixed point. Recurrent state size depends on layer and slot counts, never on
the number of iterations or tokens.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .norms import RMSNorm
from .quantized_linear import AdaptiveIFLinear

BLOCK_GROUPS = ('prelude', 'core', 'coda')


@dataclass
class EQConfig:
    vocab_size: int = 49152
    d_model: int = 576
    num_heads: int = 9
    d_ff: int = 1536
    n_prelude: int = 2
    n_core: int = 2
    n_coda: int = 2
    n_inner: int = 2
    damping: float = 0.7
    norm_eps: float = 1e-5
    inject_scale: float = 1.0
    f_scale: float = 1.0
    max_iters: int = 16
    tol: float = 1e-3
    grad_steps: int = 2
    spike_k: float = 0.5
    decay_half_life_min: float = 8.0
    decay_half_life_max: float = 2048.0
    backend: str = 'auto'          # 'auto' | 'fla' | 'reference'
    bos_id: int = 0
    eos_id: int = 0
    init_std: float = 0.02
    # Blocks whose mixer is causal softmax attention with RoPE (the donor's own attention)
    # instead of the gated delta rule: group names ('prelude', 'core', 'coda') or block names
    # ('coda.3'). Their recurrent state is a KV cache; attention_window > 0 keeps only the last
    # attention_window positions (sliding window), 0 attends to the whole prefix.
    attention_blocks: List[str] = field(default_factory=list)
    attention_window: int = 0
    rope_theta: float = 10000.0
    # 'yz': Φ(y, z; x) with n_inner z-slots and the inject/f norms (the original design).
    # 'feedback': function-preserving recurrent depth on the raw residual stream,
    #     y <- core(x + W_fb · RMSNorm(y)), z unused (kept at 0), no inject/f norms,
    # with W_fb zero-initialised: every iterate then equals one plain pass of the core, so a
    # model converted with the donor's full depth starts exactly at the donor's function and
    # training decides what feeding the previous iterate back adds.
    core_mode: str = 'yz'

    def __post_init__(self):
        if self.d_model % self.num_heads:
            raise ValueError('d_model must be divisible by num_heads')
        if not 0 < self.damping <= 1:
            raise ValueError('damping must be in (0, 1]')
        if min(self.n_prelude, self.n_coda) < 0 or self.n_core < 1 or self.n_inner < 1:
            raise ValueError('need n_core >= 1, n_inner >= 1 and nonnegative prelude/coda')
        if self.backend not in ('auto', 'fla', 'reference'):
            raise ValueError("backend must be 'auto', 'fla' or 'reference'")
        self.attention_blocks = list(self.attention_blocks)
        counts = {'prelude': self.n_prelude, 'core': self.n_core, 'coda': self.n_coda}
        for name in self.attention_blocks:
            group, _, index = name.partition('.')
            if group not in counts or (index and not (index.isdigit() and int(index) < counts[group])):
                raise ValueError(f'unknown attention block {name!r}')
        if self.attention_window < 0:
            raise ValueError('attention_window must be >= 0')
        if self.core_mode not in ('yz', 'feedback'):
            raise ValueError("core_mode must be 'yz' or 'feedback'")

    def is_attention(self, name: str) -> bool:
        """True when block ``name`` ('coda.3') uses softmax attention."""
        return name in self.attention_blocks or name.split('.')[0] in self.attention_blocks

    @property
    def head_dim(self):
        return self.d_model // self.num_heads

    @property
    def feedback(self):
        return self.core_mode == 'feedback'

    @property
    def n_slots(self):
        """Core passes (each with its own mixer state) per Φ evaluation."""
        return 1 if self.feedback else self.n_inner + 1


# ----------------------------------------------------------------------------- mixer kernels

def delta_rule_reference(q, k, v, g, beta, initial_state=None):
    """Sequential gated delta rule in fp32. q,k,v [B,T,H,D]; g,beta [B,T,H]. -> (o, S_T)."""
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    B, T, H, K = k.shape
    S = (torch.zeros(B, H, K, v.shape[-1], device=k.device, dtype=torch.float32)
         if initial_state is None else initial_state.float())
    outputs = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        k_t = k[:, t]
        prediction = torch.einsum('bhkv,bhk->bhv', S, k_t)
        S = S + torch.einsum('bhk,bhv->bhkv', k_t, beta[:, t, :, None] * (v[:, t] - prediction))
        outputs.append(torch.einsum('bhkv,bhk->bhv', S, q[:, t]))
    return torch.stack(outputs, 1), S


def delta_rule_step(q, k, v, g, beta, state):
    """One token. q,k,v [B,H,D]; g,beta [B,H]; state [B,H,K,V] fp32 (not modified)."""
    S = state * g.float().exp()[..., None, None]
    k = k.float()
    prediction = torch.einsum('bhkv,bhk->bhv', S, k)
    S = S + torch.einsum('bhk,bhv->bhkv', k, beta.float()[..., None] * (v.float() - prediction))
    return torch.einsum('bhkv,bhk->bhv', S, q.float()), S


def _fla_chunk(q, k, v, g, beta, initial_state, output_final_state):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    return chunk_gated_delta_rule(q, k, v, g, beta.to(q.dtype), scale=1.0, initial_state=initial_state,
                                  output_final_state=output_final_state)


def _fla_step(q, k, v, g, beta, state):
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    o, S = fused_recurrent_gated_delta_rule(q[:, None], k[:, None], v[:, None], g=g[:, None].float(),
                                            beta=beta[:, None].to(q.dtype), scale=1.0,
                                            initial_state=state, output_final_state=True)
    return o[:, 0], S


class GatedDeltaMixer(nn.Module):
    """Gated delta-rule token mixer. No RoPE: order is carried by the recurrence."""

    def __init__(self, config: EQConfig):
        super().__init__()
        d, H = config.d_model, config.num_heads
        self.num_heads, self.head_dim = H, config.head_dim
        self.backend = config.backend
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.beta = nn.Linear(d, H, bias=True)
        self.decay = nn.Linear(d, H, bias=True)
        self.out_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
        for layer in (self.q, self.k, self.v, self.o):
            nn.init.normal_(layer.weight, std=config.init_std)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)                       # β = σ(0) = 0.5
        nn.init.zeros_(self.decay.weight)
        with torch.no_grad():
            self.decay.bias.copy_(decay_bias(H, config.decay_half_life_min, config.decay_half_life_max))

    def _resolve(self, x):
        backend = self.backend
        if backend == 'auto':
            backend = 'fla' if x.is_cuda else 'reference'
        if backend == 'fla' and not x.is_cuda:
            raise RuntimeError('the FLA backend needs CUDA tensors')
        if backend == 'reference' and x.is_cuda and self.training and torch.is_grad_enabled():
            raise RuntimeError('CUDA training requires the FLA kernel; the Python scan is for CPU and '
                               'no-grad parity checks only')
        return backend

    def _project(self, x):
        shape = x.shape[:-1] + (self.num_heads, self.head_dim)
        q = F.normalize(self.q(x).float().view(shape), dim=-1) * self.head_dim ** -0.5
        k = F.normalize(self.k(x).float().view(shape), dim=-1)
        v = self.v(x).view(shape)
        beta = torch.sigmoid(self.beta(x).float())
        g = F.logsigmoid(self.decay(x).float())
        dtype = v.dtype
        return q.to(dtype), k.to(dtype), v, g, beta

    def _output(self, o):
        # Outside autocast o is fp32 (reference scan, or FLA on fp32 inputs); under autocast
        # the Linear casts for itself. Per-head RMSNorm, then the copied donor o_proj.
        return self.o(self.out_norm(o).flatten(-2))

    def kernel(self, like, q, k, v, g, beta, state=None, output_state=False):
        if self._resolve(like) == 'fla':
            o, final = _fla_chunk(q, k, v, g, beta, state, output_state)
        else:
            o, final = delta_rule_reference(q, k, v, g, beta, state)
        return o, (final if output_state else None)

    def fused_projection(self):
        """[q | k | v | β | decay] as one weight and bias (zero bias on q/k/v)."""
        weight = torch.cat([self.q.weight, self.k.weight, self.v.weight, self.beta.weight, self.decay.weight])
        bias = torch.cat([self.beta.bias.new_zeros(3 * self.q.weight.shape[0]), self.beta.bias, self.decay.bias])
        return weight, bias

    def forward(self, x, state=None, output_state=False):
        """x [B,T,d] -> (out [B,T,d], final state or None)."""
        o, final = self.kernel(x, *self._project(x), state=state, output_state=output_state)
        return self._output(o), final

    def step(self, x, state):
        """x [B,d], state [B,H,K,V] -> (out [B,d], candidate state). ``state`` is not modified."""
        q, k, v, g, beta = self._project(x)
        if self._resolve(x) == 'fla':
            o, new = _fla_step(q, k, v, g, beta, state)
        else:
            o, new = delta_rule_step(q, k, v, g, beta, state)
        return self._output(o), new

    def empty_state(self, batch_size, device):
        return torch.zeros(batch_size, self.num_heads, self.head_dim, self.head_dim, device=device,
                           dtype=torch.float32)


# ----------------------------------------------------------------------------- softmax attention

@dataclass
class KVCache:
    """Attention state: post-RoPE keys and values [B, H, S, D] of the last S positions, and the
    absolute position of the next token. Never modified in place."""
    k: torch.Tensor
    v: torch.Tensor
    position: int = 0

    def tensors(self):
        yield self.k
        yield self.v


def rope_tables(positions: torch.Tensor, head_dim: int, theta: float):
    """HF Llama rotary tables (cat(freqs, freqs) layout), fp32. positions [T] -> cos, sin [T, D]."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim))
    freqs = positions.float()[:, None] * inv[None]
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    """x [B, H, T, D]; HF ``q * cos + rotate_half(q) * sin`` in the input dtype."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], -1)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)


class SoftmaxAttentionMixer(nn.Module):
    """Causal softmax attention with RoPE, the donor's own mixer (q/k/v/o copied, GQA KV heads
    expanded to one per query head). Optional sliding window. State: a KVCache."""

    def __init__(self, config: EQConfig):
        super().__init__()
        d, H = config.d_model, config.num_heads
        self.num_heads, self.head_dim = H, config.head_dim
        self.window, self.theta = config.attention_window, config.rope_theta
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        for layer in (self.q, self.k, self.v, self.o):
            nn.init.normal_(layer.weight, std=config.init_std)

    def empty_state(self, batch_size, device):
        empty = torch.zeros(batch_size, self.num_heads, 0, self.head_dim, device=device)
        return KVCache(empty, empty, 0)

    def forward(self, x, state: Optional[KVCache] = None, output_state=False):
        """x [B,T,d], continuing after ``state`` -> (out [B,T,d], new KVCache or None)."""
        B, T, _ = x.shape
        heads = lambda t: t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q, k, v = heads(self.q(x)), heads(self.k(x)), heads(self.v(x))
        offset = 0 if state is None else state.position
        positions = torch.arange(offset, offset + T, device=x.device)
        cos, sin = rope_tables(positions, self.head_dim, self.theta)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if state is not None and state.k.shape[2]:
            k = torch.cat([state.k.to(k.dtype), k], 2)
            v = torch.cat([state.v.to(v.dtype), v], 2)
        past = k.shape[2] - T
        if past == 0 and not self.window:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            key_positions = torch.arange(offset - past, offset + T, device=x.device)
            mask = key_positions[None, :] <= positions[:, None]
            if self.window:
                mask &= key_positions[None, :] > positions[:, None] - self.window
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = self.o(o.transpose(1, 2).reshape(B, T, -1))
        new = None
        if output_state:
            keep = slice(-self.window, None) if self.window else slice(None)
            new = KVCache(k[:, :, keep], v[:, :, keep], offset + T)
        return out, new

    def step(self, x, state: KVCache):
        """x [B,d] -> (out [B,d], new KVCache). ``state`` is not modified."""
        out, new = self.forward(x[:, None], state, output_state=True)
        return out[:, 0], new


def decay_bias(num_heads, half_life_min, half_life_max):
    """Per-head bias b with α = σ(b) = 2^(-1/half_life); half-lives geometric in [min, max]."""
    if num_heads == 1:
        half_lives = torch.tensor([half_life_min])
    else:
        ratio = torch.arange(num_heads, dtype=torch.float64) / (num_heads - 1)
        half_lives = half_life_min * (half_life_max / half_life_min) ** ratio
    alpha = torch.pow(2.0, -1.0 / half_lives)
    return torch.log(alpha / (1 - alpha)).float()


# ----------------------------------------------------------------------------- blocks

class SpikeLinear(AdaptiveIFLinear):
    """IF-quantised linear, off by default; ``record`` keeps the last nonzero-spike fraction."""

    def __init__(self, in_features, out_features, k=0.5, std=0.02):
        super().__init__(in_features, out_features, bias=False, d=4, k=k, v_th_min=1e-6)
        nn.init.normal_(self.weight, std=std)
        self.quantize = False
        self.record = False
        self.last_spike_rate = None

    def forward(self, x):
        if self.quantize and self.record:
            with torch.no_grad():
                x32 = x.float()
                v_th = (x32.abs().mean(-1, keepdim=True) / self.k).clamp(min=self.v_th_min)
                self.last_spike_rate = float((torch.round(x32 / v_th).clamp(-self.d, self.d) != 0).float().mean())
        return super().forward(x)


class SwiGLU(nn.Module):
    """down(silu(gate(x)) * up(x)), the Llama/SmolLM2 MLP form."""

    def __init__(self, config: EQConfig):
        super().__init__()
        d, f = config.d_model, config.d_ff
        self.gate = SpikeLinear(d, f, k=config.spike_k, std=config.init_std)
        self.up = SpikeLinear(d, f, k=config.spike_k, std=config.init_std)
        self.down = SpikeLinear(f, d, k=config.spike_k, std=config.init_std)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

    def linears(self):
        return (self.gate, self.up, self.down)


class Block(nn.Module):
    """Pre-norm residual block: h + mix(n1(h)), then h + ffn(n2(h)). The mixer is the gated
    delta rule, or softmax attention when ``attention`` (EQConfig.attention_blocks)."""

    def __init__(self, config: EQConfig, attention: bool = False):
        super().__init__()
        self.attention = attention
        self.n1 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mix = SoftmaxAttentionMixer(config) if attention else GatedDeltaMixer(config)
        self.n2 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config)

    fused = False   # set by EquilibriumLM.set_fused(); CUDA only

    def forward(self, h, state=None, output_state=False):
        if self.fused and h.is_cuda and self._fusable():
            return self._forward_fused(h, state, output_state)
        mixed, state = self.mix(self.n1(h), state, output_state)
        h = h + mixed
        return h + self.ffn(self.n2(h)), state

    def _fusable(self):
        if self.attention:          # the fused kernels implement the delta-rule projection only
            return False
        flags = {l.quantize for l in self.ffn.linears()}
        return len(flags) == 1 and not any(l.record for l in self.ffn.linears())

    def _forward_fused(self, h, state, output_state):
        from .fused import compiled
        mix, ffn = self.mix, self.ffn
        weight, bias = mix.fused_projection()
        q, k, v, g, beta = compiled('pre')(h, self.n1.scale, weight, bias, self.n1.eps,
                                           mix.q.weight.shape[0], mix.num_heads)
        o, final = mix.kernel(h, q, k, v, g, beta, state=state, output_state=output_state)
        gate_up = torch.cat([ffn.gate.weight, ffn.up.weight])
        out = compiled('post')(h, o, mix.out_norm.scale, mix.o.weight, self.n2.scale, gate_up, ffn.down.weight,
                               self.n2.eps, bool(ffn.gate.quantize), float(ffn.gate.k), int(ffn.gate.d),
                               float(ffn.gate.v_th_min))
        return out, final

    def step(self, h, state):
        mixed, state = self.mix.step(self.n1(h), state)
        h = h + mixed
        return h + self.ffn(self.n2(h)), state


# ----------------------------------------------------------------------------- state

@dataclass
class EQState:
    """Committed recurrent state: per block a delta-rule state [B, H, K, V] fp32, or a KVCache
    for softmax-attention blocks (which grows with the context, up to attention_window).

    Fixed-point mode (``iterations`` None): core[slot][block], read by every iteration and
    replaced by the last one. Exact mode (``iterations`` = K): core[k][slot][block], one state
    per solve iteration, so token-by-token decoding reproduces the K-iteration parallel solve
    (what training and eval compute) even when the solve has not converged. Exact-mode state
    grows linearly with K, and every token runs exactly K iterations.
    """
    prelude: List[torch.Tensor]
    core: list
    coda: List[torch.Tensor]
    position: int = 0
    iterations: Optional[int] = None

    def core_slots(self):
        return self.core if self.iterations is None else [slot for it in self.core for slot in it]

    def tensors(self):
        blocks = list(self.prelude) + [s for slot in self.core_slots() for s in slot] + list(self.coda)
        for state in blocks:
            if isinstance(state, KVCache):
                yield from state.tensors()
            else:
                yield state

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.tensors())


# ----------------------------------------------------------------------------- model

class EquilibriumLM(nn.Module):
    def __init__(self, config: EQConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.embed.weight, std=config.init_std)
        blocks = lambda group, n: nn.ModuleList(Block(config, config.is_attention(f'{group}.{i}')) for i in range(n))
        self.prelude = blocks('prelude', config.n_prelude)
        self.inject_norm = RMSNorm(config.d_model, config.norm_eps, config.inject_scale)
        self.core = blocks('core', config.n_core)
        self.f_norm = RMSNorm(config.d_model, config.norm_eps, config.f_scale)
        self.coda = blocks('coda', config.n_coda)
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        if config.feedback:
            self.feedback_norm = RMSNorm(config.d_model, config.norm_eps)
            self.feedback = nn.Linear(config.d_model, config.d_model, bias=False)
            nn.init.zeros_(self.feedback.weight)     # every iterate = one plain core pass at init

    def _inject(self, h):
        return h if self.config.feedback else self.inject_norm(h)

    def _core_out(self, h):
        return h if self.config.feedback else self.f_norm(h)

    # -- small helpers ---------------------------------------------------------
    @property
    def vocab_size(self):
        return self.config.vocab_size

    def head(self, hidden):
        return F.linear(hidden, self.embed.weight)

    def named_blocks(self):
        for group in BLOCK_GROUPS:
            for i, block in enumerate(getattr(self, group)):
                yield f'{group}.{i}', block

    def set_fused(self, on: bool = True):
        """Use the compiled fused block path (src/models/fused.py) for CUDA forward passes."""
        for block in self.modules():
            if isinstance(block, Block):
                block.fused = on

    def set_backend(self, backend):
        if backend not in ('auto', 'fla', 'reference'):
            raise ValueError(backend)
        self.config.backend = backend
        for module in self.modules():
            if isinstance(module, GatedDeltaMixer):
                module.backend = backend

    def freeze(self, except_: Iterable[str] = ()):
        """Freeze every parameter except the named categories: 'mixers', 'ffn', 'norms', 'embed'."""
        keep = set(except_)
        unknown = keep - {'mixers', 'ffn', 'norms', 'embed'}
        if unknown:
            raise ValueError(f'unknown parameter categories {unknown}')
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(parameter_category(name) in keep)

    def unfreeze(self):
        for parameter in self.parameters():
            parameter.requires_grad_(True)

    def spike_schedule(self, enabled_blocks: Iterable[str]):
        """Enable IF spikes on the FFNs of the named blocks ('core', 'coda.1', ...); disable all others."""
        enabled = set(enabled_blocks)
        names = dict(self.named_blocks())
        unknown = {e for e in enabled if e not in names and e not in BLOCK_GROUPS}
        if unknown:
            raise ValueError(f'unknown blocks {unknown}')
        for name, block in names.items():
            on = name in enabled or name.split('.')[0] in enabled
            for linear in block.ffn.linears():
                linear.quantize = on

    def spike_rates(self):
        """Mean nonzero-spike fraction per block from the last forward with ``record`` on."""
        rates = {}
        for name, block in self.named_blocks():
            values = [l.last_spike_rate for l in block.ffn.linears() if l.quantize and l.last_spike_rate is not None]
            if values:
                rates[name] = sum(values) / len(values)
        return rates

    def record_spikes(self, on: bool):
        for module in self.modules():
            if isinstance(module, SpikeLinear):
                module.record = on

    # -- parallel (training / scoring) path -------------------------------------
    def encode(self, ids, states=None, output_state=False):
        h = self.embed(ids)
        new = []
        for i, block in enumerate(self.prelude):
            h, s = block(h, None if states is None else states[i], output_state)
            new.append(s)
        return self._inject(h), new

    def f(self, h, states=None, output_state=False):
        new = []
        for i, block in enumerate(self.core):
            h, s = block(h, None if states is None else states[i], output_state)
            new.append(s)
        return self._core_out(h), new

    def phi(self, y, z, x, states=None, output_state=False):
        """One Φ evaluation. states: per-slot list of per-block initial states (or None)."""
        if self.config.feedback:
            py, s = self.f(x + self.feedback(self.feedback_norm(y)), None if states is None else states[0],
                           output_state)
            return py, torch.zeros_like(z), [s]
        n = self.config.n_inner
        new = []
        for slot in range(n):
            z, s = self.f(z + y + x, None if states is None else states[slot], output_state)
            new.append(s)
        y, s = self.f(y + z, None if states is None else states[n], output_state)
        new.append(s)
        return y, z, new

    def _update(self, y, z, x, first, states=None, output_state=False):
        """Damped iterate. Returns (y_new, z_new, residual per position [B,T], slot states)."""
        py, pz, new = self.phi(y, z, x, states, output_state)
        if first:
            return py, pz, torch.full(y.shape[:-1], math.inf, device=y.device), new
        if y.is_cuda and self.core[0].fused:
            from .fused import compiled
            y, z, residual = compiled('damped')(y, z, py, pz, float(self.config.damping))
            return y, z, residual, new
        from .fused import damped_step
        y, z, residual = damped_step(y, z, py, pz, self.config.damping)
        return y, z, residual, new

    # -- CUDA graphs for the no-grad fixed-point iterations ------------------------
    use_cuda_graphs = False

    def set_cuda_graphs(self, on: bool = True):
        """Replay no-grad damped updates from captured CUDA graphs (CUDA + fused path only).

        Parameters are read in place, so optimizer steps need no re-capture; graphs are keyed
        by shape, autocast dtype and spike flags. Results equal the eager path bit for bit.
        """
        self.use_cuda_graphs = on
        self._graphs = {}

    def _graphs_usable(self, x):
        # Softmax-attention cores run eagerly: replaying the captured iterations produced NaN
        # on some training batches (mixer_ab A_attn_all, steps 42-43) where the eager path stays
        # finite from the same checkpoint and data.
        return (self.use_cuda_graphs and x.is_cuda and not torch.is_grad_enabled() and self.core[0].fused
                and not any(blk.attention for blk in self.core)
                and not any(l.record for blk in (*self.prelude, *self.core, *self.coda) for l in blk.ffn.linears()))

    def _graph_key(self, x):
        spikes = tuple(blk.ffn.gate.quantize for blk in self.core)
        autocast = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else None
        return tuple(x.shape), x.dtype, autocast, spikes

    def _graphed_iterations(self, y, z, x, count):
        """``count`` damped no-grad updates from (y, z). -> (y, z, [per-position residual per iteration])."""
        key = self._graph_key(x)
        entry = self._graphs.get(key)
        if entry is None:
            static = {'y': y.clone(), 'z': z.clone(), 'x': x.clone()}

            def body():
                ny, nz, r, _ = self._update(static['y'], static['z'], static['x'], False)
                return ny, nz, r

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):           # compile / autotune outside the capture
                    body()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = body()
            entry = self._graphs[key] = (graph, static, outputs)
        graph, static, (out_y, out_z, out_r) = entry
        static['x'].copy_(x)
        static['y'].copy_(y)
        static['z'].copy_(z)
        residuals = []
        for _ in range(count):
            graph.replay()
            residuals.append(out_r.clone())
            static['y'].copy_(out_y)
            static['z'].copy_(out_z)
        return static['y'].clone(), static['z'].clone(), residuals

    def decode(self, y, states=None, output_state=False):
        h, new = y, []
        for i, block in enumerate(self.coda):
            h, s = block(h, None if states is None else states[i], output_state)
            new.append(s)
        return self.final_norm(h), new

    def forward(self, ids, n_solve: int = 0, grad_steps: Optional[int] = None):
        """Phantom-gradient forward. Returns final-norm hidden states (no head) per grad step.

        Keys: hiddens (list, one per grad step), fp_residual (relative squared residual of the
        last grad step, differentiable; None when only the first step from zero ran),
        residual_trace (mean residual per iteration as 0-dim GPU tensors, None for the first step
        from zero; no host sync in the hot loop, use ``trace_floats``), final_residual, u (detached
        (y, z) entering the last grad step) and x (injection), for the Jacobian penalty.
        """
        grad_steps = self.config.grad_steps if grad_steps is None else grad_steps
        if n_solve < 0 or grad_steps < 1:
            raise ValueError('n_solve >= 0 and grad_steps >= 1 required')
        x, _ = self.encode(ids)
        y = torch.zeros_like(x)
        z = torch.zeros_like(x)
        trace, first = [], True
        with torch.no_grad():
            remaining = n_solve
            if remaining:
                y, z, _, _ = self._update(y, z, x, True)
                trace.append(None)
                first, remaining = False, remaining - 1
            if remaining and self._graphs_usable(x):
                y, z, residuals = self._graphed_iterations(y, z, x, remaining)
                trace.extend(r.mean() for r in residuals)
            else:
                for _ in range(remaining):
                    y, z, r, _ = self._update(y, z, x, False)
                    trace.append(r.mean())
        y, z = y.detach(), z.detach()
        hiddens, fp = [], None
        u_last = (y, z)
        for j in range(grad_steps):
            u_last = (y.detach(), z.detach())
            was_first = first
            py, pz, _ = self.phi(y, z, x)
            first = False
            if was_first:
                y, z = py, pz
                trace.append(None)
            else:
                dy, dz = py - y, pz - z
                sq = dy.float().pow(2).sum(-1) + dz.float().pow(2).sum(-1)
                norm = (y.float().pow(2).sum(-1) + z.float().pow(2).sum(-1)).clamp_min(1e-12)
                fp = (sq / norm).mean()
                trace.append(torch.sqrt(sq.detach() / norm.detach()).mean())
                a = self.config.damping
                y, z = y + a * dy, z + a * dz
            hiddens.append(self.decode(y)[0])
        finite = [t for t in trace if t is not None]
        return {'hiddens': hiddens, 'fp_residual': fp, 'residual_trace': trace,
                'final_residual': finite[-1] if finite else None, 'u': u_last, 'x': x.detach(),
                'iterations': n_solve + grad_steps}

    @torch.no_grad()
    def solve(self, ids, max_iters=None, tol=None, encoded=None, core_states=None, output_state=False,
              iteration_states=None):
        """Parallel fixed-point solve with residual halting (all positions below tol).

        ``iteration_states`` (exact mode): a list of K per-slot initial states; runs exactly K
        iterations, iteration k starting from ``iteration_states[k]``, and returns the K final
        per-slot states as core_states (max_iters and tol are ignored).

        Returns dict(y, z, x, iterations, residual_trace, residual (per position), core_states).
        """
        x = self.encode(ids)[0] if encoded is None else encoded
        y, z = torch.zeros_like(x), torch.zeros_like(x)
        if iteration_states is not None:
            trace, news = [], []
            for k, states in enumerate(iteration_states):
                y, z, residual, new = self._update(y, z, x, k == 0, states, True)
                trace.append(residual.max() if k else None)
                news.append(new)
            return {'y': y, 'z': z, 'x': x, 'iterations': len(iteration_states),
                    'residual_trace': trace_floats(trace), 'residual': residual, 'core_states': news}
        max_iters = self.config.max_iters if max_iters is None else max_iters
        tol = self.config.tol if tol is None else tol
        trace, residual, new = [], torch.full(x.shape[:-1], math.inf, device=x.device), None
        if tol <= 0 and core_states is None and not output_state and max_iters > 1 and self._graphs_usable(x):
            y, z, residual, _ = self._update(y, z, x, True)
            y, z, residuals = self._graphed_iterations(y, z, x, max_iters - 1)
            trace = [None] + [r.max() for r in residuals]
            return {'y': y, 'z': z, 'x': x, 'iterations': max_iters, 'residual_trace': trace_floats(trace),
                    'residual': residuals[-1], 'core_states': None}
        for k in range(max(1, max_iters)):
            y, z, residual, new = self._update(y, z, x, k == 0, core_states, output_state)
            trace.append(residual.max() if k else None)
            if k and tol > 0 and float(trace[-1]) < tol:   # tol <= 0: fixed count, no per-step sync
                break
        return {'y': y, 'z': z, 'x': x, 'iterations': k + 1, 'residual_trace': trace_floats(trace),
                'residual': residual, 'core_states': new}

    @torch.no_grad()
    def logits(self, ids, max_iters=None, tol=None):
        result = self.solve(ids, max_iters, tol)
        return self.head(self.decode(result['y'])[0]), result

    # -- recurrent (inference) path ---------------------------------------------
    def init_state(self, batch_size, device='cpu', iterations: Optional[int] = None):
        """Zero state. ``iterations`` = K selects exact mode (one core state per iteration, see EQState)."""
        if iterations is not None and iterations < 1:
            raise ValueError('exact mode needs iterations >= 1')
        c = self.config
        empty = lambda blocks: [block.mix.empty_state(batch_size, device) for block in blocks]
        core = lambda: [empty(self.core) for _ in range(c.n_slots)]
        return EQState(prelude=empty(self.prelude),
                       core=core() if iterations is None else [core() for _ in range(iterations)],
                       coda=empty(self.coda), iterations=iterations)

    @staticmethod
    def _exact_iters(state: EQState, max_iters):
        if max_iters is not None and max_iters != state.iterations:
            raise ValueError(f'exact-mode state was built for {state.iterations} iterations, got max_iters={max_iters}')
        return state.iterations

    @torch.no_grad()
    def prefill(self, ids, state: Optional[EQState] = None, max_iters=None, tol=None):
        """Parallel solve over a prompt chunk, continuing from ``state``; commits final states.

        Returns (logits of the last position [B, V], new EQState, info dict).
        """
        state = state or self.init_state(ids.shape[0], ids.device)
        x, prelude = self.encode(ids, state.prelude, output_state=True)
        if state.iterations is None:
            result = self.solve(ids, max_iters, tol, encoded=x, core_states=state.core, output_state=True)
        else:
            self._exact_iters(state, max_iters)
            result = self.solve(ids, encoded=x, iteration_states=state.core)
        hidden, coda = self.decode(result['y'], state.coda, output_state=True)
        new = EQState(prelude=prelude, core=result['core_states'], coda=coda,
                      position=state.position + ids.shape[1], iterations=state.iterations)
        info = {'iterations': result['iterations'], 'residual': result['residual'][:, -1],
                'residual_trace': result['residual_trace']}
        return self.head(hidden[:, -1]), new, info

    @torch.no_grad()
    def step(self, token, state: EQState, max_iters=None, tol=None, init_noise: float = 0.0, generator=None):
        """Read-iterate-commit for one token [B]. Returns (logits [B, V], new EQState, info).

        Every Φ evaluation reads the committed states S_{t-1} without changing them; the
        candidate states of the last evaluation are committed after halting. ``init_noise``
        starts z at N(0, init_noise^2 * RMS(x)^2) instead of 0 (multi-trajectory decoding).

        Exact mode (``state.iterations`` = K): iteration k reads and commits core[k], always K
        iterations, no halting; the logits equal the K-iteration parallel solve's.
        """
        c = self.config
        exact = state.iterations is not None
        max_iters = self._exact_iters(state, max_iters) if exact else (c.max_iters if max_iters is None else max_iters)
        tol = c.tol if tol is None else tol
        h = self.embed(token)
        prelude = []
        for block, s in zip(self.prelude, state.prelude):
            h, s = block.step(h, s)
            prelude.append(s)
        x = self._inject(h)

        def f(h, k, slot):
            out = []
            for block, s in zip(self.core, state.core[k][slot] if exact else state.core[slot]):
                h, s = block.step(h, s)
                out.append(s)
            return self._core_out(h), out

        y, z = torch.zeros_like(x), torch.zeros_like(x)
        if init_noise:
            rms = x.float().pow(2).mean(-1, keepdim=True).sqrt()
            noise_device = generator.device if generator is not None else 'cpu'
            noise = torch.randn(x.shape, generator=generator, device=noise_device).to(x.device)
            z = (init_noise * rms * noise).to(x.dtype)
        residual = torch.full(x.shape[:-1], math.inf, device=x.device)
        iterations, per_iteration = 0, []
        for k in range(max(1, max_iters)):
            candidates = []
            if c.feedback:
                py, s = f(x + self.feedback(self.feedback_norm(y)), k, 0)
                pz = torch.zeros_like(z)
            else:
                pz = z
                for slot in range(c.n_inner):
                    pz, s = f(pz + y + x, k, slot)
                    candidates.append(s)
                py, s = f(y + pz, k, c.n_inner)
            candidates.append(s)
            per_iteration.append(candidates)
            iterations = k + 1
            if k == 0:
                y, z = py, pz
                continue
            dy, dz = py - y, pz - z
            residual = (torch.sqrt(dy.float().pow(2).sum(-1) + dz.float().pow(2).sum(-1))
                        / torch.sqrt(y.float().pow(2).sum(-1) + z.float().pow(2).sum(-1)).clamp_min(1e-12))
            y, z = y + c.damping * dy, z + c.damping * dz
            if not exact and float(residual.max()) < tol:
                break
        h, coda = y, []
        for block, s in zip(self.coda, state.coda):
            h, s = block.step(h, s)
            coda.append(s)
        new = EQState(prelude=prelude, core=per_iteration if exact else candidates, coda=coda,
                      position=state.position + 1, iterations=state.iterations)
        return self.head(self.final_norm(h)), new, {'iterations': iterations, 'residual': residual}


def trace_floats(trace):
    """Residual trace of 0-dim tensors (or None) -> floats, with one host sync."""
    values = [t for t in trace if t is not None]
    if not values:
        return [None] * len(trace)
    floats = iter(torch.stack([v.float() for v in values]).tolist())
    return [None if t is None else next(floats) for t in trace]


def parameter_category(name: str) -> str:
    if '.mix.' in name:
        return 'mixers'
    if '.ffn.' in name:
        return 'ffn'
    if name.startswith('embed.'):
        return 'embed'
    return 'norms'


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- losses (reference)

def jacobian_penalty(model: EquilibriumLM, u: Tuple[torch.Tensor, torch.Tensor], x: torch.Tensor):
    """Hutchinson estimate ‖J_Φ‖_F^2 / dim at u, with one VJP: E_ε ‖ε^T J_Φ‖^2, ε ~ N(0, I)."""
    y = u[0].detach().requires_grad_(True)
    z = u[1].detach().requires_grad_(True)
    py, pz, _ = model.phi(y, z, x.detach())
    ey, ez = torch.randn_like(py), torch.randn_like(pz)
    gy, gz = torch.autograd.grad((py * ey).sum() + (pz * ez).sum(), (y, z), create_graph=True)
    return (gy.float().pow(2).sum() + gz.float().pow(2).sum()) / (gy.numel() + gz.numel())


def step_weights(n: int) -> List[float]:
    """Deep-supervision weights w_j ∝ j (later steps weigh more), summing to 1."""
    total = n * (n + 1) / 2
    return [(j + 1) / total for j in range(n)]


def equilibrium_loss(model: EquilibriumLM, ids, labels, n_solve=0, grad_steps=None,
                     lambda_fp=0.1, gamma=0.0):
    """Reference (untiled) CE + fixed-point + Jacobian loss for small models and tests."""
    out = model(ids, n_solve=n_solve, grad_steps=grad_steps)
    weights = step_weights(len(out['hiddens']))
    ce = sum(w * F.cross_entropy(model.head(h).flatten(0, 1).float(), labels.flatten(), ignore_index=-100)
             for w, h in zip(weights, out['hiddens']))
    loss = ce
    if out['fp_residual'] is not None and lambda_fp:
        loss = loss + lambda_fp * out['fp_residual']
    if gamma:
        loss = loss + gamma * jacobian_penalty(model, out['u'], out['x'])
    return loss, {'ce': float(ce.detach()), 'fp': None if out['fp_residual'] is None else float(out['fp_residual'].detach()),
                  'final_residual': None if out['final_residual'] is None else float(out['final_residual'])}


def build_model(config: EQConfig | Dict) -> EquilibriumLM:
    return EquilibriumLM(config if isinstance(config, EQConfig) else EQConfig(**config))


def config_dict(config: EQConfig) -> Dict:
    return asdict(config)
