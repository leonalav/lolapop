"""Fast training forward for a Qwen3.5 + LoRA model: the same computation and parameters as Transformers + PEFT.

On an L4 the plain model spends under a fifth of its GPU time in matrix multiplies and most of the rest in separate
elementwise kernels limited by memory bandwidth. Here everything between the FLA kernels is compiled as pure functions
that take the weights as arguments, so all layers share one graph per function (as src/models/hybrid.py does for
Lolapop). Each layer is recomputed in the backward pass (gradient checkpointing).

Only for training on right-padded batches, where causality already keeps padding from affecting real tokens.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..models.backbone import text_config


# ------------------------------------------------------------------ pure functions
# A LoRA linear is the tuple (W, A, B).

def _linear(x, w, scale: float, p: float):
    base, a, b = w
    return F.linear(x, base) + F.linear(F.linear(F.dropout(x, p), a.to(x.dtype)), b.to(x.dtype)) * scale


def _rms(x, weight, eps: float):
    y = x.float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())).to(x.dtype)


def _l2(x):
    y = x.float()
    return (y * torch.rsqrt((y * y).sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


def _mlp(h, w, eps: float, scale: float, p: float):
    x = _rms(h, w['mlp_norm'], eps)
    return h + _linear(F.silu(_linear(x, w['gate'], scale, p)) * _linear(x, w['up'], scale, p), w['down'], scale, p)


def delta_pre(h, w, heads: int, dim: int, eps: float, scale: float, p: float):
    B, T = h.shape[:2]
    x = _rms(h, w['norm'], eps)
    raw = _linear(x, w['qkv'], scale, p)
    taps = w['conv'].squeeze(1)
    width = taps.shape[-1]
    padded = F.pad(raw, (0, 0, width - 1, 0))
    mixed = padded[:, width - 1:] * taps[:, width - 1]
    for j in range(width - 1):                                   # depthwise causal convolution as shifted products
        mixed = mixed + padded[:, j:j + T] * taps[:, j]
    q, k, v = F.silu(mixed).reshape(B, T, 3, heads, dim).unbind(2)
    decay = -w['A_log'].float().exp() * F.softplus(_linear(x, w['a'], scale, p).float() + w['dt_bias'].float())
    return _l2(q), _l2(k), v, decay, _linear(x, w['b'], scale, p).sigmoid(), _linear(x, w['z'], scale, p)


def delta_post(h, o, z, w, eps: float, scale: float, p: float):
    y = o.float()
    y = w['gate_norm'].float() * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps))
    y = y * F.silu(z.float()).reshape(y.shape)
    return _mlp(h + _linear(y.flatten(-2).to(h.dtype), w['out'], scale, p), w, eps, scale, p)


def _rotate(x, cos, sin):
    r = cos.shape[-1]
    head, tail = x[..., :r], x[..., r:]
    a, b = head.chunk(2, -1)
    return torch.cat([head * cos + torch.cat([-b, a], -1) * sin, tail], -1)


def attention_block(h, w, cos, sin, heads: int, kv: int, eps: float, scale: float, p: float):
    B, T = h.shape[:2]
    x = _rms(h, w['norm'], eps)
    q, gate = _linear(x, w['q'], scale, p).reshape(B, T, heads, -1).chunk(2, -1)
    q = _rotate(_rms(q, w['q_norm'], eps).transpose(1, 2), cos, sin)
    k = _rotate(_rms(_linear(x, w['k'], scale, p).reshape(B, T, kv, -1), w['k_norm'], eps).transpose(1, 2), cos, sin)
    v = _linear(x, w['v'], scale, p).reshape(B, T, kv, -1).transpose(1, 2)
    k, v = (t.repeat_interleave(heads // kv, 1) for t in (k, v))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(-2)
    return _mlp(h + _linear(o * torch.sigmoid(gate.flatten(-2)), w['out'], scale, p), w, eps, scale, p)


def _sum_cross_entropy(h, head, y):
    logits = F.linear(h, head).float()
    return (torch.logsumexp(logits, -1) - logits.gather(-1, y[:, None]).squeeze(-1)).sum()


# ------------------------------------------------------------------ the model

def supports(causal_lm) -> bool:
    return text_config(causal_lm).model_type.startswith('qwen3_5')


class FusedTrainer:
    """``hidden(inputs_embeds)`` and ``loss(inputs_embeds, labels)`` of a Transformers Qwen3.5 with PEFT LoRA layers."""

    def __init__(self, causal_lm, compiled: bool = True):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        if not supports(causal_lm):
            raise ValueError('FusedTrainer is written for Qwen3.5')
        self.lm, self.kernel, c = causal_lm, chunk_gated_delta_rule, text_config(causal_lm)
        if c.linear_num_key_heads != c.linear_num_value_heads or c.linear_key_head_dim != c.linear_value_head_dim:
            raise ValueError('grouped delta heads are not supported')
        self.delta = (c.linear_num_value_heads, c.linear_value_head_dim)
        self.attention = (c.num_attention_heads, c.num_key_value_heads)
        self.eps = c.rms_norm_eps
        adapter = causal_lm.model.layers[0].mlp.gate_proj
        self.scale, self.p = adapter.scaling['default'], adapter.lora_dropout['default'].p
        wrap = (lambda f: torch.compile(f, dynamic=True, fullgraph=True)) if compiled else (lambda f: f)
        self.pre, self.post, self.attend, self.ce = map(wrap, (delta_pre, delta_post, attention_block, _sum_cross_entropy))
        self.weights = [self._weights(layer) for layer in causal_lm.model.layers]
        self.checkpointing = True

    @staticmethod
    def _weights(layer) -> dict:
        def lora(m):
            return m.base_layer.weight, m.lora_A['default'].weight, m.lora_B['default'].weight
        w = {'norm': layer.input_layernorm.weight, 'mlp_norm': layer.post_attention_layernorm.weight,
             'gate': lora(layer.mlp.gate_proj), 'up': lora(layer.mlp.up_proj), 'down': lora(layer.mlp.down_proj)}
        if layer.block_type == 'linear_attention':
            m = layer.linear_attn
            return {**w, 'qkv': lora(m.in_proj_qkv), 'z': lora(m.in_proj_z), 'b': lora(m.in_proj_b),
                    'a': lora(m.in_proj_a), 'out': lora(m.out_proj), 'conv': m.conv1d.weight, 'A_log': m.A_log,
                    'dt_bias': m.dt_bias, 'gate_norm': m.norm.weight}
        m = layer.self_attn
        return {**w, 'q': lora(m.q_proj), 'k': lora(m.k_proj), 'v': lora(m.v_proj), 'out': lora(m.o_proj),
                'q_norm': m.q_norm.weight, 'k_norm': m.k_norm.weight}

    def _block(self, h, w, cos, sin):
        p = self.p if self.lm.training else 0.0
        if 'qkv' not in w:
            return self.attend(h, w, cos, sin, *self.attention, self.eps, self.scale, p)
        q, k, v, decay, beta, z = self.pre(h, w, *self.delta, self.eps, self.scale, p)
        o, _ = self.kernel(q, k, v, g=decay, beta=beta, output_final_state=False, use_qk_l2norm_in_kernel=False)
        return self.post(h, o, z, w, self.eps, self.scale, p)

    def hidden(self, inputs_embeds):
        B, T = inputs_embeds.shape[:2]
        if B == T:          # dynamic shapes: torch.compile takes two equal sizes for one dimension and then fails
            return self.hidden(F.pad(inputs_embeds, (0, 0, 0, 1)))[:, :T]
        positions = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).view(1, 1, -1).expand(3, 1, -1)
        with torch.autocast('cuda', enabled=False):              # dtypes are explicit in the functions above
            h = inputs_embeds.to(torch.bfloat16)
            cos, sin = (t.unsqueeze(1).to(h.dtype) for t in self.lm.model.rotary_emb(h, positions))
            for w in self.weights:
                if self.checkpointing and torch.is_grad_enabled():
                    h = checkpoint(self._block, h, w, cos, sin, use_reentrant=False)
                else:
                    h = self._block(h, w, cos, sin)
            return _rms(h, self.lm.model.norm.weight, self.eps)

    def loss(self, inputs_embeds, labels, chunk: int = 1024):
        """Mean next-token cross-entropy over labels != -100. Logits are recomputed chunk by chunk."""
        hidden, labels = self.hidden(inputs_embeds)[:, :-1], labels[:, 1:]
        keep = labels != -100
        hidden, labels, head = hidden[keep], labels[keep], self.lm.lm_head.weight
        with torch.autocast('cuda', enabled=False):
            return sum(checkpoint(self.ce, h, head, y, use_reentrant=False)
                       for h, y in zip(hidden.split(chunk), labels.split(chunk))) / len(labels)
