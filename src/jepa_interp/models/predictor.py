"""The looped JEPA predictor: m state slots refined by a shared core for k iterations."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q, self.kv, self.out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(self, x, source, mask=None):
        split = lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = self.kv(source).chunk(2, -1)
        o = F.scaled_dot_product_attention(split(self.q(x)), split(k), split(v), attn_mask=mask)
        return self.out(o.transpose(1, 2).flatten(-2))


class Block(nn.Module):
    """Pre-LN self-attention, optional cross-attention to the context, MLP."""

    def __init__(self, d: int, heads: int, cross: bool):
        super().__init__()
        self.n1, self.attn = nn.LayerNorm(d), Attention(d, heads)
        self.n2, self.cross = (nn.LayerNorm(d), Attention(d, heads)) if cross else (None, None)
        self.n3, self.mlp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, context=None, self_mask=None, context_mask=None):
        y = self.n1(x)
        x = x + self.attn(y, y, self_mask)
        if self.cross is not None:
            x = x + self.cross(self.n2(x), context, context_mask)
        return x + self.mlp(self.n3(x))


class Predictor(nn.Module):
    def __init__(self, d_ctx: int, d_pred: int = 512, n_heads: int = 8, m: int = 16, d_out: int = 1024,
                 prelude_layers: int = 2, core_layers: int = 2):
        super().__init__()
        self.inp = nn.Linear(d_ctx, d_pred) if d_ctx != d_pred else nn.Identity()
        self.prelude = nn.ModuleList(Block(d_pred, n_heads, cross=False) for _ in range(prelude_layers))
        self.context_norm = nn.LayerNorm(d_pred)
        self.slot_init = nn.Parameter(torch.randn(m, d_pred) * 0.02)
        self.core = nn.ModuleList(Block(d_pred, n_heads, cross=True) for _ in range(core_layers))
        self.state_norm = nn.LayerNorm(d_pred)
        self.readout = nn.Linear(d_pred, d_out)

    def forward(self, ctx, ctx_mask, k: int, return_all: bool = False):
        mask = ctx_mask.bool()[:, None, None, :]
        x = self.inp(ctx)
        for block in self.prelude:
            x = block(x, self_mask=mask)
        x = self.context_norm(x)
        s = self.slot_init.expand(len(ctx), -1, -1)
        outs = []
        for _ in range(k):
            s = s + self.slot_init                   # input injection keeps the iterations anchored
            for block in self.core:                  # the same weights in every iteration
                s = block(s, x, context_mask=mask)
            s = self.state_norm(s)                   # keeps k = 16 stable
            if return_all:
                outs.append(self.readout(s))
        return outs if return_all else self.readout(s)


def jepa_loss(pred, target, mask) -> torch.Tensor:
    """(1 - cos) + 0.1 MSE(LN(pred), LN(target)), averaged over the valid slots."""
    pred, target = pred.float(), target.float()
    d = pred.shape[-1:]
    per_slot = (1 - F.cosine_similarity(pred, target, -1)
                + 0.1 * (F.layer_norm(pred, d) - F.layer_norm(target, d)).pow(2).mean(-1))
    return (per_slot * mask).sum() / mask.sum()


class LatentModel(nn.Module):
    """Frozen code features and query embeddings -> projections -> Predictor. Everything here is trainable."""

    def __init__(self, d_qwen: int, d_pred: int, m: int):
        super().__init__()
        self.proj_c, self.proj_q = nn.Linear(d_qwen, d_pred), nn.Linear(d_qwen, d_pred)
        self.predictor = Predictor(d_pred, d_pred, m=m, d_out=d_qwen)

    def forward(self, code, code_mask, query, query_mask, k: int, return_all: bool = False):
        norm = lambda x: F.layer_norm(x.float(), x.shape[-1:])      # Qwen's streams have a few huge channels
        ctx = torch.cat([self.proj_c(norm(code)), self.proj_q(norm(query))], 1)
        return self.predictor(ctx, torch.cat([code_mask, query_mask], 1), k, return_all)
