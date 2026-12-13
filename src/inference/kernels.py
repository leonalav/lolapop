"""CPU GLA kernel: chunked projections and a compiled fp32 recurrence.

Unlike CUDA FLA, this scan does not require Triton. Sequential accumulation keeps
the exact training update order and avoids prefix-product division/underflow.
Only one state matrix is live; output/workspace is bounded by the caller's chunk.
"""
from typing import Optional, Tuple

import torch


@torch.jit.script
def _scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
          state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, length, heads, width = q.shape
    output = torch.empty_like(v)
    for t in range(length):
        qt, kt, vt = q[:, t], k[:, t], v[:, t]
        alpha = 1.0 - torch.sigmoid(kt)
        kv = torch.bmm(kt.reshape(batch * heads, width, 1),
                       vt.reshape(batch * heads, 1, width)).reshape(batch, heads, width, width)
        state = state * alpha.unsqueeze(-1) + kv
        ot = torch.bmm(state.transpose(2, 3).reshape(batch * heads, width, width),
                       qt.reshape(batch * heads, width, 1))
        output[:, t] = ot.reshape(batch, heads, width)
    return output, state


@torch.jit.script
def _scan_decay(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
                state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, length, heads, width = q.shape
    output = torch.empty_like(v)
    for t in range(length):
        kv = k[:, t].unsqueeze(-1) * v[:, t].unsqueeze(-2)
        state = state * g[:, t].exp().unsqueeze(-1) + kv
        output[:, t] = torch.matmul(q[:, t].unsqueeze(-2), state).squeeze(-2)
    return output, state


def chunked_gla_decay(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
                      initial_state: Optional[torch.Tensor] = None,
                      output_final_state: bool = True):
    """Decoupled-gate scan (attn_style='gla'): g is the natural-log decay per key dim."""
    if initial_state is None:
        initial_state = torch.zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3],
                                    dtype=torch.float32, device=q.device)
    out, final = _scan_decay(q.float(), k.float(), v.float(), g.float(), initial_state.float())
    return out, final if output_final_state else None


def chunked_gla(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                initial_state: Optional[torch.Tensor] = None,
                output_final_state: bool = True):
    """Scan a bounded [B,T,H,D] chunk; never materialize T state matrices."""
    if initial_state is None:
        initial_state = torch.zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3],
                                    dtype=torch.float32, device=q.device)
    out, final = _scan(q.float(), k.float(), v.float(), initial_state.float())
    return out, final if output_final_state else None
